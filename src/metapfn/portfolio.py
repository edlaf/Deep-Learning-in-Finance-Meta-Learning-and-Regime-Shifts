"""Daily mean-variance portfolio with L1 transaction costs — the trading strategy used for every model.

Each day ``t`` we solve

    max_w   alpha_t' w  -  (gamma / 2) w' Sigma_t w  -  kappa * || w - w_{t-1} ||_1
    s.t.    sum(w) = 0          (dollar neutral)
            || w ||_1 <= gross  (gross leverage, default 2 = 1 long + 1 short)
            | w_i | <= cap      (single-name limit)

* ``alpha_t``  = the model's prediction, cross-sectionally z-scored and mapped to an expected
  return with Grinold's rule  alpha_i = IC_ref * sigma_i * z_i  (the same IC_ref for every
  model, so only the *ranking* quality differs between models);
* ``Sigma_t`` = covariance of the **realised returns** over the previous ``window`` days
  (only returns known at t), Ledoit-Wolf shrunk towards a scaled identity;
* ``kappa``   = the half-spread paid per unit traded — the L1 term is exactly the expected
  execution cost, so the optimiser trades only when the alpha pays for the spread.

The realised P&L of day t is  w_t' r_{t -> t+1}  -  kappa * ||w_t - w_{t-1}||_1.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf_shrinkage


@dataclass
class MVOConfig:
    half_spread_bps: float = 2.0
    ic_ref: float = 0.02
    gamma: float = 50.0  # fixed a priori, identical for every model (sensitivity: 20 / 100)
    gross: float = 2.0
    cap: float = 0.05
    window: int = 126
    min_obs: int = 60
    delay: int = 0  # 0: trade at the price the return starts from; 1: execution one day later (robustness)


def _risk_model(R: np.ndarray):
    """Factor form of the Ledoit-Wolf covariance: w'Sw = a*||Rc w||^2 + b*||w||^2."""
    Rc = R - R.mean(axis=0, keepdims=True)
    T = Rc.shape[0]
    delta = float(ledoit_wolf_shrinkage(Rc, assume_centered=True))
    mu = float((Rc**2).sum() / (T * Rc.shape[1]))  # average variance = target scale
    sigma = np.sqrt((Rc**2).mean(axis=0))
    return Rc * np.sqrt((1 - delta) / T), delta * mu, sigma


def mvo_backtest(
    df: pd.DataFrame,
    pred: str,
    cfg: MVOConfig,
    ret: str = "target",
    pct: bool = True,
) -> pd.DataFrame:
    """Run the daily optimisation for one model.

    ``df`` has one row per (date, id) with the prediction ``pred`` and the forward return ``ret``
    (t -> t+1). The return realised and *known* at t is ``ret`` of t-1 (same stock), which
    is what the covariance uses. Returns one row per date: gross / net return (%), turnover.
    """
    warnings.filterwarnings("ignore", message=".*encountered in matmul")
    scale = 100.0 if pct else 1.0
    fwd = df.pivot(index="date", columns="id", values=ret).sort_index() / scale
    realised = fwd.shift(1)  # known at the close (or open) of t
    pnl_ret = fwd.shift(-cfg.delay)  # return actually earned by the weights decided at t
    preds = df.pivot(index="date", columns="id", values=pred).reindex(fwd.index)
    kappa = cfg.half_spread_bps / 1e4
    w_prev = pd.Series(dtype=float)
    rows = []
    dates = fwd.index
    for i, t in enumerate(dates):
        if i < cfg.window:
            continue
        hist = realised.iloc[i - cfg.window + 1 : i + 1]
        p = preds.loc[t]
        ok = p.notna() & pnl_ret.loc[t].notna() & (hist.notna().sum() >= cfg.min_obs)
        ids = ok[ok].index
        if len(ids) < 20:
            continue
        R = hist[ids].fillna(0.0).to_numpy()
        F, ridge, sigma = _risk_model(R)
        z = p[ids].to_numpy()
        z = (z - z.mean()) / (z.std() + 1e-12)
        alpha = cfg.ic_ref * sigma * z
        w0 = w_prev.reindex(ids).fillna(0.0).to_numpy()
        w = cp.Variable(len(ids))
        obj = alpha @ w - cfg.gamma / 2 * (cp.sum_squares(F @ w) + ridge * cp.sum_squares(w)) \
            - kappa * cp.norm1(w - w0)
        cons = [cp.sum(w) == 0, cp.norm1(w) <= cfg.gross, cp.abs(w) <= cfg.cap]
        prob = cp.Problem(cp.Maximize(obj), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except cp.SolverError:
            prob.solve(solver=cp.SCS)
        wt = pd.Series(np.asarray(w.value).ravel() if w.value is not None else w0, index=ids)
        # turnover includes liquidating names that left the universe
        allids = wt.index.union(w_prev.index)
        trade = (wt.reindex(allids).fillna(0) - w_prev.reindex(allids).fillna(0)).abs().sum()
        gross_ret = float((wt * pnl_ret.loc[t, ids]).sum())
        rows.append({"date": t, "gross": 100 * gross_ret, "turnover": trade,
                     "net": 100 * (gross_ret - kappa * trade), "leverage": float(wt.abs().sum()),
                     "n_names": int((wt.abs() > 1e-4).sum())})
        w_prev = wt
    return pd.DataFrame(rows).set_index("date")


def mvo_summary(bt: pd.DataFrame, ann: int = 252) -> dict:
    r = bt["net"] / 100
    g = bt["gross"] / 100
    cum = (1 + r).cumprod()
    return {"sharpe_net": r.mean() / r.std() * np.sqrt(ann), "sharpe_gross": g.mean() / g.std() * np.sqrt(ann),
            "ann_return_net_%": 100 * r.mean() * ann, "ann_vol_%": 100 * r.std() * np.sqrt(ann),
            "max_dd_%": 100 * (cum / cum.cummax() - 1).min(),
            "turnover_%_of_book": 100 * (bt["turnover"] / bt["leverage"].clip(lower=1e-6)).mean(),
            "avg_leverage": bt["leverage"].mean(), "avg_names": bt["n_names"].mean()}


def _one(df, model, cfg, ret, pct):
    import metapfn  # noqa: F401  (worker process: torch/OpenMP import order)

    return model, cfg.half_spread_bps, cfg.gamma, mvo_backtest(df[["date", "id", ret, model]], model, cfg, ret, pct)


def run_strategy(df: pd.DataFrame, models: list[str], costs_bps=(1.5, 2.0), gammas=(50.0,), ret: str = "target",
                 pct: bool = True, base: MVOConfig | None = None, n_jobs: int = 6, delays=(0,)):
    """Mean-variance backtest of every model x half-spread x gamma, in parallel.

    Returns (summary table, {(model, cost, gamma): daily backtest frame}).
    """
    from joblib import Parallel, delayed

    base = base or MVOConfig()
    jobs = [(m, replace(base, half_spread_bps=c, gamma=g, delay=dl))
            for m in models for c in costs_bps for g in gammas for dl in delays]
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(df, m, cfg, ret, pct) for m, cfg in jobs)
    keys = [(m, cfg.half_spread_bps, cfg.gamma, cfg.delay) for m, cfg in jobs]
    bts = {k: o[3] for k, o in zip(keys, out)}
    summary = pd.DataFrame([{"model": m, "half_spread_bps": c, "gamma": g, "delay": dl, **mvo_summary(bt)}
                            for (m, c, g, dl), bt in bts.items()])
    if len(delays) == 1:  # backwards-compatible keys
        bts = {(m, c, g): bt for (m, c, g, dl), bt in bts.items()}
    return summary, bts

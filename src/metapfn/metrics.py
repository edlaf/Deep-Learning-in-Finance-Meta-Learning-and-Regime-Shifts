"""Evaluation metrics used in the paper (and a few it omits).

* daily rank IC  : Spearman correlation between predictions and realised
                   next-day returns across all stocks of a date;
* IR             : mean(IC) / std(IC) (per-period, *not* annualised - as in the paper);
* bootstrap IR   : distribution of the IR over resampled days (paper's box plots);
* decile portfolios and the long-short D10 - D1 spread, gross and net of
  transaction costs (costs are *not* in the paper).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_ic(df: pd.DataFrame, models: list[str], target: str = "target") -> pd.DataFrame:
    """Spearman IC per date (rows) and model (columns). NaN predictions are dropped per model."""
    ranked = df[["date", target, *models]].copy()
    out = {}
    for m in models:
        sub = ranked[["date", target, m]].dropna()
        r = sub.groupby("date")[[target, m]].rank()
        r["date"] = sub["date"].values
        out[m] = r.groupby("date").apply(lambda g: g[target].corr(g[m]), include_groups=False)
    return pd.DataFrame(out).sort_index()


def ic_summary(ic: pd.DataFrame, ann_factor: int = 252) -> pd.DataFrame:
    n = ic.count()
    s = pd.DataFrame(
        {
            "mean_IC": ic.mean(),
            "std_IC": ic.std(),
            "IR": ic.mean() / ic.std(),
            "IR_annualised": ic.mean() / ic.std() * np.sqrt(ann_factor),
            "t_stat": ic.mean() / ic.std() * np.sqrt(n),
            "hit_rate": (ic > 0).mean(),
            "n_days": n,
        }
    )
    return s


def bootstrap_ir(ic: pd.DataFrame, n_boot: int = 1000, size: int = 200, seed: int = 0) -> pd.DataFrame:
    """IR of ``n_boot`` bootstrap samples of ``size`` days (same days for every model)."""
    rng = np.random.default_rng(seed)
    vals = ic.dropna().to_numpy()
    idx = rng.integers(0, len(vals), size=(n_boot, size))
    samples = vals[idx]  # (n_boot, size, n_models)
    ir = samples.mean(1) / samples.std(1, ddof=1)
    return pd.DataFrame(ir, columns=ic.columns)


def paired_bootstrap_pvalue(ic: pd.DataFrame, a: str, b: str, n_boot: int = 5000, seed: int = 0) -> float:
    """One-sided p-value of H0: mean IC(a) <= mean IC(b), by day-level paired bootstrap."""
    d = (ic[a] - ic[b]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(np.mean(boots - d.mean() >= d.mean()))  # recentred under H0


def decile_returns(df: pd.DataFrame, pred: str, ret: str = "target", n: int = 10) -> pd.DataFrame:
    """Equal-weight excess return (over the cross-sectional mean) of each prediction decile."""
    d = df[["date", "id", pred, ret]].dropna().copy()
    d["bucket"] = d.groupby("date")[pred].transform(
        lambda x: pd.qcut(x.rank(method="first"), n, labels=False) + 1
    )
    d["excess"] = d[ret] - d.groupby("date")[ret].transform("mean")
    return d.groupby(["date", "bucket"])["excess"].mean().unstack()


def long_short_backtest(
    df: pd.DataFrame, pred: str, ret: str = "target", n: int = 10, cost_bps: float = 5.0
) -> pd.DataFrame:
    """Daily long top-decile / short bottom-decile portfolio, equal weights.

    Returns per-date gross return (%), turnover (sum |dw|, max 4) and net return
    after ``cost_bps`` per unit of one-way turnover.
    """
    d = df[["date", "id", pred, ret]].dropna().copy()
    d["bucket"] = d.groupby("date")[pred].transform(lambda x: pd.qcut(x.rank(method="first"), n, labels=False) + 1)
    d["w"] = 0.0
    top, bot = d["bucket"] == n, d["bucket"] == 1
    d.loc[top, "w"] = 1.0 / d[top].groupby("date")["id"].transform("count")
    d.loc[bot, "w"] = -1.0 / d[bot].groupby("date")["id"].transform("count")
    gross = (d["w"] * d[ret]).groupby(d["date"]).sum()
    W = d.pivot_table(index="date", columns="id", values="w", fill_value=0.0)
    turnover = W.diff().abs().sum(axis=1)
    turnover.iloc[0] = W.iloc[0].abs().sum()
    net = gross - turnover * cost_bps / 100.0  # returns are in %, 1bp = 0.01%
    return pd.DataFrame({"gross": gross, "turnover": turnover, "net": net})


def performance_stats(daily_ret_pct: pd.Series, ann_factor: int = 252) -> dict:
    r = daily_ret_pct.dropna() / 100.0
    cum = (1 + r).cumprod()
    dd = cum / cum.cummax() - 1
    return {
        "ann_return_%": 100 * r.mean() * ann_factor,
        "ann_vol_%": 100 * r.std() * np.sqrt(ann_factor),
        "sharpe": r.mean() / r.std() * np.sqrt(ann_factor),
        "max_drawdown_%": 100 * dd.min(),
    }


# --------------------------------------------------------------------------- trading frictions
def one_way_turnover_pct(bt: pd.DataFrame) -> pd.Series:
    """Daily traded notional as % of the gross book (long 1 + short 1 = 2): sum|dw| / 2 * 100."""
    return bt["turnover"] / 2 * 100


def cost_sweep(bt: pd.DataFrame, half_spreads_bps, ann_factor: int = 252) -> pd.DataFrame:
    """Sharpe / annual return of the long-short when every unit traded pays ``half_spread`` (bps).

    Paying the half-spread on each trade = buying at the ask and selling at the bid
    relative to the mid-price used for the paper returns.
    """
    rows = []
    for c in half_spreads_bps:
        net = bt["gross"] - bt["turnover"] * c / 100.0  # returns in %, 1bp = 0.01%
        r = net / 100
        rows.append({"half_spread_bps": c, "sharpe": r.mean() / r.std() * np.sqrt(ann_factor),
                     "ann_return_%": 100 * r.mean() * ann_factor})
    return pd.DataFrame(rows).set_index("half_spread_bps")


def breakeven_cost_bps(bt: pd.DataFrame) -> float:
    """Half-spread (bps per unit traded) at which the average net return is zero."""
    return float(bt["gross"].mean() / bt["turnover"].mean() * 100)


def rolling_sharpe(daily_ret_pct: pd.Series, window: int = 63, ann_factor: int = 252) -> pd.Series:
    r = daily_ret_pct / 100
    return r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(ann_factor)

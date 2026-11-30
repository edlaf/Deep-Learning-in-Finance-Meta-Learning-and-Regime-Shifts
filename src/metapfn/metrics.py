"""Evaluation metrics used in the paper (and a few it omits).

* daily rank IC  : Spearman correlation between predictions and realised
                   next-day returns across all stocks of a date;
* IR             : mean(IC) / std(IC) (per-period, *not* annualised - as in the paper);
* bootstrap IR   : distribution of the IR over resampled days (paper's box plots);
* trading is evaluated with ONE strategy only: the daily mean-variance portfolio of
  ``metapfn.portfolio`` (L1 execution costs, positions held over the next period).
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


def rolling_sharpe(daily_ret_pct: pd.Series, window: int = 63, ann_factor: int = 252) -> pd.Series:
    r = daily_ret_pct / 100
    return r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(ann_factor)


def decile_returns(df: pd.DataFrame, pred: str, ret: str = "target", n: int = 10) -> pd.DataFrame:
    """Equal-weight excess return of each prediction decile, sorted with information at t and
    held over the NEXT period (same timing as the strategy): one column per decile, one row per date."""
    d = df[["date", "id", pred, ret]].sort_values(["id", "date"]).copy()
    d["next"] = d.groupby("id")[ret].shift(-1)
    d = d.dropna(subset=[pred, "next"])
    d["bucket"] = d.groupby("date")[pred].transform(lambda x: pd.qcut(x.rank(method="first"), n, labels=False) + 1)
    d["excess"] = d["next"] - d.groupby("date")["next"].transform("mean")
    return d.groupby(["date", "bucket"])["excess"].mean().unstack()

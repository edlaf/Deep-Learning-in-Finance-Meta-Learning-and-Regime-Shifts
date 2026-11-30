"""From raw prices to the model-ready (date, stock) panel.

Timing convention (important for look-ahead bias)
--------------------------------------------------
For a stock ``i`` on trading day ``t``:

* features ``x_{i,t}`` use prices up to and including the close of ``t``;
* ``ret_{i,t}``    = close(t-1) -> close(t) return   (known at close t);
* ``target_{i,t}`` = close(t)   -> close(t+1) return (the label, unknown at t).

An episode that predicts day ``t`` uses as *context* the pairs
``(x_{i,t-1}, target_{i,t-1})``; ``target_{i,t-1}`` is the return realised
between t-1 and t, hence observable at the close of ``t``.  The context is
therefore legitimately available when the forecast for ``t -> t+1`` is made.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..config import DataConfig
from .features import FEATURE_NAMES, compute_features, stack_features, to_wide


def _paper_normalize(df: pd.DataFrame, cols: list[str], winsor: float) -> pd.DataFrame:
    """Paper, Sec. 4: "We impute missing values using cross-sectional medians at
    each time t. All features are winsorized at the 1st and 99th percentiles and
    standardized cross-sectionally."  Done in that order, date by date."""
    out = df.copy()
    dates = out["date"].to_numpy()
    q = out.groupby("date")[cols].quantile([winsor, 0.5, 1 - winsor])
    lo = q.xs(winsor, level=1).reindex(dates).to_numpy()
    med = q.xs(0.5, level=1).reindex(dates).to_numpy()
    hi = q.xs(1 - winsor, level=1).reindex(dates).to_numpy()
    x = out[cols].to_numpy(np.float64)
    x = np.where(np.isnan(x), med, x)  # 1. cross-sectional median imputation
    x = np.clip(x, lo, hi)  # 2. winsorisation at [1%, 99%]
    out[cols] = x
    g = out.groupby("date")[cols]  # 3. cross-sectional standardisation
    out[cols] = (out[cols] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return out


def cross_sectional_normalize(
    df: pd.DataFrame, cols: list[str], method: str = "paper", winsor: float = 0.01
) -> pd.DataFrame:
    """Normalise each feature within each date.

    ``paper`` (default) reproduces the paper's preprocessing; ``rank_gauss`` /
    ``rank_uniform`` are rank-based alternatives.  Values still missing after
    normalisation (a feature entirely absent on a date) are set to 0.
    """
    if method == "paper":
        out = _paper_normalize(df, cols, winsor)
        out[cols] = out[cols].fillna(0.0).astype(np.float32)
        return out
    out = df.copy()
    g = out.groupby("date")[cols]
    if method == "rank_gauss":
        rank = g.rank(method="average")
        count = g.transform("count")
        out[cols] = norm.ppf((rank - 0.5) / count)
    elif method == "rank_uniform":
        rank = g.rank(method="average")
        count = g.transform("count")
        out[cols] = 2 * (rank - 0.5) / count - 1
    else:
        raise ValueError(f"unknown normalisation {method!r}")
    out[cols] = out[cols].fillna(0.0).astype(np.float32)
    return out


def build_panel(prices: pd.DataFrame, cfg: DataConfig) -> dict[str, pd.DataFrame]:
    """Compute features, labels, eligibility filters and the market series.

    Returns a dict with three long tables: ``features`` (raw), ``panel``
    (normalised, model-ready) and ``market`` (daily market statistics).
    """
    wide = to_wide(prices, cfg.max_abs_return)
    feats = compute_features(wide)
    ret = wide["ret"]
    target = ret.shift(-1)  # close(t) -> close(t+1)

    # ---------------------------------------------------------------- filters
    dollar_vol_20 = (wide["close_raw"] * wide["volume"]).rolling(20).mean()
    history = wide["close"].notna().rolling(252, min_periods=1).sum()
    eligible = (
        (wide["close_raw"] >= cfg.min_price)
        & (dollar_vol_20 >= cfg.min_dollar_volume)
        & (history >= 200)
        & ret.notna()
        & target.notna()
    )

    raw = stack_features(feats)
    labels = pd.DataFrame(
        {"ret": (100 * ret).stack(future_stack=True), "target": (100 * target).stack(future_stack=True),
         "eligible": eligible.stack(future_stack=True)}
    )
    labels.index.names = ["date", "ticker"]
    raw = raw.merge(labels.reset_index(), on=["date", "ticker"], how="inner")
    raw = raw[raw["eligible"].astype(bool)].drop(columns="eligible").reset_index(drop=True)

    # ---------------------------------------------------------------- panel
    panel = cross_sectional_normalize(raw, FEATURE_NAMES, cfg.feature_norm, cfg.winsor)
    panel = panel.rename(columns={"ticker": "id"})
    panel = panel[["date", "id", "ret", "target", *FEATURE_NAMES]]
    panel[["ret", "target"]] = panel[["ret", "target"]].astype(np.float32)
    panel = panel.sort_values(["date", "id"]).reset_index(drop=True)

    # ---------------------------------------------------------------- market
    mkt = panel.groupby("date").agg(ew_ret=("ret", "mean"), n_stocks=("id", "size"), xs_disp=("ret", "std"))
    mkt["rv_5"] = mkt["ew_ret"].rolling(5).std()
    mkt["rv_20"] = mkt["ew_ret"].rolling(20).std()
    market = mkt.reset_index()

    features_raw = raw.drop(columns=["ret", "target"]).astype({f: np.float32 for f in FEATURE_NAMES})
    return {"features": features_raw, "panel": panel, "market": market}

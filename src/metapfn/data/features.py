"""Stock characteristics computed from daily OHLCV.

The paper's Chinese A-share experiment uses 30 price/volume "alpha" factors
(ROC, ATR, MACD, ARBR, VR, rolling skew/kurtosis, up/down ratios, ...).  We
build the closest analogue that can be computed from free daily US data.

All computations are done on *wide* (date x ticker) matrices so they are
vectorised across stocks, and every feature at date ``t`` only uses
information available at the close of ``t`` (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_GROUPS: dict[str, list[str]] = {
    "momentum / reversal": ["rev_1d", "roc_5", "roc_20", "roc_60", "roc_120", "mom_12_1", "dist_52w_high"],
    "trend": ["ma_gap_5", "ma_gap_20", "ma_gap_60", "macd", "macd_hist", "rank_20"],
    "volatility / risk": [
        "atr_14", "vol_20", "vol_60", "vol_ratio", "hl_range_20", "beta_60", "idio_vol_60",
        "max_ret_20", "min_ret_20",
    ],
    "higher moments": ["skew_20", "kurt_20", "skew_60", "kurt_60", "sharpe_60"],
    "sentiment": ["up_ratio_10", "up_ratio_20", "ar_26", "br_26"],
    "volume / liquidity": ["vr_26", "vema_26", "log_dollar_vol_20", "amihud_20", "vpt_1d", "vol_trend"],
    "intraday": ["gap_1d", "intraday_1d"],
}
FEATURE_NAMES: list[str] = [f for group in FEATURE_GROUPS.values() for f in group]


def to_wide(prices: pd.DataFrame, max_abs_return: float = 0.5) -> dict[str, pd.DataFrame]:
    """Pivot the long price table into adjusted wide matrices."""
    def piv(col: str) -> pd.DataFrame:
        return prices.pivot(index="date", columns="ticker", values=col).sort_index()

    close_raw = piv("close")
    adj = piv("adj_close")
    factor = adj / close_raw  # dividend+split adjustment, applied to O/H/L too
    wide = {
        "open": piv("open") * factor,
        "high": piv("high") * factor,
        "low": piv("low") * factor,
        "close": adj,
        "close_raw": close_raw,
        "volume": piv("volume"),
    }
    ret = adj.pct_change(fill_method=None)
    ret = ret.where(ret.abs() <= max_abs_return)  # treat absurd jumps as missing data
    wide["ret"] = ret
    return wide


def _ratio(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
    return num / den.where(den.abs() > 1e-12)


def compute_features(wide: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return ``{feature_name: wide DataFrame}`` for every name in FEATURE_NAMES."""
    O, H, L, C, V, r = (wide[k] for k in ("open", "high", "low", "close", "volume", "ret"))
    Cp = C.shift(1)
    dollar_vol = wide["close_raw"] * V
    mkt = r.mean(axis=1)  # equal-weight market return
    f: dict[str, pd.DataFrame] = {}

    # momentum / reversal
    f["rev_1d"] = r
    for k in (5, 20, 60, 120):
        f[f"roc_{k}"] = C / C.shift(k) - 1
    f["mom_12_1"] = C.shift(21) / C.shift(252) - 1
    f["dist_52w_high"] = C / C.rolling(252, min_periods=200).max() - 1

    # trend
    for k in (5, 20, 60):
        f[f"ma_gap_{k}"] = C / C.rolling(k).mean() - 1
    macd = (C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()) / C
    f["macd"] = macd
    f["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    lo20, hi20 = C.rolling(20).min(), C.rolling(20).max()
    f["rank_20"] = _ratio(C - lo20, hi20 - lo20)

    # volatility / risk
    tr = np.maximum(np.maximum(H - L, (H - Cp).abs()), (L - Cp).abs())  # true range
    f["atr_14"] = tr.rolling(14).mean() / C
    f["vol_20"] = r.rolling(20).std()
    f["vol_60"] = r.rolling(60, min_periods=40).std()
    f["vol_ratio"] = _ratio(f["vol_20"], f["vol_60"])
    f["hl_range_20"] = ((H - L) / C).rolling(20).mean()
    m_mean = mkt.rolling(60, min_periods=40).mean()
    m_var = mkt.rolling(60, min_periods=40).var()
    cov = r.mul(mkt, axis=0).rolling(60, min_periods=40).mean() - r.rolling(60, min_periods=40).mean().mul(m_mean, axis=0)
    beta = cov.div(m_var, axis=0)
    f["beta_60"] = beta
    f["idio_vol_60"] = np.sqrt((f["vol_60"] ** 2 - beta.pow(2).mul(m_var, axis=0)).clip(lower=0))
    f["max_ret_20"] = r.rolling(20).max()
    f["min_ret_20"] = r.rolling(20).min()

    # higher moments
    f["skew_20"] = r.rolling(20).skew()
    f["kurt_20"] = r.rolling(20).kurt()
    f["skew_60"] = r.rolling(60, min_periods=40).skew()
    f["kurt_60"] = r.rolling(60, min_periods=40).kurt()
    f["sharpe_60"] = _ratio(r.rolling(60, min_periods=40).mean(), f["vol_60"])

    # sentiment (up/down day ratios, AR/BR popularity indicators)
    up = (r > 0).astype(float).where(r.notna())
    f["up_ratio_10"] = up.rolling(10).mean()
    f["up_ratio_20"] = up.rolling(20).mean()
    f["ar_26"] = np.log1p(_ratio((H - O).rolling(26).sum(), (O - L).rolling(26).sum()).clip(lower=0))
    f["br_26"] = np.log1p(_ratio((H - Cp).clip(lower=0).rolling(26).sum(), (Cp - L).clip(lower=0).rolling(26).sum()).clip(lower=0))

    # volume / liquidity
    up_vol = (V * (r > 0)).rolling(26).sum()
    dn_vol = (V * (r < 0)).rolling(26).sum()
    f["vr_26"] = np.log1p(_ratio(up_vol, dn_vol).clip(lower=0))
    f["vema_26"] = _ratio(V, V.ewm(span=26, adjust=False).mean())
    f["log_dollar_vol_20"] = np.log(dollar_vol.rolling(20).mean().where(lambda x: x > 0))
    f["amihud_20"] = np.log1p(1e9 * _ratio(r.abs(), dollar_vol).rolling(20).mean())
    f["vpt_1d"] = r * _ratio(V, V.rolling(20).mean())
    f["vol_trend"] = _ratio(V.rolling(5).mean(), V.rolling(60, min_periods=40).mean())

    # intraday
    f["gap_1d"] = O / Cp - 1
    f["intraday_1d"] = C / O - 1

    missing = set(FEATURE_NAMES) - set(f)
    assert not missing, missing
    return {k: f[k].replace([np.inf, -np.inf], np.nan) for k in FEATURE_NAMES}


def stack_features(feats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide dict -> long DataFrame [date, ticker, feat_1, ..., feat_k]."""
    cols = {name: m.stack(future_stack=True) for name, m in feats.items()}
    long = pd.DataFrame(cols)
    long.index.names = ["date", "ticker"]
    return long.reset_index()

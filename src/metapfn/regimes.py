"""Regime-shift days, proxied by large volatility shifts.

The paper evaluates performance "during regime changes, proxied by large
volatility shifts" (its official notebook hard-codes a handful of 2022 dates).
We make the rule explicit and reproducible:

    sigma_t  = std of the equal-weight market return over the last ``window`` days
    shift_t  = | log sigma_t - log sigma_{t-lag} |

A test day is a *regime-shift day* if ``shift_t`` is in the top ``1 - q``
quantile of the test period.  ``shift_t`` only uses returns up to day ``t``,
so the classification is known when the forecast for ``t -> t+1`` is made.

``method="vix"`` uses | log VIX_t - log VIX_{t-lag} | instead (downloaded from
Yahoo Finance, ticker ^VIX).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def realized_vol_shift(market: pd.DataFrame, window: int = 5, lag: int = 5) -> pd.Series:
    m = market.set_index("date").sort_index()
    sigma = m["ew_ret"].rolling(window).std()
    return np.log(sigma).diff(lag).abs().rename("vol_shift")


def vix_shift(start: str, end: str | None = None, lag: int = 5) -> pd.Series:
    import yfinance as yf

    vix = yf.download("^VIX", start=start, end=end, progress=False, auto_adjust=False)["Close"].squeeze()
    vix.index = pd.to_datetime(vix.index).tz_localize(None).normalize()
    return np.log(vix).diff(lag).abs().rename("vol_shift")


def volatility_shift(market: pd.DataFrame, method: str = "realized", window: int = 5, lag: int = 5) -> pd.Series:
    if method == "realized":
        return realized_vol_shift(market, window, lag)
    if method == "vix":
        return vix_shift(str(market["date"].min().date()), lag=lag)
    raise ValueError(f"unknown regime method {method!r}")


def regime_days(shift: pd.Series, dates, quantile: float = 0.95) -> pd.DatetimeIndex:
    """Dates (within ``dates``) whose volatility shift is above the ``quantile``."""
    s = shift.reindex(pd.DatetimeIndex(dates)).dropna()
    return s.index[s >= s.quantile(quantile)]


def shift_buckets(shift: pd.Series, dates, n: int = 5) -> pd.Series:
    """Quantile bucket (1 = calmest ... n = largest shift) of every test date."""
    s = shift.reindex(pd.DatetimeIndex(dates)).dropna()
    return pd.qcut(s, n, labels=False) + 1

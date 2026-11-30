"""Daily OHLCV download from Yahoo Finance (via ``yfinance``)."""
from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
import yfinance as yf

from ..utils import get_logger

log = get_logger()

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]


def _chunks(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def download_prices(
    tickers: list[str],
    start: str,
    end: Optional[str] = None,
    chunk_size: int = 50,
) -> pd.DataFrame:
    """Download daily bars and return a *long* table with ``PRICE_COLUMNS``.

    ``close`` is the raw (split-adjusted by Yahoo) close, ``adj_close`` also
    includes dividends.  Rows with a missing close are dropped.
    """
    frames = []
    for i, batch in enumerate(_chunks(list(tickers), chunk_size)):
        log.info(f"Downloading batch {i + 1} ({len(batch)} tickers)...")
        raw = yf.download(
            batch,
            start=start,
            end=end,
            auto_adjust=False,
            actions=False,
            progress=False,
            group_by="column",
            threads=True,
        )
        if raw.empty:
            continue
        if not isinstance(raw.columns, pd.MultiIndex):  # single ticker edge case
            raw.columns = pd.MultiIndex.from_product([raw.columns, batch])
        long = raw.stack(level=1, future_stack=True).reset_index()
        long.columns = [str(c) for c in long.columns]
        long = long.rename(
            columns={
                "Date": "date",
                "Ticker": "ticker",
                "level_1": "ticker",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        frames.append(long[PRICE_COLUMNS])
    if not frames:
        raise RuntimeError("No price data downloaded - check the network / tickers.")
    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.normalize()
    prices = prices.dropna(subset=["close", "adj_close"])
    prices = prices[(prices["close"] > 0) & (prices["adj_close"] > 0)]
    return prices.sort_values(["ticker", "date"]).reset_index(drop=True)

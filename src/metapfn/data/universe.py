"""Stock universe definition.

Default universe = *current* S&P 500 constituents scraped from Wikipedia.
This is survivorship-biased (firms that left the index are missing); the bias
is discussed in the README.  A custom universe can be given as a CSV file with
a ``ticker`` column.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def to_yahoo_symbol(ticker: str) -> str:
    """Wikipedia uses ``BRK.B``; Yahoo Finance uses ``BRK-B``."""
    return ticker.strip().upper().replace(".", "-")


def fetch_sp500_constituents() -> pd.DataFrame:
    resp = requests.get(WIKI_SP500, headers={"User-Agent": "Mozilla/5.0 (academic research)"}, timeout=30)
    resp.raise_for_status()
    table = pd.read_html(io.StringIO(resp.text))[0]
    out = pd.DataFrame(
        {
            "ticker": table["Symbol"].map(to_yahoo_symbol),
            "name": table["Security"],
            "sector": table["GICS Sector"],
            "sub_industry": table["GICS Sub-Industry"],
            "date_added": pd.to_datetime(table["Date added"], errors="coerce"),
        }
    )
    return out.drop_duplicates("ticker").sort_values("ticker").reset_index(drop=True)


def load_universe(spec: str = "sp500", max_tickers: Optional[int] = None) -> pd.DataFrame:
    """Return a DataFrame with at least a ``ticker`` column."""
    if spec == "sp500":
        uni = fetch_sp500_constituents()
    else:
        uni = pd.read_csv(Path(spec))
        if "ticker" not in uni.columns:
            raise ValueError(f"{spec} must contain a 'ticker' column")
        uni["ticker"] = uni["ticker"].map(to_yahoo_symbol)
        for col in ("name", "sector", "sub_industry"):
            if col not in uni.columns:
                uni[col] = None
        if "date_added" not in uni.columns:
            uni["date_added"] = pd.NaT
    if max_tickers is not None and max_tickers < len(uni):
        # random (seeded) rather than alphabetical, to avoid an "A-names" universe
        uni = uni.sample(n=max_tickers, random_state=0).sort_values("ticker")
    return uni.reset_index(drop=True)

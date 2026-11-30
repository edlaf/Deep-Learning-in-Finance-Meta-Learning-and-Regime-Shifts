"""Data layer: raw data -> features -> model-ready panel (every stage stored in DuckDB).

Two sources are supported (``DataConfig.source``):

* ``intraday`` (headline): 15-minute bars of US stocks with vendor-residualised
  returns, 2010-2014 -> daily residual-return panel (see ``intraday.py``);
* ``yahoo``: daily OHLCV of the current S&P 500 from Yahoo Finance
  (see ``download.py`` / ``features.py`` / ``panel.py``).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import DataConfig
from ..utils import get_logger
from .database import MarketDatabase
from .download import download_prices
from .features import FEATURE_GROUPS, FEATURE_NAMES
from .intraday import INTRADAY_FEATURE_GROUPS, INTRADAY_FEATURES, build_intraday_panel, daily_from_bars, load_bars
from .panel import build_panel
from .universe import load_universe

__all__ = ["MarketDatabase", "build_database", "feature_groups"]

log = get_logger()


def feature_groups(source: str) -> dict[str, list[str]]:
    return INTRADAY_FEATURE_GROUPS if source == "intraday" else FEATURE_GROUPS


def _store(db: MarketDatabase, tables: dict, cfg: DataConfig) -> None:
    for name in ("features", "panel", "market"):
        db.replace_table(name, tables[name])
        db.log(name, len(tables[name]), {k: v for k, v in vars(cfg).items()})
        log.info(f"  table {name:<9} {len(tables[name]):>10,} rows")
    Path(cfg.panel_parquet).parent.mkdir(parents=True, exist_ok=True)
    tables["panel"].to_parquet(cfg.panel_parquet, index=False)


def _build_intraday(db: MarketDatabase, cfg: DataConfig, refresh: bool) -> None:
    if refresh or not db.has_table("intraday_bars"):
        log.info(f"Loading intraday CSVs from {cfg.intraday_dir} ...")
        n = load_bars(db, cfg.intraday_dir)
        log.info(f"  intraday_bars: {n:,} rows")
    log.info("Aggregating bars to daily (table daily_resid) ...")
    daily = daily_from_bars(db, cfg.daily_parquet)
    log.info(f"  daily_resid: {len(daily):,} rows -> {cfg.daily_parquet}")
    ff = None
    if cfg.ff_path and Path(cfg.ff_path).exists():
        ff = pd.read_parquet(cfg.ff_path)
        ff["date"] = pd.to_datetime(ff["date"])
        db.replace_table("ff5_daily", ff)
    tables = build_intraday_panel(daily, ff, cfg.warmup_days, cfg.feature_norm, cfg.winsor)
    db.con.execute("DELETE FROM universe")
    db.upsert_universe(tables["universe_ids"])
    log.info(f"  always-present universe: {len(tables['universe_ids'])} stocks")
    _store(db, tables, cfg)


def _build_yahoo(db: MarketDatabase, cfg: DataConfig, refresh: bool) -> None:
    universe = load_universe(cfg.universe, cfg.max_tickers)
    db.upsert_universe(universe)
    n_prices = db.sql("SELECT COUNT(*) AS n FROM prices")["n"].iloc[0]
    if refresh or n_prices == 0:
        log.info(f"Downloading prices for {len(universe)} tickers from {cfg.start}...")
        db.upsert_prices(download_prices(universe["ticker"].tolist(), cfg.start, cfg.end))
    else:
        log.info(f"Using {n_prices:,} cached price rows (refresh=True to re-download).")
    prices = db.sql(
        "SELECT p.* FROM prices p JOIN universe u USING (ticker) WHERE p.date >= ? ORDER BY ticker, date",
        [cfg.start],
    )
    if cfg.end is not None:
        prices = prices[prices["date"] < cfg.end]
    log.info(f"Building features / panel from {len(prices):,} price rows...")
    _store(db, build_panel(prices, cfg), cfg)


def _build_parquet(db: MarketDatabase, cfg: DataConfig) -> None:
    """A ready panel (the authors' CSI 500 file): ``date, id, target`` (fraction) + features.
    ``ret`` (return realised and known at t) is the previous day's target of the same stock."""
    import numpy as np

    from .panel import cross_sectional_normalize

    raw = pd.read_parquet(cfg.parquet_path)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    feats = [c for c in raw.columns if c not in ("date", "id", "target")]
    raw["target"] = 100 * raw["target"]
    raw = raw.sort_values(["id", "date"])
    raw["ret"] = raw.groupby("id")["target"].shift(1)
    raw = raw.dropna(subset=["ret", "target"])
    panel = cross_sectional_normalize(raw, feats, cfg.feature_norm, cfg.winsor)
    panel = panel[["date", "id", "ret", "target", *feats]].sort_values(["date", "id"]).reset_index(drop=True)
    panel[["ret", "target"]] = panel[["ret", "target"]].astype(np.float32)
    mkt = panel.groupby("date").agg(ew_ret=("ret", "mean"), n_stocks=("id", "size"), xs_disp=("ret", "std"))
    mkt["rv_5"], mkt["rv_20"] = mkt["ew_ret"].rolling(5).std(), mkt["ew_ret"].rolling(20).std()
    db.con.execute("DELETE FROM universe")
    db.upsert_universe(pd.DataFrame({"ticker": panel["id"].unique(), "name": None, "sector": None,
                                     "sub_industry": None, "date_added": pd.NaT}))
    _store(db, {"features": raw[["date", "id", *feats]], "panel": panel, "market": mkt.reset_index()}, cfg)


def build_database(cfg: DataConfig, refresh: bool = False) -> MarketDatabase:
    """End-to-end data build; raw inputs are cached, derived tables always rebuilt."""
    db = MarketDatabase(cfg.db_path)
    if cfg.source == "intraday":
        _build_intraday(db, cfg, refresh)
    elif cfg.source == "yahoo":
        _build_yahoo(db, cfg, refresh)
    elif cfg.source == "parquet":
        _build_parquet(db, cfg)
    else:
        raise ValueError(f"unknown data source {cfg.source!r}")
    return db

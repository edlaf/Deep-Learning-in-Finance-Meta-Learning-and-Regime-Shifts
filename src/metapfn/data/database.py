"""DuckDB-backed market database.

One file (``data/market.duckdb``) holds every stage of the data pipeline, so
each stage can be inspected with plain SQL:

==============  ==============================================================
table           content
==============  ==============================================================
``universe``    ticker metadata (name, GICS sector, date added to the index)
``prices``      raw daily OHLCV, one row per (ticker, date) - primary key
``features``    raw (un-normalised) stock characteristics, one row per stock-day
``panel``       model-ready panel: cross-sectionally normalised features,
                realised return ``ret`` (t-1 -> t) and label ``target`` (t -> t+1)
``market``      daily market series: equal-weight return, realised volatility
``build_log``   audit trail: what was built, when, how many rows
==============  ==============================================================

Example::

    db = MarketDatabase("data/market.duckdb")
    db.sql("SELECT date, COUNT(*) FROM panel GROUP BY 1 ORDER BY 1 DESC LIMIT 5")
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import duckdb
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS universe (
    ticker       VARCHAR PRIMARY KEY,
    name         VARCHAR,
    sector       VARCHAR,
    sub_industry VARCHAR,
    date_added   DATE
);
CREATE TABLE IF NOT EXISTS prices (
    date      DATE    NOT NULL,
    ticker    VARCHAR NOT NULL,
    open      DOUBLE,
    high      DOUBLE,
    low       DOUBLE,
    close     DOUBLE  NOT NULL,
    adj_close DOUBLE  NOT NULL,
    volume    DOUBLE,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS build_log (
    built_at TIMESTAMP,
    step     VARCHAR,
    n_rows   BIGINT,
    params   VARCHAR
);
"""


class MarketDatabase:
    def __init__(self, path: str | Path, read_only: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path), read_only=read_only)
        if not read_only:
            self.con.execute(SCHEMA)

    # ------------------------------------------------------------ generic
    def sql(self, query: str, params: Optional[Sequence] = None) -> pd.DataFrame:
        return self.con.execute(query, params or []).df()

    def tables(self) -> list[str]:
        return self.sql("SELECT table_name FROM information_schema.tables ORDER BY 1")["table_name"].tolist()

    def has_table(self, name: str) -> bool:
        return name in self.tables()

    def replace_table(self, name: str, df: pd.DataFrame) -> None:
        """(Re)create ``name`` from a DataFrame (used for derived tables)."""
        self.con.register("_tmp_df", df)
        self.con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
        self.con.unregister("_tmp_df")

    def read_table(
        self,
        name: str,
        columns: Optional[Sequence[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
        where, params = [], []
        if start is not None:
            where.append("date >= ?")
            params.append(start)
        if end is not None:
            where.append("date < ?")
            params.append(end)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        order = "ORDER BY date, ticker" if name in ("prices",) else ("ORDER BY date, id" if name == "panel" else "")
        df = self.sql(f"SELECT {cols} FROM {name} {clause} {order}", params)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df

    def log(self, step: str, n_rows: int, params: Optional[dict] = None) -> None:
        self.con.execute(
            "INSERT INTO build_log VALUES (?, ?, ?, ?)",
            [datetime.now(), step, int(n_rows), json.dumps(params or {}, default=str)],
        )

    # ------------------------------------------------------------ typed writers
    def upsert_universe(self, uni: pd.DataFrame) -> None:
        cols = ["ticker", "name", "sector", "sub_industry", "date_added"]
        self.con.register("_uni", uni[cols])
        self.con.execute("INSERT OR REPLACE INTO universe SELECT * FROM _uni")
        self.con.unregister("_uni")
        self.log("universe", len(uni))

    def upsert_prices(self, prices: pd.DataFrame) -> None:
        cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
        self.con.register("_px", prices[cols])
        self.con.execute("INSERT OR REPLACE INTO prices SELECT * FROM _px")
        self.con.unregister("_px")
        self.log("prices", len(prices))

    # ------------------------------------------------------------ readers
    def read_panel(self, start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
        return self.read_table("panel", start=start, end=end)

    def feature_names(self) -> list[str]:
        cols = self.sql("SELECT * FROM panel LIMIT 0").columns
        return [c for c in cols if c not in ("date", "id", "ret", "target")]

    def summary(self) -> pd.DataFrame:
        rows = []
        for t in self.tables():
            n = self.sql(f"SELECT COUNT(*) AS n FROM {t}")["n"].iloc[0]
            cols = self.sql(f"SELECT * FROM {t} LIMIT 0").columns
            span = ""
            if "date" in cols:
                r = self.sql(f"SELECT MIN(date) AS a, MAX(date) AS b FROM {t}").iloc[0]
                span = f"{pd.Timestamp(r.a).date()} -> {pd.Timestamp(r.b).date()}"
            rows.append({"table": t, "rows": int(n), "columns": len(cols), "date_range": span})
        return pd.DataFrame(rows)

    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

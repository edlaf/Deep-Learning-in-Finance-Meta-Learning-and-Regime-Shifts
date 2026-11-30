"""US daily panel built from 15-minute intraday bars with *residualised* returns.

Raw input (one CSV per trading day, ``YYYYMMDD.csv``)::

    Date, Time, Id, CumReturnResid, CumReturnRaw, CumVolume

* 26 bars per day (09:45 ... 16:00); cumulative quantities are measured from
  the *previous close*, so the 09:45 value contains the overnight gap and the
  16:00 value is the close-to-close daily return.
* ``CumReturnResid`` is the return net of common factors (residualised by the
  data vendor), ``CumReturnRaw`` the plain return.

Pipeline
--------
1. ``load_bars``      : all CSVs -> DuckDB table ``intraday_bars`` (SQL, no pandas loop)
2. ``daily_from_bars``: one row per (date, id) with daily returns and intraday
                        statistics -> table ``daily_resid`` (+ parquet export)
3. ``always_present`` : keep only stocks observed on *every* day (the user's
                        choice - it introduces a mild look-ahead/survivorship bias)
4. ``build_intraday_panel``: daily + intraday + Fama-French-beta features,
                        label = next-day residual return.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .database import MarketDatabase
from .panel import cross_sectional_normalize

INTRADAY_FEATURE_GROUPS: dict[str, list[str]] = {
    "residual reversal / momentum": ["res_1d", "res_5d", "res_20d", "res_60d", "res_120d"],
    "raw momentum / trend": ["raw_1d", "raw_5d", "raw_20d", "raw_60d", "raw_120d", "ma_gap_20", "dist_high_60"],
    "risk": [
        "vol_raw_20", "vol_res_20", "vol_res_60", "vol_ratio_20_60", "idio_share_60",
        "max_res_20", "min_res_20", "skew_res_20", "kurt_res_60",
    ],
    "intraday (high-frequency)": [
        "rv_intra_res", "rv_intra_res_20", "rv_intra_raw_20", "range_intra_5", "close_loc_5",
        "open15_res", "open15_res_5", "last30_res", "last30_res_5", "midday_res",
    ],
    "volume / liquidity": ["log_volume_20", "volume_surprise", "volume_trend", "open_vol_share_20",
                           "close_vol_share_20", "amihud_20"],
    "factor exposures (FF5, 60d)": ["beta_mkt_60", "beta_smb_60", "beta_hml_60", "beta_rmw_60", "beta_cma_60"],
}
INTRADAY_FEATURES: list[str] = [f for g in INTRADAY_FEATURE_GROUPS.values() for f in g]


# --------------------------------------------------------------------------- 1. bars
def load_bars(db: MarketDatabase, csv_dir: str | Path) -> int:
    """Load every ``*.csv`` of ``csv_dir`` into the ``intraday_bars`` table."""
    pattern = str(Path(csv_dir).expanduser().resolve() / "*.csv")
    db.con.execute(
        f"""
        CREATE OR REPLACE TABLE intraday_bars AS
        SELECT strptime(CAST(Date AS VARCHAR), '%Y%m%d')::DATE AS date,
               substr(Time, 1, 5)                               AS time,
               Id                                               AS id,
               CAST(CumReturnRaw   AS DOUBLE)                   AS cum_raw,
               CAST(CumReturnResid AS DOUBLE)                   AS cum_res,
               CAST(CumVolume      AS DOUBLE)                   AS cum_volume
        FROM read_csv('{pattern}', header = true,
                      columns = {{'Date': 'BIGINT', 'Time': 'VARCHAR', 'Id': 'VARCHAR',
                                 'CumReturnResid': 'DOUBLE', 'CumReturnRaw': 'DOUBLE',
                                 'CumVolume': 'DOUBLE'}})
        """
    )
    n = db.sql("SELECT COUNT(*) AS n FROM intraday_bars")["n"].iloc[0]
    db.log("intraday_bars", n, {"csv_dir": str(csv_dir)})
    return int(n)


# --------------------------------------------------------------------------- 2. daily
DAILY_SQL = """
CREATE OR REPLACE TABLE daily_resid AS
WITH b AS (
    SELECT *,
           (1 + cum_raw) / (1 + LAG(cum_raw) OVER w) - 1 AS d_raw,   -- 15-min raw return
           cum_res - LAG(cum_res) OVER w                AS d_res    -- 15-min residual return
    FROM intraday_bars
    WINDOW w AS (PARTITION BY id, date ORDER BY time)
)
SELECT date, id,
       MAX(cum_raw)    FILTER (WHERE time = '16:00') AS ret_raw,     -- close(t-1) -> close(t)
       MAX(cum_res)    FILTER (WHERE time = '16:00') AS ret_res,     -- residual daily return
       MAX(cum_volume) FILTER (WHERE time = '16:00') AS volume,
       MAX(cum_res)    FILTER (WHERE time = '09:45') AS open15_res,  -- overnight + first 15 min
       MAX(cum_raw)    FILTER (WHERE time = '09:45') AS open15_raw,
       MAX(cum_res)    FILTER (WHERE time = '15:30') AS c1530_res,
       MAX(cum_volume) FILTER (WHERE time = '09:45') AS volume_open15,
       MAX(cum_volume) FILTER (WHERE time = '15:30') AS volume_1530,
       SQRT(SUM(d_raw * d_raw))                      AS rv_intra_raw, -- realised vol, 09:45-16:00
       SQRT(SUM(d_res * d_res))                      AS rv_intra_res,
       MAX(cum_raw) - MIN(cum_raw)                   AS range_intra,
       (MAX(cum_raw) FILTER (WHERE time = '16:00') - MIN(cum_raw))
         / NULLIF(MAX(cum_raw) - MIN(cum_raw), 0)    AS close_loc,    -- 0 = closes at low, 1 = at high
       COUNT(cum_raw)                                AS n_bars
FROM b
GROUP BY date, id
ORDER BY date, id
"""


def daily_from_bars(db: MarketDatabase, parquet_path: Optional[str | Path] = None) -> pd.DataFrame:
    """Aggregate the bars to one row per (date, id); optionally export to parquet."""
    db.con.execute(DAILY_SQL)
    daily = db.read_table("daily_resid")
    db.log("daily_resid", len(daily))
    if parquet_path is not None:
        Path(parquet_path).parent.mkdir(parents=True, exist_ok=True)
        daily.to_parquet(parquet_path, index=False)
    return daily


def always_present(daily: pd.DataFrame) -> pd.Index:
    """Ids with a non-missing raw *and* residual close return on every date."""
    ok = daily.dropna(subset=["ret_raw", "ret_res"])
    n_dates = daily["date"].nunique()
    counts = ok.groupby("id")["date"].nunique()
    return counts.index[counts == n_dates]


# --------------------------------------------------------------------------- 4. features
def _wide(daily: pd.DataFrame, col: str) -> pd.DataFrame:
    return daily.pivot(index="date", columns="id", values=col).sort_index()


def _rolling_beta(y: pd.DataFrame, x: pd.Series, window: int, minp: int) -> pd.DataFrame:
    xm = x.rolling(window, min_periods=minp).mean()
    xv = x.rolling(window, min_periods=minp).var()
    cov = y.mul(x, axis=0).rolling(window, min_periods=minp).mean() - y.rolling(window, min_periods=minp).mean().mul(xm, axis=0)
    return cov.div(xv, axis=0) * window / (window - 1)


def compute_intraday_features(daily: pd.DataFrame, ff: Optional[pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """All features at date t use data up to the close of t."""
    raw, res, vol = _wide(daily, "ret_raw"), _wide(daily, "ret_res"), _wide(daily, "volume")
    w = {c: _wide(daily, c) for c in ["open15_res", "c1530_res", "volume_open15", "volume_1530",
                                      "rv_intra_raw", "rv_intra_res", "range_intra", "close_loc"]}
    px = (1 + raw.fillna(0)).cumprod()
    f: dict[str, pd.DataFrame] = {}

    for k in (1, 5, 20, 60, 120):
        f[f"res_{k}d"] = res.rolling(k, min_periods=max(1, int(0.8 * k))).sum()
        f[f"raw_{k}d"] = px / px.shift(k) - 1
    f["ma_gap_20"] = px / px.rolling(20).mean() - 1
    f["dist_high_60"] = px / px.rolling(60).max() - 1

    f["vol_raw_20"] = raw.rolling(20).std()
    f["vol_res_20"] = res.rolling(20).std()
    f["vol_res_60"] = res.rolling(60, min_periods=40).std()
    f["vol_ratio_20_60"] = f["vol_res_20"] / f["vol_res_60"]
    f["idio_share_60"] = f["vol_res_60"] / raw.rolling(60, min_periods=40).std()
    f["max_res_20"] = res.rolling(20).max()
    f["min_res_20"] = res.rolling(20).min()
    f["skew_res_20"] = res.rolling(20).skew()
    f["kurt_res_60"] = res.rolling(60, min_periods=40).kurt()

    f["rv_intra_res"] = w["rv_intra_res"]
    f["rv_intra_res_20"] = w["rv_intra_res"].rolling(20).mean()
    f["rv_intra_raw_20"] = w["rv_intra_raw"].rolling(20).mean()
    f["range_intra_5"] = w["range_intra"].rolling(5).mean()
    f["close_loc_5"] = w["close_loc"].rolling(5, min_periods=3).mean()
    f["open15_res"] = w["open15_res"]
    f["open15_res_5"] = w["open15_res"].rolling(5).sum()
    last30 = res - w["c1530_res"]
    f["last30_res"] = last30
    f["last30_res_5"] = last30.rolling(5).sum()
    f["midday_res"] = w["c1530_res"] - w["open15_res"]

    v = vol.where(vol > 0)
    f["log_volume_20"] = np.log(v.rolling(20, min_periods=15).mean())
    f["volume_surprise"] = np.log(v / v.rolling(20, min_periods=15).mean())
    f["volume_trend"] = np.log(v.rolling(5).mean() / v.rolling(60, min_periods=40).mean())
    f["open_vol_share_20"] = (w["volume_open15"] / v).rolling(20, min_periods=15).mean()
    f["close_vol_share_20"] = ((v - w["volume_1530"]) / v).rolling(20, min_periods=15).mean()
    f["amihud_20"] = np.log1p(1e9 * (res.abs() / v).rolling(20, min_periods=15).mean())

    if ff is not None:
        ff = ff.set_index("date").reindex(raw.index)
        excess = raw.sub(ff["rf"], axis=0)
        for fac in ("mkt", "smb", "hml", "rmw", "cma"):
            col = "mktrf" if fac == "mkt" else fac
            f[f"beta_{fac}_60"] = _rolling_beta(excess, ff[col], 60, 40)
    else:
        for fac in ("mkt", "smb", "hml", "rmw", "cma"):
            f[f"beta_{fac}_60"] = raw * np.nan

    return {k: f[k].replace([np.inf, -np.inf], np.nan) for k in INTRADAY_FEATURES}


def build_intraday_panel(
    daily: pd.DataFrame,
    ff: Optional[pd.DataFrame],
    warmup_days: int = 120,
    norm: str = "paper",
    winsor: float = 0.01,
) -> dict[str, pd.DataFrame]:
    """Panel with ``ret`` = residual return of day t (%), ``target`` = residual return of t+1 (%)."""
    keep = always_present(daily)
    daily = daily[daily["id"].isin(keep)]
    feats = compute_intraday_features(daily, ff)
    res = _wide(daily, "ret_res")
    long = pd.DataFrame({k: m.stack(future_stack=True) for k, m in feats.items()})
    long["ret"] = 100 * res.stack(future_stack=True)
    long["target"] = 100 * res.shift(-1).stack(future_stack=True)
    long.index.names = ["date", "id"]
    long = long.reset_index()
    dates = np.sort(long["date"].unique())
    long = long[(long["date"] >= dates[warmup_days]) & long["target"].notna()]

    raw_features = long[["date", "id", *INTRADAY_FEATURES]].copy()
    panel = cross_sectional_normalize(long, INTRADAY_FEATURES, norm, winsor)
    panel = panel[["date", "id", "ret", "target", *INTRADAY_FEATURES]].sort_values(["date", "id"])
    panel[["ret", "target"]] = panel[["ret", "target"]].astype(np.float32)

    raw_px = _wide(daily, "ret_raw")
    market = pd.DataFrame({"ew_ret": 100 * raw_px.mean(axis=1), "n_stocks": raw_px.notna().sum(axis=1),
                           "xs_disp": 100 * res.std(axis=1)})
    market["rv_5"] = market["ew_ret"].rolling(5).std()
    market["rv_20"] = market["ew_ret"].rolling(20).std()
    universe = pd.DataFrame({"ticker": keep, "name": None, "sector": None, "sub_industry": None,
                             "date_added": pd.NaT})
    return {
        "features": raw_features.reset_index(drop=True),
        "panel": panel.reset_index(drop=True),
        "market": market.reset_index(),
        "universe_ids": universe,
    }

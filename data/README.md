# Data

| path | committed | content |
|---|---|---|
| `../data_intraday/YYYYMMDD.csv` | no (1 GB vendor extract) | 15-min bars, 2010-2014: `Date, Time, Id, CumReturnResid, CumReturnRaw, CumVolume` |
| `external/ff5_daily.parquet` | yes (60 KB) | Fama-French 5 daily factors 2009-2015 (Ken French data library) |
| `external/finpfn/30features_csi500.parquet` | no (authors') | the authors' CSI 500 dataset: 1.04M stock-days 2016-01 → 2023-04, 30 features (already standardised), label = open(t)→open(t+1) return; from the OneDrive link in their README |
| `external/finpfn_perf_csi500.csv.gz` | no (authors') | the authors' published test predictions (GitHub), downloaded by `metapfn.audit` |
| `external/csi500_true_open_returns.parquet` | yes (3.7 MB, public prices) | true open(t)→open(t+1) returns of the CSI 500 stocks (Yahoo), used for the P&L because the authors' `target` is demeaned and winsorised |
| `sample/us_daily_resid_sample.parquet` | yes | 20 days x 50 stocks of the daily table, to show the format |
| `us_intraday.duckdb` | no | the database built by `make data` (all tables below) |
| `processed/us_daily_resid.parquet` | no | daily residual / raw returns + intraday statistics, one row per (date, id) |
| `processed/panel.parquet` | no | model-ready panel: `date, id, ret, target, <45 features>` |

DuckDB tables: `intraday_bars` (16.4M rows) -> `daily_resid` (629k) -> `features` (raw) / `panel` (normalised) / `market` / `universe` / `ff5_daily` / `build_log` (audit trail).

```python
from metapfn.data import MarketDatabase
db = MarketDatabase("data/us_intraday.duckdb", read_only=True)
db.summary()
db.sql("SELECT date, AVG(ret_res) FROM daily_resid GROUP BY 1 ORDER BY 1 LIMIT 5")
```

Point `data.intraday_dir` in `configs/default.yaml` to wherever the CSV folder lives.
Without the intraday files, `configs/sp500_yahoo.yaml` rebuilds a comparable (free) dataset from Yahoo Finance.

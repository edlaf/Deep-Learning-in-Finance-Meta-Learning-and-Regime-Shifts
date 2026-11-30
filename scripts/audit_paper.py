"""Forensic audit of the authors' published predictions (daily CSI 500).

    python scripts/audit_paper.py      # -> results/paper_audit/*

1. reproduces the paper's headline IRs exactly, then re-scores every model on one target;
2. look-ahead diagnostics (IC vs t-1 / t+1 returns);
3. identifies the label's time window from public Yahoo prices and decomposes the IC
   into gap / intraday / overnight pieces (needs internet).
"""
from pathlib import Path

import metapfn  # noqa: F401  (torch before lightgbm)
from metapfn.audit import (audit, audit_figure, load_official_predictions, lookahead_figure, timing_audit,
                           timing_figure)
from metapfn.plotting import set_style

out = Path("results/paper_audit")
out.mkdir(parents=True, exist_ok=True)
set_style()
d = load_official_predictions()
table = audit(d)
table.round(4).to_csv(out / "audit.csv")
audit_figure(table, out / "audit_ir.png")
lookahead_figure(table, out / "lookahead.png")
print(f"{table.attrs['n_days']} test days, {table.attrs['n_regime_days']} regime days (paper's selection)")
print(table.round(3).to_string())

# provenance check: the notebook samples stocks WITH replacement -> duplicates / missing stocks expected
per_day = d.groupby("date")["id"].agg(["size", "nunique"])
print(f"\nrows per day {per_day['size'].iloc[0]}, unique stocks per day {per_day['nunique'].min()}-{per_day['nunique'].max()}"
      f" (code as published would give ~{int(500 * (1 - (1 - 1/500) ** 500))} unique)")

t = timing_audit(d)
t["label_window"].round(3).to_csv(out / "label_window.csv")
t["ic_by_piece"].round(4).to_csv(out / "ic_by_piece.csv")
timing_figure(t["ic_by_piece"], out / "timing.png")
print(f"\nlabel window (Yahoo prices, {t['n_stocks']} stocks):\n{t['label_window'].round(3).to_string()}")
print(f"\nIC by piece of the price path:\n{t['ic_by_piece'].round(3).to_string()}")

# feature-level timing on the authors' raw data (if downloaded)
from metapfn.audit import feature_timing, feature_timing_figure  # noqa: E402
from metapfn.official import load_authors_dataset  # noqa: E402

if Path("data/external/finpfn/30features_csi500.parquet").exists():
    data = load_authors_dataset()
    ft = feature_timing(data["test"], data["features"])
    ft.round(4).to_csv(out / "feature_timing.csv")
    feature_timing_figure(ft, out / "feature_timing.png")
    print(f"\nfeature timing (max |IC| inside target window: {ft['intraday t (inside target)'].abs().max():.3f})")

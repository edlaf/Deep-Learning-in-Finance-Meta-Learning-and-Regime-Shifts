"""Copy figures and write the numbers used by presentation/slides.tex.

    python scripts/export_slide_numbers.py [--config configs/default.yaml]

Every number on the slides comes from ``results/<name>/`` - nothing is typed by hand.
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from metapfn.config import ExperimentConfig
from metapfn.paper_reference import paper_table
from metapfn.plotting import MODEL_LABELS

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/default.yaml")
args = p.parse_args()
cfg = ExperimentConfig.from_yaml(args.config)
out, pres = cfg.results_path, Path("presentation")
(pres / "figures").mkdir(parents=True, exist_ok=True)
for f in (out / "figures").glob("*.png"):
    shutil.copy(f, pres / "figures" / f.name)

head = json.load(open(out / "headline.json"))
s_all = pd.read_csv(out / "ic_summary_all_days.csv", index_col=0)
s_reg = pd.read_csv(out / "ic_summary_regime_days.csv", index_col=0)
strat = pd.read_csv(out / "strategy_summary.csv")
strat = strat.pivot(index="model", columns="half_spread_bps", values="sharpe_net")
hist = pd.read_csv(out / "training" / "history.csv")
ic = pd.read_csv(out / "daily_ic.csv", index_col=0, parse_dates=True)
n_stocks = int(pd.read_parquet(cfg.data.panel_parquet, columns=["date"]).groupby("date").size().median())


def tex_cmd(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


steps = int((hist.epoch.max()) * cfg.train.steps_per_epoch)
best_epoch = int(hist.loc[hist.valid_nll.idxmin(), "epoch"])
ir = s_all["IR"]
best_other = ir.drop("finpfn").idxmax()
lines = [
    tex_cmd("numStocks", n_stocks),
    tex_cmd("numSteps", f"{best_epoch * cfg.train.steps_per_epoch}"),
    tex_cmd("numNLLzero", f"{hist.valid_nll.iloc[0]:.3f}"),
    tex_cmd("numNLLbest", f"{hist.valid_nll.min():.3f}"),
    tex_cmd("numIRfin", f"{ir['finpfn']:.3f}"),
    tex_cmd("numIRbestOther", f"{ir[best_other]:.3f}"),
    tex_cmd("numBestOther", MODEL_LABELS.get(best_other, best_other)),
    tex_cmd("numRegimeDays", head["n_regime_days"]),
    tex_cmd("numTestDays", head["n_test_days"]),
]
(pres / "numbers_auto.tex").write_text("".join(lines))

# comparison table: ours vs paper
paper = paper_table()
rows = []
for m in ["finpfn", "tabpfn", "ridge_local", "lgbm", "ridge", "mlp", "rf", "prev", "prev_year", "finpfn_authors_us"]:
    if m not in s_all.index or m not in strat.index:
        continue
    pa = paper.loc[m] if m in paper.index else None
    f = lambda v: "--" if v is None or pd.isna(v) else f"{v:.2f}"
    name = MODEL_LABELS.get(m, m).replace("&", "\\&")
    if m == "finpfn":
        name = f"\\hl{{{name}}}"
    rows.append(
        f"{name} & {s_all.loc[m, 'mean_IC']:.4f} & {s_all.loc[m, 'IR']:.3f} & {s_reg.loc[m, 'IR']:.3f} & "
        f"{strat.loc[m, 1.5]:.2f} & {strat.loc[m, 2.0]:.2f} & "
        f"{f(pa['paper_IR_all'] if pa is not None else None)} & {f(pa['paper_IR_regime'] if pa is not None else None)}\\\\"
    )
table = (
    "\\begin{tabular}{@{}lrrrrr|rr@{}}\\toprule\n"
    " & \\multicolumn{5}{c|}{\\textbf{ours} (US residual, 2013--14)} & \\multicolumn{2}{c}{\\textbf{paper} (CSI\\,500)}\\\\\n"
    "model & mean IC & IR & IR regime & strategy SR 1.5bp & SR 2bp & IR & IR regime\\\\\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\\end{tabular}\n"
)
(pres / "comparison_table.tex").write_text(table)
print((pres / "numbers_auto.tex").read_text())
print(table)

"""Generate ``notebooks/finpfn_report.ipynb`` — the narrative of the project.

    python scripts/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/finpfn_report.ipynb

The notebook only *reads* results produced by the scripts; all logic lives in ``src/metapfn``:
    Part 1  python scripts/reproduce_authors.py           (authors' model, authors' data)
    Part 2  python scripts/audit_paper.py                 (forensics of the published results)
    Part 3  python -m metapfn.pipeline --config configs/default.yaml   (our implementation, US)
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
TEXT = {}  # interpretation paragraphs, filled from presentation/notebook_text.py if present
p = Path("scripts/notebook_text.py")
if p.exists():
    exec(p.read_text(), TEXT)
    TEXT = {k: v for k, v in TEXT.items() if not k.startswith("__")}
t = lambda key, default="*(interpretation pending)*": TEXT.get(key, default)

STRATEGY_MD = r"""### The trading strategy used for every model: daily mean-variance with L1 execution costs

$$\max_{w_t}\ \alpha_t^\top w_t-\frac{\gamma}{2}\,w_t^\top\Sigma_t w_t-\kappa\,\lVert w_t-w_{t-1}\rVert_1
\quad\text{s.t.}\quad \mathbf 1^\top w_t=0,\ \lVert w_t\rVert_1\le 2,\ |w_{i,t}|\le 5\%$$

* $\alpha_{i,t}=IC_{ref}\,\sigma_{i,t}\,z_{i,t}$: the model's prediction $z$ (cross-sectional z-score) turned into an expected return (Grinold), with the **same** $IC_{ref}=0.02$ for every model, so only the ranking quality differs.
* $\Sigma_t$: covariance of the **realised returns** over the previous 126 days (only returns known at $t$), Ledoit-Wolf shrinkage.
* $\kappa$ = the half-spread paid on each unit traded (1.5 or 2 bp): the L1 term is the expected execution cost, so the optimiser only trades when the alpha pays for the spread.
* $\gamma=50$ fixed a priori for all models (sensitivity to 20 and 100 shown). Net P&L: $w_t^\top r_{t\to t+1}-\kappa\lVert w_t-w_{t-1}\rVert_1$. Solved daily with CVXPY (Clarabel)."""

cells = [
    md("""# FinPFN — reproduction, audit and re-implementation

**Paper.** Yicheng Wang & Sandro Claudio Lera (2025), *Meta-learning for return prediction in shifting market regimes*, Journal of Financial Markets, 101042. Official code: <https://github.com/wangy8989/FinPFN>.

**The idea in one line.** Instead of learning a fixed map $x_{i,t}\\mapsto r_{i,t+1}$, FinPFN reads the latest cross-section $\\mathcal D_t=\\{(x_{j,t-1}, r_{j,t})\\}$ and outputs $q_\\theta(r_{i,t+1}\\mid x_{i,t},\\mathcal D_t)$ in a single transformer forward pass — "re-estimation" happens inside attention, with no gradient step and no regime label.

| Part | Question | Data | Model |
|---|---|---|---|
| **1** | Do we get **their** numbers from **their** model? | authors' CSI 500 dataset | authors' released weights + authors' protocol |
| **2** | Is there look-ahead or another problem in what they published? | authors' predictions, data, public prices | — |
| **3** | Does the mechanism work in a new market? | US daily residual returns (own data) | FinPFN re-implemented and fine-tuned from scratch |
| **4** | Conclusions | | |

> **Runs without any raw data.** This notebook only reads the committed outputs in `results/` (tables, figures,
> prediction files). The vendor intraday data (~1 GB) and the authors' CSI 500 dataset are *not* in the repository;
> cells that would use them print a message instead of failing. To regenerate the results, see the README."""),
    code("""import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown

import metapfn  # imports torch before lightgbm (OpenMP order on macOS)
from metapfn import metrics, plotting
from metapfn.paper_reference import paper_table

warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
R1, R2, R3 = ROOT / "results/authors_repro", ROOT / "results/paper_audit", ROOT / "results/us_daily_resid"
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
show = lambda p, w=None: display(Image(filename=str(p), width=w))"""),

    # ------------------------------------------------------------------ PART 1
    md("""---
# Part 1 — Their model, their data, their protocol

**Inputs** (all from the authors): the CSI 500 dataset `30features_csi500.parquet` (OneDrive link in their README, password-protected), the fine-tuned weights `finpfn_30feats_csi500.ckpt` (GitHub), and TabPFN v2 base weights.

**Protocol** (re-implemented from their notebook, `src/metapfn/official.py`): train < 2021 ≤ valid < 2022 ≤ test (2022-01 → 2023-04). For each consecutive pair of test dates, stocks present on both days are drawn into groups of 50 *with replacement* (`np.random.seed(42)`). The target is z-scored per date inside each group. `TabPFNRegressor(model_path=ckpt).fit(context).predict(query)` is called with TabPFN's default inference preprocessing, as in their notebook. Benchmark-training code is **not** in their repository, so Ridge, LightGBM, RF and MLP are re-fitted on their training set with our settings."""),
    code("""RAW = ROOT / "data/external/finpfn/30features_csi500.parquet"
if RAW.exists():
    raw = pd.read_parquet(RAW)
    print(f"{len(raw):,} stock-days | {raw.id.nunique()} stocks | {raw.date.nunique()} dates "
          f"({pd.to_datetime(raw.date).min().date()} -> {pd.to_datetime(raw.date).max().date()}) | 30 features, all timestamped 09:30")
    display(raw.head(3))
else:
    print("Authors' CSI 500 dataset not present (download link + password in their README). "
          "Summary: 1,039,372 stock-days, 1,057 stocks, 1,762 dates 2016-01-05 -> 2023-04-03, 30 features, label = open(t)->open(t+1).")"""),
    md("### 1.1 Headline table: as the paper scores it vs. one target for every model"),
    code("""tab = pd.read_csv(R1 / "table_reproduction.csv", index_col=0)
paper = paper_table()
cmp = tab[["mean_IC", "IR_paper_way", "IR_consistent", "IR_regime_paper_way", "IR_regime_consistent"]].join(
    paper[["paper_IR_all", "paper_IR_regime"]], how="left")
display(cmp)"""),
    md(t("p1_table")),
    code("""same = pd.read_csv(R1 / "same_rows_comparison.csv", index_col=0)
display(same)
print("p_rerun_better = one-sided paired-bootstrap p-value of H0: IC(FinPFN re-run) <= IC(model), same stock-days")"""),
    md("### 1.2 Does our re-run match the predictions they published?"),
    code("""stab = json.load(open(R1 / "stability.json")); display(pd.Series(stab).to_frame("value"))"""),
    md(t("p1_stability")),
    md("### 1.3 Trading it: turnover, paying the spread, Sharpe through time"),
    code("""display(tab[["turnover_%_of_book", "breakeven_half_spread_bp", "sharpe@0bp", "sharpe@1.5bp", "sharpe@2bp", "sharpe@5bp"]])
for f in ["turnover.png", "sharpe_vs_cost.png", "rolling_sharpe.png"]:
    show(R1 / "figures" / f, 820)"""),
    md(t("p1_costs")),
    md(STRATEGY_MD),
    code("""s1 = pd.read_csv(R1 / "strategy_summary.csv")
print("Net Sharpe on TRUE open-to-open returns; delay 1 = execution one day later")
display(s1.pivot_table(index="model", columns=["delay", "half_spread_bps"], values="sharpe_net").round(2))
display(s1[s1.delay == 0].pivot(index="model", columns="half_spread_bps", values="turnover_%_of_book").round(1))
for f in ["strategy_sharpe.png", "strategy_sharpe_delay1.png", "strategy_cumulative.png"]:
    show(R1 / "figures" / f, 760)"""),
    md(t("p1_strategy")),
    md("""### 1.4 What did the fine-tuned checkpoint see? (contamination test)

TabPFN v2, the starting point, is pre-trained **only on synthetic data** (Hollmann et al., *Nature* 2025), so it has seen no market data. For the fine-tuned checkpoint we compare, year by year, its NLL against the base model on the same episodes. If the checkpoint had been fine-tuned on the test years, its gain would be as large in 2022–23 as in its training years. Git history: checkpoint and results were committed on 2025-06-16; the commit *"correct sampling error in dataloader"* (2026-07-01) fixed a bug that restricted each epoch to the **first** `max_steps × batch_size` episodes, i.e. the earliest ≈640 training dates."""),
    code("""nll = pd.read_csv(R1 / "nll_by_year.csv", index_col=0); display(nll)
show(R1 / "figures/contamination.png", 640)"""),
    md(t("p1_contamination")),

    # ------------------------------------------------------------------ PART 2
    md("""---
# Part 2 — Audit of what was published

1. **Reproduce the reported IR from their own prediction file** (`results/finpfn_perf_csi500.csv.gz`), then re-score.
2. **Label window**: match their label to public Yahoo prices of the same stocks.
3. **Feature timing**: does any feature dated *t* contain prices from inside the target window?
4. **Look-ahead diagnostics** on the predictions."""),
    code("""audit = pd.read_csv(R2 / "audit.csv", index_col=0); display(audit)
show(R2 / "audit_ir.png", 700)"""),
    md(t("p2_audit")),
    code("""display(pd.read_csv(R2 / "label_window.csv", index_col=0))
show(R2 / "timing.png", 700)
show(R2 / "feature_timing.png", 620)"""),
    md(t("p2_timing")),
    md("""### Repository forensics — summary

| check | evidence | verdict |
|---|---|---|
| scoring target | FinPFN scored vs. returns z-scored inside its random 50-stock groups; benchmarks vs. raw return | inflated |
| mean vs. median | median reported; mean is worse than every benchmark | selective |
| results provenance | code samples with replacement (~65% coverage/day); published file has exactly 500 unique stocks/day — mostly the alphabetically first 500 codes | not reproducible as published |
| benchmarks | training code missing; inference block commented out | unverifiable |
| train / inference preprocessing | fine-tuned without TabPFN preprocessing; the config disabling it at inference is commented out | mismatch |
| regime days | 11 days in 7 hard-coded windows | hand-picked |
| dataloader | bug fixed one year after the results: only the first ~6,400 episodes per epoch | undisclosed |
| features vs. target window | no feature correlates with the intraday return inside the target window | **no leak** |
| label overlap | IC with $r_{t+1\\to t+2}$ ≈ 0 | **no leak** |"""),

    # ------------------------------------------------------------------ PART 3
    md("""---
# Part 3 — Our implementation: US equities, daily, residual returns

* 15-minute bars 2010–2014 → DuckDB → daily **residual** returns; 265 stocks present every day; 45 features (reversal/momentum, risk, intraday statistics, volume, FF5 betas); paper's preprocessing (median imputation → 1/99 winsorisation → z-score).
* FinPFN re-implemented around the `tabpfn` architecture: own episodes, loss, training loop (weights, optimiser state and losses saved every epoch), inference, evaluation.
* Split: train 2010-06 → 2012-06, valid 2012-H2, test 2013–2014. Extra ablation: **local ridge** re-fitted every day on yesterday's cross-section (same information, no meta-learned prior)."""),
    code("""hist = pd.read_csv(R3 / "training/history.csv"); steps = pd.read_csv(R3 / "training/steps.csv")
print(f"{len(steps)} optimiser steps; validation NLL {hist.valid_nll.iloc[0]:.4f} (zero-shot) -> {hist.valid_nll.min():.4f}")
show(R3 / "training/loss_curve.png", 620)"""),
    code("""s_all = pd.read_csv(R3 / "ic_summary_all_days.csv", index_col=0); s_reg = pd.read_csv(R3 / "ic_summary_regime_days.csv", index_col=0)
head = json.load(open(R3 / "headline.json"))
res = pd.DataFrame({"mean IC": s_all.mean_IC, "IR": s_all.IR, "t-stat": s_all.t_stat, "IR regime days": s_reg.IR})
display(res.sort_values("IR", ascending=False))
print(f"{head['n_test_days']} test days, {head['n_regime_days']} regime-shift days")
show(R3 / "figures/ir_bars.png", 900)"""),
    md(t("p3_ic")),
    code("""show(R3 / "figures/market_regimes.png", 820); show(R3 / "figures/ic_by_vol_shift.png", 640)"""),
    md(t("p3_regimes")),
    code("""port = pd.read_csv(R3 / "portfolio_summary.csv", index_col=0); display(port)
for f in ["turnover.png", "sharpe_vs_cost.png", "rolling_sharpe.png", "long_short.png"]:
    show(R3 / "figures" / f, 820)"""),
    md(t("p3_costs")),
    md("### 3.x The same mean-variance strategy on US residual returns"),
    code("""s3 = pd.read_csv(R3 / "strategy_summary.csv")
display(s3.pivot(index="model", columns="half_spread_bps", values=["sharpe_net", "turnover_%_of_book"]).round(2))
sens = pd.read_csv(R3 / "strategy_gamma_sensitivity.csv")
print("Sensitivity to the risk aversion (2 bp):")
display(sens.pivot(index="model", columns="gamma", values="sharpe_net").round(2))
for f in ["strategy_sharpe.png", "strategy_cumulative.png", "strategy_rolling_sharpe.png"]:
    show(R3 / "figures" / f, 820)"""),
    md(t("p3_strategy")),

    # ------------------------------------------------------------------ PART 4
    md("---\n# Part 4 — Conclusions\n\n" + t("p4_conclusions")),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
Path("notebooks").mkdir(exist_ok=True)
nbf.write(nb, "notebooks/finpfn_report.ipynb")
print("wrote notebooks/finpfn_report.ipynb")

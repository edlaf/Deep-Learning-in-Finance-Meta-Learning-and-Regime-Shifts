# FinPFN — reproduction, audit and re-implementation

> Yicheng Wang and Sandro Claudio Lera (2025). **Meta-learning for return prediction in shifting market regimes.**
> *Journal of Financial Markets*, 101042. https://doi.org/10.1016/j.finmar.2025.101042
> Official code (read and cited; **not** reused): https://github.com/wangy8989/FinPFN

**The paper in two sentences.** Instead of learning one fixed mapping from stock characteristics to next-day returns,
FinPFN learns *how to read* the current feature→return relation from yesterday's cross-section (a "context") and
predicts today's returns in one forward pass of a transformer (a Prior-data Fitted Network). The paper reports that
this beats LightGBM, MLP and ridge, especially on days with large volatility shifts.

Repository: <https://github.com/edlaf/Deep-Learning-in-Finance-Meta-Learning-and-Regime-Shifts> · **Start here: [`notebooks/finpfn_report.ipynb`](notebooks/finpfn_report.ipynb)** (executed, all figures visible on GitHub) · slides: [`presentation/slides.pdf`](presentation/slides.pdf)

**What this repo does.**
1. **Re-runs the authors' own model** (their released weights, their CSI 500 data, their protocol) → `scripts/reproduce_authors.py`.
2. **Audits what they published** (prediction file, label timing, feature timing, git history) → `scripts/audit_paper.py`.
3. **Re-implements FinPFN from scratch on new data** — US equities, daily, *residualised* returns, 2010–2014 →
   `python -m metapfn.pipeline --config configs/default.yaml`.

## Headline findings

| | result |
|---|---|
| Paper's IR 0.856 (FinPFN) vs 0.69 (LightGBM) | reproduced **exactly** from their prediction file — but FinPFN is scored against returns z-scored inside its own random 50-stock groups, the benchmarks against the raw return. **Same target for everyone: 0.68, a tie with LightGBM.** The predictive *mean* scores 0.53. |
| Look-ahead bias? | **none found**. Label = open(t)→open(t+1) (matched on public prices); all 30 features are built from data up to close(t−1) (no feature correlates with the intraday return inside the target window). |
| Re-running **their** checkpoint on **their** data | IR **0.69** on a common target (0.75 scored their way), i.e. the corrected level, not 0.86. On the same stock-days it is not significantly above their published LightGBM (0.67 vs 0.60, p = 0.30) and below one-day reversal (0.72). No test contamination (flat NLL gain 2016–2023). |
| Reproducibility | the published predictions cannot come from the published code (sampling with replacement vs. exactly 500 unique stocks/day); benchmark training code missing; a dataloader bug (only the first ~6,400 episodes used) was fixed a year after the results; two runs of the same model correlate at only 0.62 because of the random 50-stock contexts. |
| Trading it (decile long-short) | in both the published file and our re-run, FinPFN has the **highest turnover** (165–179% of the book per day) and the **lowest break-even cost** (4.3–4.8 bp half-spread vs 5.2–7.7 bp for LightGBM). |
| Trading it (mean-variance, L1 costs, all models, **true returns**) | CSI 500: the authors' FinPFN earns a net Sharpe of 3.25 at 2 bp, ahead of ridge (3.01) and LightGBM (2.94) and behind RF (3.88). With execution **delayed one day** it is the **best model** (1.56); the one-day reversal rule collapses from 5.10 to 0.43 (a same-price microstructure effect). US: our FinPFN is 2nd (0.97 at 2 bp), behind RF (1.61). |
| Our re-implementation (US residuals) | fine-tuning clearly works (IR 0.14 vs −0.07 zero-shot, p < 0.001; beats a daily re-fitted ridge, 0.10), but **static models win** (RF 0.34, LightGBM 0.28, ridge 0.23). Regime days: FinPFN 0.41, not significantly above LightGBM (p = 0.54). As a decile long-short it loses money at a 2 bp half-spread (−0.23); in the mean-variance portfolio it earns 0.97. |

## Part 1 — the authors' model, re-run on the authors' data

Their CSI 500 dataset (from their OneDrive) and their released checkpoint `finpfn_30feats_csi500.ckpt`, run with their protocol re-implemented in
`src/metapfn/official.py`: random 50-stock groups drawn with replacement, seed 42, `TabPFNRegressor` defaults. 301 test days, 86 min on an Apple M-series GPU.

| | IR (all days) | IR (regime days) |
|---|---|---|
| FinPFN re-run, scored the paper's way | 0.75 | 0.71 |
| FinPFN re-run, **common target** | **0.69** | 0.69 |
| published, as reported | 0.86 | 0.89 |
| published, common target | 0.68 | — |

Same stock-days (324/day) and same target, against **their published** benchmark predictions:

| model | IR | p (re-run FinPFN better) |
|---|---|---|
| **FinPFN re-run (median)** | **0.67** | — |
| FinPFN re-run (mean) | 0.49 | 0.004 |
| LightGBM (published) | 0.60 | **0.30** |
| MLP / Ridge (published) | 0.53 / 0.52 | 0.03 / 0.04 |
| RF (published) | 0.45 | 0.01 |
| −(yesterday's return) | **0.72** | 1.00 |

* **Stability**: the same model on the same days, with only the random draw of the 50-stock groups changed, gives predictions that correlate at **0.62**. Our re-run correlates with their published file at 0.48.
* **Trading**: FinPFN turns over **179%** of the book per day (benchmarks ≈150%). Its break-even half-spread is **4.3 bp**, against 5.2 for LightGBM, 6.2 for ridge and 6.9 for RF. Gross, FinPFN beats LightGBM (Sharpe 4.56 vs 4.22), but at **1.5 bp** it is already level (2.98 vs 3.00) and at **2 bp** behind (2.45 vs 2.59; ridge 3.33, RF 3.71).
* **Contamination**: the NLL gain over the base model is flat across 2016–2023 (0.106–0.125), so there is no sign that the checkpoint saw the test period. TabPFN v2 itself is pre-trained on synthetic data only.

Outputs: `results/authors_repro/` (`table_reproduction.csv`, `same_rows_comparison.csv`, `stability.json`, `nll_by_year.csv`, `figures/`).

---

## 1. Method (what is learned, what is fixed)

| | conventional model | FinPFN |
|---|---|---|
| learns | $f_\theta: x_{i,t}\mapsto r_{i,t+1}$, frozen after training | $q_\theta(r_{i,t+1}\mid x_{i,t},\ \mathcal D_t)$ |
| adapts to a new regime by | re-estimation | conditioning on $\mathcal D_t=\{(x_{j,t-1}, r_{j,t})\}_{j\in S}$ — one forward pass |

* **Architecture (fixed):** TabPFN v2 per-feature transformer — 12 post-norm layers, d=192, 6 heads, attention across features and across rows (test rows attend to context rows), GELU MLP 192→768→192, **no dropout**, 11.1M parameters (details: `presentation/architecture_notes.md`).
* **Initial weights:** TabPFN v2, pre-trained by Prior Labs on synthetic tasks only (no market data).
* **Learned:** all weights, fine-tuned on financial episodes (50 stocks; context = day t−1 with labels, query = same stocks at t).
* **Loss:** NLL of the z-scored query returns under a 5,000-bin "bar distribution":
  $\mathcal L(\theta) = -\mathbb E_{t,S}\big[\tfrac1k\sum_{i\in S}\log q_\theta(\tilde r_{i,t+1}\mid x_{i,t},\mathcal D_t)\big]$.
* **Optimiser:** AdamW schedule-free, lr 3e-5, **weight decay 0**, gradient clipping 1.0, early stopping on validation NLL.

## 2. What we implemented — and what we left out

| module | what |
|---|---|
| `data/intraday.py` | 16.4M 15-min bars → DuckDB → daily residual returns + 45 features (SQL aggregation, vectorised features) |
| `data/panel.py` | the paper's preprocessing: cross-sectional median imputation → 1%/99% winsorisation → z-score, per date |
| `data/database.py` | one DuckDB file for every stage (`intraday_bars → daily_resid → features → panel`, `market`, `build_log`) |
| `episodes.py` | meta-learning tasks (context/query; look-ahead-safe, unit-tested) |
| `model.py` | FinPFN wrapper: TabPFN transformer + bar-distribution NLL; saves in TabPFN format |
| `train.py` | episodic fine-tuning; **weights (best/last/every 5 epochs), optimiser state, per-step and per-epoch losses saved while training**; resumable |
| `predict.py` | inference: random partition of each day into 50-stock contexts, 3 partitions averaged |
| `baselines.py` | Ridge, LightGBM, RF, MLP (pooled, fixed), prev-day / prev-year signals, **local ridge** ablation |
| `regimes.py` | explicit, reproducible "regime-shift days" (top 5% of the 5-day change in 5-day market volatility) |
| `metrics.py` | rank IC, IR, bootstrap, paired tests, deciles, long-short, **turnover, spread sweep, break-even cost, rolling Sharpe** |
| `portfolio.py` | daily mean-variance optimiser: alpha = predictions, Ledoit-Wolf covariance of realised returns, L1 execution costs (CVXPY) |
| `official.py` | the authors' inference protocol, re-implemented, + year-by-year contamination test |
| `audit.py` | forensic checks on the published predictions (scoring, label window, feature timing) |

The TabPFN architecture and base weights come from `tabpfn==2.0.8` (as in the paper); all the rest is written here.

**Scope decisions**

| paper | here | why / cost |
|---|---|---|
| daily CSI 500 + monthly US | **re-run** of their CSI 500 model + **re-implementation** on daily US | one market for the new implementation, as the course asks |
| raw returns | **residualised** returns (vendor factor model) | isolates the cross-sectional, stock-specific part; the task gets *harder* |
| fundamentals + technicals | 45 technical / intraday / factor-beta features | no point-in-time fundamentals linkable to these identifiers |
| full historical universe | stocks present on **every** day 2010–2014 (265) | dataset choice; mild survivorship bias (affects all models equally) |
| ~10k steps × 64 episodes, GPU | 875 steps × 16 episodes, Apple M-series GPU (MPS), ~50 min | laptop budget; mechanism unchanged |
| hand-picked regime days | rule-based (top 5% volatility shift) | reproducible |

Left out: the monthly US experiment, multi-day contexts as headline (`n_past>1` is implemented and tested), any hyper-parameter search.

## 3. Install and run

> **No data needed to see the results.** The executed notebook, all tables (`results/**/*.csv`), figures and prediction
> files are committed, and our fine-tuned weights are in `models/finpfn_us_resid/best.ckpt`. `make notebook` re-runs the
> notebook from these files alone. The raw inputs (intraday vendor data, ~1 GB; the authors' CSI 500 dataset) are **not**
> distributed. Without them the pipeline stops with a message that explains what to do; `configs/sp500_yahoo.yaml` rebuilds a
> comparable dataset from free Yahoo data.

**Weights.** If `models/finpfn_us_resid/best.ckpt` exists, the `train` stage is skipped and these weights are used
(`--retrain` forces a new fine-tuning, `--resume` continues one). The public TabPFN and authors' checkpoints are downloaded by
`scripts/fetch_checkpoints.py`.


```bash
conda env create -f environment.yml && conda activate finpfn          # python 3.10, pinned deps
python scripts/fetch_checkpoints.py --authors                          # TabPFN base + authors' checkpoints
# set data.intraday_dir in configs/default.yaml to the folder of YYYYMMDD.csv files
python -m metapfn.pipeline --config configs/default.yaml               # Part 3: data -> train* -> predict -> baselines -> evaluate -> strategy
                                                                       # (*skipped: committed weights are loaded; ~25 min without training)
python scripts/audit_paper.py                                          # Part 2 (needs internet for public prices)
python scripts/reproduce_authors.py --device mps                       # Part 1 (needs the authors' CSI 500 parquet, ~2h incl. strategy)
make notebook                                                          # builds + executes notebooks/finpfn_report.ipynb
make test                                                              # 10 unit tests
```

Seeds are fixed (`train.seed: 42`; two independent training runs gave identical losses). LightGBM runs single-threaded and deterministic.
Training can be resumed with `--stages train --resume`. Without the intraday files, `configs/sp500_yahoo.yaml` builds a free daily S&P 500 dataset with the same pipeline.
The authors' CSI 500 data is in their OneDrive folder (link and password in their README) → `data/external/finpfn/`.

## 4. Results — our re-implementation (US residual returns, test 2013–2014, 503 days)

Predictive power and the simple decile long-short (D10 − D1, equal weights, rebalanced daily):

| model | mean IC | IR | IR regime days (26) | Sharpe gross | Sharpe @1.5 bp | Sharpe @2 bp | turnover / day | break-even half-spread |
|---|---|---|---|---|---|---|---|---|
| **FinPFN (ours)** | 0.0103 | **0.144** | **0.406** | 1.74 | 0.26 | −0.23 | 117% | 1.8 bp |
| TabPFN zero-shot | −0.0047 | −0.069 | −0.040 | 0.69 | −1.32 | −1.99 | 166% | 0.5 bp |
| Local ridge (t−1) | 0.0071 | 0.101 | 0.314 | 1.70 | −0.51 | −1.24 | 170% | 1.2 bp |
| LightGBM | 0.0193 | 0.277 | 0.369 | 1.92 | 0.44 | −0.06 | 123% | 1.9 bp |
| Ridge | 0.0165 | 0.232 | 0.143 | 1.87 | 0.26 | −0.28 | 115% | 1.7 bp |
| Random forest | 0.0247 | 0.336 | 0.430 | 3.10 | 1.74 | 1.28 | 120% | 3.4 bp |
| MLP | 0.0101 | 0.146 | −0.054 | 1.24 | −0.37 | −0.90 | 125% | 1.2 bp |
| authors' US checkpoint (zero-shot) | 0.0079 | 0.117 | −0.080 | −0.33 | −2.35 | −3.03 | 155% | <0 |

Figures: `results/us_daily_resid/figures/` (IR bars, bootstrap, IC by volatility-shift quintile, deciles, long-short, Sharpe vs. spread, rolling Sharpe, turnover)
and `results/us_daily_resid/training/loss_curve.png`.

## 4b. The trading strategy: daily mean-variance with L1 execution costs (used for every model)

$$\max_{w_t}\ \alpha_t^\top w_t-\tfrac{\gamma}{2}\,w_t^\top\Sigma_t w_t-\kappa\lVert w_t-w_{t-1}\rVert_1\quad\text{s.t. } \mathbf 1^\top w_t=0,\ \lVert w_t\rVert_1\le 2,\ |w_{i,t}|\le 5\%$$

* **alpha** = the model's prediction (daily z-score) mapped to an expected return, $\alpha_i = IC_{ref}\,\sigma_i\,z_i$, with the same $IC_{ref}=0.02$ for every model;
* **risk (L2)**: $\Sigma_t$ = Ledoit-Wolf covariance of the **realised returns** over the last 126 days;
* **execution (L1)**: $\kappa$ = the half-spread paid (1.5 or 2 bp), so the optimiser only trades when the alpha covers the spread;
* $\gamma = 50$, fixed a priori for all models (sensitivity 20 / 100 in `strategy_gamma_sensitivity.csv`). Code: `src/metapfn/portfolio.py` (CVXPY, Clarabel).

US residual returns, test 2013–2014:

| model | net Sharpe @1.5 bp | net Sharpe @2 bp | turnover / day | net Sharpe @2 bp, γ = 20 / 100 |
|---|---|---|---|---|
| **FinPFN (ours)** | **1.15** | **0.97** | 39% / 30% | 0.82 / 0.81 |
| Random forest | 1.77 | 1.61 | 52% / 41% | 1.79 / 1.74 |
| Ridge | 0.84 | 0.58 | 41% / 31% | 0.01 / 0.86 |
| LightGBM | 0.78 | 0.56 | 56% / 44% | 0.49 / 0.59 |
| Local ridge (t−1) | 0.40 | 0.16 | 99% / 80% | 0.26 / 0.06 |
| MLP | 0.13 | 0.01 | 56% / 44% | — |
| TabPFN zero-shot | −0.40 | −0.51 | 85% / 69% | — |
| authors' US checkpoint | −1.20 | −1.19 | 80% / 62% | — |

With a risk- and cost-aware portfolio, FinPFN is **profitable after costs** (it lost money as a decile long-short at 2 bp). Its turnover drops to ~30% of the book per day, and it ranks second behind the random forest, ahead of LightGBM and ridge.

CSI 500, the authors' re-run model and our re-fitted benchmarks, test 2022-01 → 2023-04, evaluated on **true returns**.
The authors' `target` is **not a tradable return**: it is cross-sectionally demeaned and winsorised to [−4.97%, +6.81%],
while A-shares move up to ±10–20%. P&L and covariance therefore use the true open(t)→open(t+1) returns rebuilt from public
prices (745 stocks, 96% of test rows; |r| > 25% treated as data errors). We also delay execution by one day as a
robustness check.

| model (net Sharpe) | 1.5 bp | 2 bp | 1.5 bp, delayed 1 day | 2 bp, delayed 1 day |
|---|---|---|---|---|
| −(yesterday's return) | **5.31** | **5.10** | 0.59 | 0.43 |
| Random forest | 4.00 | 3.88 | 0.86 | 0.71 |
| **FinPFN (authors' checkpoint)** | 3.47 | 3.25 | **1.81** | **1.56** |
| Ridge | 3.36 | 3.01 | −0.74 | −0.93 |
| LightGBM | 3.23 | 2.94 | 0.29 | 0.08 |
| MLP | 2.51 | 2.29 | −0.07 | −0.40 |
| TabPFN zero-shot | −5.96 | −6.41 | −2.15 | −2.52 |

* The reversal rule only wins because the signal and the trade use the **same opening price**. One day later it
  collapses (a microstructure effect: bid-ask bounce or opening-auction noise).
* **FinPFN's signal is the most persistent**: it is the best model once execution is delayed. This is the result most
  favourable to the paper that we found.
* Caveat: with the authors' sampling, FinPFN covers only ~400 of the ~616 stocks per day.

## 5. What didn't work

* **The headline claim did not replicate on new data.** FinPFN loses to RF, LightGBM and ridge on all days (one-sided paired test of FinPFN > LightGBM: p = 0.99).
* **The regime edge is not significant.** FinPFN's IR rises to 0.41 on the 26 regime-shift days, but tree models rise too (p = 0.54 vs LightGBM), and the IC is not monotone across volatility-shift quintiles.
* **Learning plateaus fast.** Validation NLL 1.406 → 1.271, with 80% of the gain in 3 epochs; early stopping at epoch 35 (best 27). With ~10× less compute than the paper, under-training cannot be ruled out.
* **Transfer fails.** The authors' US checkpoint (monthly horizon, raw returns) applied zero-shot to daily residuals: IR 0.12, negative on regime days.
* **The trading result depends on portfolio construction and on the returns used.** Decile long-shorts lose money at 2 bp for FinPFN. The cost-aware mean-variance optimiser makes it profitable on US data (0.97). On CSI 500, our first evaluation used the authors' `target`, which is demeaned and winsorised, and ranked FinPFN last (2.56). On true returns it ranks 3rd (3.25), and 1st with a one-day execution delay.
* **Costs.** Daily decile rebalancing turns over ~120% of the book per day. At a 1.5 bp half-spread FinPFN's Sharpe falls from 1.74 to 0.26, and at 2 bp to −0.23. Only RF survives 2 bp (1.28).
* **We could not reproduce the authors' published predictions bit-for-bit, nor their 0.86.** Their protocol draws random stock groups (two of our runs correlate at 0.62), and the released file does not match the released code. We reproduce the level obtained after correcting the scoring (0.69).
* **Our re-fitted benchmarks are weaker than the authors'** on their data (LightGBM 0.48 vs 0.60 published, same rows). Their benchmark-training code is not available, so Part 1 compares against their published benchmark predictions.
* **Engineering dead-ends**: LightGBM + torch OpenMP clash on macOS (segfault → LightGBM single-threaded); TabPFN 2.0.8 cannot estimate memory on MPS; `TabPFNRegressor.fit` re-reads the 44 MB checkpoint at every call (memoised in `official.py`).

## 6. Critique of the paper

1. **Inconsistent scoring** → the 0.86 headline is 0.68 on a common target, a tie with LightGBM.
2. **Selective reporting** → the predictive median is reported; the mean (0.53) loses to every benchmark.
3. **Irreproducible evidence** → the published predictions do not come from the published code; benchmark training is missing; an undisclosed dataloader bug.
4. **Regime claim on 11 hand-picked days** (7 windows) → standard error of the IR ≈ 0.3.
5. **Weak-baseline framing** → "Prev" is shown at IR −0.74; sign-flipped (1-day reversal) it is the best model (0.79).
6. **Missing ablation** → nothing re-fitted on the same recent context (our local ridge).
7. **Trading realism** → daily rebalancing, no costs, "long-short Sharpe" computed as SR(D10) − SR(D1), and a `target` that is demeaned and winsorised rather than a tradable return. FinPFN has the highest turnover in decile sorts, but on true returns with a cost-aware portfolio its signal is the most robust to execution delay.
8. **No look-ahead found** in what can be checked: the weakness is evaluation and reproducibility, not a leak.

## AI usage note

This project was built with an AI coding assistant (Claude, Anthropic). It drafted most of the code, the notebook and the
slides under our direction. We chose the data (our intraday residual-return dataset, US daily only, the paper's
preprocessing), the scope, the audit questions (look-ahead bias, costs, turnover, contamination) and the evaluation
design. We read the official repository to understand the method, and we reviewed and ran all the code. Unit tests cover the
parts where errors would be silent: episode timing, preprocessing and metrics. All numbers in this README come from the
scripts in this repository.

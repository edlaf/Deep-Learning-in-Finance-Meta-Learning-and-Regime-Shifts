# Interpretation paragraphs inserted by scripts/build_notebook.py (written after reading the results).

p1_table = """**Reading.** Re-running the authors' checkpoint with their protocol gives an IR of **0.75 when scored their way**
(FinPFN against the group-z-scored target) and **0.69 when every model is scored against the same realised return**.
That is the published level *after* the scoring correction (0.684), not the headline 0.856. Our re-fitted benchmarks
(0.37–0.54) are weaker than the ones in the authors' file (0.45–0.69 on the same rows), and their benchmark-training code
is not available, so the fair comparison is the next table: our re-run against **their own published benchmark
predictions, on the same stock-days**."""

p1_stability = """**Reading.** Two runs of *the same model on the same days*, differing only in which 50 stocks are drawn together,
correlate at **0.62**. Our re-run correlates with the published file at 0.48, which is in the same range: the published
predictions are consistent with this protocol plus its sampling noise. They are not bit-reproducible, and the published
file keeps exactly 500 stocks per day, mostly the alphabetically first codes, which the shown code cannot produce.
The forecast for a stock depends materially on which 49 other stocks share its context, which makes no sense
economically."""



p1_contamination = """**Reading.** The gain over the base model is flat across years (0.106–0.125 nats): no larger in the fine-tuning years
than in 2022–23. There is **no sign that the released checkpoint saw the test period**. The dataloader bug, which only
used the earliest episodes, does not show up as a larger gain in 2016–2018 either: what fine-tuning learns looks
generic ("cross-sections of A-share returns"), not year-specific."""

p2_audit = """**Reading.** From the authors' own file, their numbers are reproduced *exactly* (0.856 / 0.891) only when FinPFN is scored
against returns z-scored inside its random 50-stock groups while the benchmarks are scored against the raw return.
Scored on the same target, FinPFN drops to **0.68**, level with LightGBM (0.69). Its predictive mean (0.53) is below
every benchmark. The naive one-day reversal signal (0.79) beats all models."""

p2_timing = """**Reading.** The authors' label is the **open(t) → open(t+1)** return. Each of the 30 features dated *t* correlates
strongly with the intraday return of *t−1* (e.g. `singleDayVPT` 0.81) and not at all with the intraday return of *t*,
which lies inside the target window (|IC| ≤ 0.05). The features are built from data up to close(t−1), and the
predictions do not "know" any part of the target window better than the benchmarks do. **No look-ahead bias was
found.** The weak points are evaluation and reproducibility, not leakage."""

p3_ic = """**Reading.** Meta-training works: fine-tuned FinPFN (IR 0.144, t = 3.2) beats zero-shot TabPFN (−0.07, p < 0.001), and it
beats the ridge re-fitted daily on the same context (0.10). Being "in context" is therefore not enough; the learned
prior adds something. But on new data (US, daily, residual returns) **every static benchmark does better**: RF 0.34,
LightGBM 0.28, ridge 0.23. The authors' US checkpoint (trained monthly, on raw returns) transfers poorly (0.12)."""

p3_regimes = """**Reading.** On the 26 largest volatility-shift days, FinPFN's IR rises to 0.41, the direction the paper claims. But
RF (0.43) and LightGBM (0.37) rise as well, the difference with LightGBM is not significant (p = 0.54), and the mean IC
is not monotone across volatility-shift quintiles. With 26 days the standard error of an IR is about 0.2."""



p4_conclusions = """1. **The idea is sound and the mechanism works.** Reading the latest cross-section in context beats both a zero-shot
   model and a daily re-fitted ridge, on both markets.
2. **The headline is inflated by scoring, not by leakage.** On a common target, the authors' own predictions give 0.68
   against 0.69 for LightGBM. Our re-run of their checkpoint gives 0.67 against 0.60 for their published LightGBM on
   the same rows (p = 0.30). A one-line reversal rule gives 0.72–0.79.
3. **Look-ahead:** none found. The label window, the timing of all 30 features, the IC with future returns and a
   year-by-year contamination test are all clean.
4. **Reproducibility is weak.** The published predictions cannot come from the published code, the benchmark training
   is missing, there is an undisclosed dataloader bug, and the random 50-stock contexts make two runs of the same model
   only 0.62 correlated.
5. **Economically, FinPFN is the best to trade.** In the mean-variance strategy on true returns (positions held over the
   next period), it is the best model on CSI 500 (1.56 at 2 bp) and the only profitable one on US data (0.38).
6. **On new data (US residual returns), static tree models have the higher IC, but FinPFN's signal is the one that
   can be traded.** The regime-shift edge goes in the claimed direction but is not significant."""

p3_strategy = """**Reading.** In the mean-variance strategy (positions decided at t and held over the next period), **FinPFN is the
only model that is profitable after costs** on US residual returns: net Sharpe 0.44 at 1.5 bp and 0.38 at 2 bp, with
~30% turnover per day. Every benchmark loses money (RF −0.31, ridge −0.45, LightGBM −0.85 at 2 bp) despite higher ICs,
and the ranking holds for γ = 20 and 100 (FinPFN 0.25 / 0.16, all others negative). As on CSI 500, FinPFN's signal is
the one that survives on the next period."""

p1_strategy = """**Reading (true returns).** The authors' `target` is cross-sectionally demeaned and winsorised to [−4.97%, +6.81%],
so it is not a tradable return. P&L and covariance use the true open-to-open returns from public prices instead.
Positions decided with the information available at t are held over the next period. With the same cost-aware
mean-variance construction for every model, **the authors' FinPFN is the best model**: net Sharpe **1.81 at 1.5 bp** and
**1.56 at 2 bp**, against 0.86 / 0.71 for RF, 0.29 / 0.08 for LightGBM and negative values for ridge and MLP. Its signal
is the most persistent. Our own FinPFN, fine-tuned on the same data with our code, has a positive next-period IC (0.013)
but loses money in the strategy (−1.39 at 2 bp, gross −0.20). Caveat: the authors' sampling covers only ~400 of the
~616 stocks per day."""

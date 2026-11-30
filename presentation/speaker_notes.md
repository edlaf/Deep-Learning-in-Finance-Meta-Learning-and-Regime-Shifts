# Speaker notes (target: 12 min + questions)

| slides | section | time |
|---|---|---|
| 1–2 | Problem | 1 min |
| 3–10 | Method: idea, objective, model layer by layer, axial attention, timing | 3.5 min (5–9 fast, details on request) |
| 11–12 | What the paper reports; the single strategy (mean-variance, L1 costs, next-period holding) | 1 min |
| 13–15 | **Part 1**: their model re-run on their data, contamination, strategy on true returns | 2 min |
| 16–18 | **Part 2**: audit of the published predictions, look-ahead, forensics | 1.5 min |
| 19–25 | **Part 3**: our implementation on US residual returns, results, strategy, what didn't work | 2.5 min |
| 26–27 | Critique, takeaways | 1 min |
| 28 | Appendix: top / bottom deciles | on request |

**1. Title.** One sentence: "The paper proposes a model that re-learns the cross-section of returns every day from yesterday's data, without being retrained."

**2. Problem.** Speak finance, not ML. The premium on a characteristic (reversal, volatility) is not constant; it changes with the market state. A model fitted on ten years of data averages over regimes. Re-fitting on a short window is too noisy. Regime-switching models force you to decide the regimes in advance. The paper asks: can we *learn the re-estimation procedure itself*?

**3. The idea.** Spend time here. The input is not one stock: it is a *small dataset*. Yesterday's 50 stocks with their realised returns (the context) plus today's features for the same stocks (the query). The transformer reads the context and outputs a predictive distribution for each query stock. Key sentence: "fitting the model" happens inside attention, in one forward pass.

**4. Objective.** Write the loss. It is the negative log-likelihood of the realised returns under the predicted density. Trained across many tasks, this objective makes the network approximate a Bayesian posterior predictive. What is learned: everything, starting from TabPFN's weights. What is fixed: the architecture and the output bins. The modification versus TabPFN is the *prior*: from synthetic tabular tasks to real consecutive-day cross-sections.

**Model, layer by layer (4 slides, keep to about 2 minutes, go deeper only if asked).**
* *Tokens*: the input is not one stock. It is a table of 100 rows (50 stocks yesterday with labels, the same 50 today without) by 24 columns (23 feature pairs plus the target). Every cell becomes a 192-d token. There is no positional encoding over rows, so the model is invariant to how stocks are ordered.
* *One layer*: two attentions. Across columns, each stock's features talk to its own target token. Across rows is the "learning" step: query stocks read the context stocks, but never each other. Post-norm, no biases, no LayerNorm parameters.
* *Head*: the target-column token of each query row goes through a 2-layer MLP to 5,000 logits, which define a piecewise-constant density. The loss is its NLL. A third of the parameters are in this head.
* *Regularisation*: there is none. Dropout is 0, weight decay is 0, there is no layer dropout. AdamW with λ = 0 is plain Adam. Schedule-free means no learning-rate schedule, and the evaluated weights are an average of the iterates. The only regularisers are early stopping, gradient clipping and the pre-trained prior. With 11M parameters and noisy daily returns, that is a soft spot worth raising.

**5. Timing.** Show where the forecast is made. The context labels are returns from t-1 to t, which are known at the close of t. This is the place where look-ahead bias would hide, so in my code it is a unit test.

**6. Paper's claim.** Read the table: 0.86 against 0.69. Then point at the mean IC: it is the *same* as LightGBM. The whole claim is lower IC volatility.

**7. Audit (the strongest slide).** The authors published every prediction, so I recomputed their numbers and got 0.856 exactly. Then I scored every model against the same realised return. FinPFN falls to 0.68, a tie with LightGBM. The reason: FinPFN was scored against returns standardised inside its own random 50-stock groups. Also, the predictive mean scores 0.53; they reported the median. And simply flipping the sign of yesterday's return gives 0.79, better than every model.

**8. Look-ahead.** The class will suspect a leak, so answer it directly. Predictions do not correlate with the future return t+1 to t+2, and their IC is no higher than the benchmarks'. What all predictions load on is yesterday's return: one-day reversal. No leak that I can detect. The inflation comes from how the result is scored.

**9–10. My implementation.** Data: my 15-minute bars from 2010 to 2014, residualised returns, 265 stocks, 45 features including intraday ones. Preprocessing is exactly the paper's. Mention the scope cuts and the local-ridge ablation. Training: the loss curve, the drop from zero-shot to fine-tuned NLL, about 1k steps on a laptop GPU.

**11–14. Results.** *(Fill in after the run.)* Order of the story: (1) does fine-tuning help, FinPFN versus zero-shot TabPFN; (2) does it beat the static models; (3) does it beat local ridge, i.e. is it really meta-learning; (4) on volatility-shift days; (5) after costs.

**15. What didn't work.** Be candid. This section is graded.

**16. Critique.** Six points: inconsistent scoring, selective reporting (median versus mean), 11 regime days, a sign-flipped benchmark, the missing re-fit ablation, and no transaction costs.

**17. Takeaway.** "Always score every model against the same target."

## Likely questions
* *Why residual returns?* They isolate the stock-specific part that a cross-sectional ranking model is supposed to predict. Market and sector moves cannot be ranked away anyway.
* *Is the always-present universe biased?* Yes, mildly: it is survivorship. It affects all models equally, so the comparison stays fair even though the levels are optimistic.
* *Why not more training?* Laptop budget. The validation NLL had (or had not) plateaued; show the curve.
* *Is 0.04 IC plausible for daily A-shares?* Yes. One-day reversal in A-shares is strong and well documented. Sign-flipped yesterday's return alone gives 0.069.


## Part 1 (slides 12–14), what to say
* "We downloaded their data and their weights and re-ran their exact protocol." On a common target, their model gives 0.69, not 0.86. Against their own LightGBM, on the same stock-days, 0.67 vs 0.60, p = 0.30. Yesterday's return with its sign flipped gives 0.72.
* The same model, run twice with a different random draw of the 50-stock groups, gives predictions correlated at only 0.62. The forecast for a stock depends on which other stocks were drawn with it.
* In the strategy (true returns, positions held over the next period), their FinPFN is the best model: 1.56 at 2 bp, against 0.71 for RF. Our own FinPFN, fine-tuned on the same data, loses money.
* Contamination test: the gain is flat across years, so the checkpoint did not see the test period. TabPFN is pre-trained on synthetic data only.


## Strategy (slides 12, 16, 26), what to say
* Same portfolio for every model: maximise alpha·w − γ/2 · wᵀΣw − κ·|Δw|₁. Alpha is the model's z-score times a common IC times the stock's volatility. Σ is the shrunk covariance of realised returns. κ is the spread we actually pay, so the optimiser only trades when the alpha pays for it.
* US: FinPFN is the only model that is profitable after costs (0.38 at 2 bp); every benchmark is negative, for every γ tested.
* CSI, on **true** returns (their `target` is demeaned and winsorised, so it cannot be traded): with positions held over the next period, the authors' FinPFN is the best model (1.56 at 2 bp, against 0.71 for RF).

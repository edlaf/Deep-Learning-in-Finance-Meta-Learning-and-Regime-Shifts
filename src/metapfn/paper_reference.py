"""Reference numbers reported by the authors, for side-by-side comparison.

Source: the cell outputs of ``finpfn.ipynb`` in the official repository
(https://github.com/wangy8989/FinPFN, commit on branch ``master``), which
evaluates the *daily CSI 500* experiment of the paper (test period
2022-01-05 -> 2023-04-03, 301 days, 30 technical features).  We could not
access the journal PDF itself, so these are the closest published numbers to
our daily-horizon experiment.  IR = mean(daily rank IC) / std(daily rank IC).
"""
import pandas as pd

# all test days: mean and std of daily Spearman IC (notebook cell 21, `result_corr.describe()`)
_ALL = {
    "finpfn": (0.042006, 0.049099),
    "tabpfn": (-0.028794, 0.065050),
    "ridge": (0.040702, 0.068034),
    "lgbm": (0.044120, 0.063827),
    "rf": (0.036649, 0.070666),
    "mlp": (0.038402, 0.062979),
}
# regime-shift days (7 dates in 2022), IR (notebook cell 28)
_REGIME_IR = {
    "finpfn": 0.891101, "tabpfn": -0.330891, "ridge": 0.511029, "lgbm": 0.575534,
    "rf": 0.392710, "mlp": 0.530740, "prev": -0.736411, "prev_year": -0.252493,
}
# decile long-short, cumulative D10 - D1 excess return over the test period (%), cells 38 / 44
LONG_SHORT_CUM_PCT = {"finpfn": 70.03, "lgbm": 60.36}


def paper_table() -> pd.DataFrame:
    rows = []
    for m in _REGIME_IR:
        mean, std = _ALL.get(m, (float("nan"), float("nan")))
        rows.append({"model": m, "paper_mean_IC": mean, "paper_IR_all": mean / std if std == std else float("nan"),
                     "paper_IR_regime": _REGIME_IR[m]})
    return pd.DataFrame(rows).set_index("model")

import numpy as np
import pandas as pd

from metapfn import metrics
from metapfn.data.panel import cross_sectional_normalize


def test_perfect_signal_has_ic_one(toy_panel):
    df = toy_panel.assign(perfect=toy_panel["target"], noise=np.random.default_rng(0).standard_normal(len(toy_panel)))
    ic = metrics.daily_ic(df, ["perfect", "noise"])
    assert np.allclose(ic["perfect"], 1.0)
    assert abs(ic["noise"].mean()) < 0.1


def test_long_short_of_perfect_signal_is_positive(toy_panel):
    df = toy_panel.assign(perfect=toy_panel["target"])
    bt = metrics.long_short_backtest(df, "perfect", cost_bps=0)
    assert (bt.gross > 0).all()
    assert bt.turnover.max() <= 4 + 1e-9


def test_bootstrap_ir_shape(toy_panel):
    df = toy_panel.assign(sig=toy_panel["f0"])
    ic = metrics.daily_ic(df, ["sig"])
    boot = metrics.bootstrap_ir(ic, n_boot=50, size=20)
    assert boot.shape == (50, 1) and boot["sig"].mean() > 0


def test_paper_normalisation():
    df = pd.DataFrame({"date": ["d1"] * 200 + ["d2"] * 200, "x": np.r_[np.arange(200.0), np.arange(200.0) * 3]})
    df.loc[[5, 250], "x"] = np.nan
    df.loc[0, "x"] = 1e9  # outlier -> winsorised
    out = cross_sectional_normalize(df, ["x"], "paper", 0.01)
    for _, g in out.groupby("date"):
        assert abs(g.x.mean()) < 1e-6 and abs(g.x.std() - 1) < 1e-6
    assert out.x.abs().max() < 4  # outlier tamed
    assert out.x.notna().all()


def test_breakeven_cost_zeroes_net_return(toy_panel):
    df = toy_panel.assign(sig=toy_panel["f0"])
    bt = metrics.long_short_backtest(df, "sig", cost_bps=0)
    be = metrics.breakeven_cost_bps(bt)
    net = bt["gross"] - bt["turnover"] * be / 100
    assert be > 0 and abs(net.mean()) < 1e-9


def test_sharpe_decreases_with_spread(toy_panel):
    df = toy_panel.assign(sig=toy_panel["f0"])
    sw = metrics.cost_sweep(metrics.long_short_backtest(df, "sig", cost_bps=0), [0, 5, 10])
    assert sw["sharpe"].is_monotonic_decreasing

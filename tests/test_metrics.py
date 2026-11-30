import numpy as np
import pandas as pd

from metapfn import metrics
from metapfn.data.panel import cross_sectional_normalize


def test_perfect_signal_has_ic_one(toy_panel):
    df = toy_panel.assign(perfect=toy_panel["target"], noise=np.random.default_rng(0).standard_normal(len(toy_panel)))
    ic = metrics.daily_ic(df, ["perfect", "noise"])
    assert np.allclose(ic["perfect"], 1.0)
    assert abs(ic["noise"].mean()) < 0.1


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


def _strategy_panel():
    """60 dates x 40 stocks; the signal at t predicts the return of the NEXT period (the strategy's timing)."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=60)
    ids = [f"S{i:02d}" for i in range(40)]
    sig = rng.standard_normal((len(dates), len(ids)))
    ret = 0.5 * rng.standard_normal((len(dates), len(ids)))
    ret[1:] += 0.6 * sig[:-1]  # return earned over t+1 -> t+2 is driven by the signal known at t
    rows = [(d, i, ret[a, b], sig[a, b]) for a, d in enumerate(dates) for b, i in enumerate(ids)]
    return pd.DataFrame(rows, columns=["date", "id", "target", "sig"])


def test_strategy_earns_on_next_period_signal():
    from metapfn.portfolio import MVOConfig, mvo_backtest, mvo_summary

    bt = mvo_backtest(_strategy_panel(), "sig", MVOConfig(window=20, min_obs=15, half_spread_bps=0.0))
    s = mvo_summary(bt)
    assert s["sharpe_net"] > 2 and bt["leverage"].max() <= 2 + 1e-4  # gross leverage constraint holds


def test_strategy_trades_less_when_spread_is_higher():
    from metapfn.portfolio import MVOConfig, mvo_backtest

    df = _strategy_panel()
    cheap = mvo_backtest(df, "sig", MVOConfig(window=20, min_obs=15, half_spread_bps=0.0))
    dear = mvo_backtest(df, "sig", MVOConfig(window=20, min_obs=15, half_spread_bps=20.0))
    assert dear["turnover"].mean() < cheap["turnover"].mean()
    assert (dear["gross"] - dear["net"]).mean() > 0  # costs are charged

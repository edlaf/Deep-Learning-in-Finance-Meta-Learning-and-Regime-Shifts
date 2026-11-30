"""Figures for the notebook and the slides (matplotlib, one consistent style).

Colour follows the *model*, never its rank: every figure uses MODEL_COLORS.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_COLORS = {
    "finpfn": "#257de0",
    "tabpfn": "#6a4ce2",
    "ridge_local": "#f47230",
    "lgbm": "#00b894",
    "ridge": "#f2a600",
    "mlp": "#ee7fac",
    "rf": "#008a17",
    "finpfn_authors_us": "#ec4647",
    "finpfn_authors": "#257de0",
    "finpfn_ours_csi": "#6a4ce2",
    "prev": "#8c8c8c",
    "neg_prev": "#8c8c8c",
    "prev_year": "#b8b8b8",
}
MODEL_LABELS = {
    "finpfn": "FinPFN (ours)",
    "tabpfn": "TabPFN (zero-shot)",
    "ridge_local": "Local ridge (t-1)",
    "lgbm": "LightGBM",
    "ridge": "Ridge",
    "mlp": "MLP",
    "rf": "Random forest",
    "finpfn_authors_us": "FinPFN (authors' US ckpt)",
    "finpfn_authors": "FinPFN (authors' ckpt)",
    "finpfn_ours_csi": "FinPFN (ours, fine-tuned on CSI)",
    "prev": "Prev. day",
    "neg_prev": "−(yesterday's return)",
    "prev_year": "Prev. year",
}
TEXT, GRID = "#191919", "#e6e6e6"


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TEXT, "axes.titleweight": "bold",
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 10,
            "legend.frameon": False, "lines.linewidth": 2,
        }
    )


def _c(m):
    return MODEL_COLORS.get(m, "#666666")


def _l(m):
    return MODEL_LABELS.get(m, m)


def _save(fig, path):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def training_curve(history: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    h = history[history.epoch > 0]
    ax.plot(h.epoch, h.train_nll, color="#9c9c9c", label="train NLL (batch avg)")
    ax.plot(history.epoch, history.valid_nll, color=_c("finpfn"), marker="o", ms=4, label="validation NLL")
    best = history.loc[history.valid_nll.idxmin()]
    ax.axvline(best.epoch, color=TEXT, ls="--", lw=1)
    ax.annotate(f"best epoch {int(best.epoch)}", (best.epoch, best.valid_nll), xytext=(6, 10),
                textcoords="offset points", fontsize=9)
    ax.set(xlabel="epoch", ylabel="negative log-likelihood", title="Episodic fine-tuning of TabPFN -> FinPFN")
    ax.legend()
    return _save(fig, path)


def ir_bars(summaries: dict[str, pd.DataFrame], order: list[str], path=None):
    """Side-by-side IR bars: one panel per evaluation subset (e.g. all days / regime days)."""
    fig, axes = plt.subplots(1, len(summaries), figsize=(5.2 * len(summaries), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, s) in zip(axes, summaries.items()):
        vals = s.loc[order, "IR"]
        bars = ax.barh([_l(m) for m in order], vals, color=[_c(m) for m in order], height=0.65)
        for b, v in zip(bars, vals):
            ax.text(v + (0.004 if v >= 0 else -0.004), b.get_y() + b.get_height() / 2, f"{v:.3f}",
                    va="center", ha="left" if v >= 0 else "right", fontsize=8, color=TEXT)
        ax.axvline(0, color="#9c9c9c", lw=1)
        span = max(vals.max(), 0) - min(vals.min(), 0)
        ax.set_xlim(min(vals.min(), 0) - 0.18 * span, max(vals.max(), 0) + 0.15 * span)
        ax.set_title(title)
        ax.set_xlabel("IR = mean(IC) / std(IC)")
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return _save(fig, path)


def bootstrap_box(boot: pd.DataFrame, order: list[str], title: str, path=None):
    fig, ax = plt.subplots(figsize=(1.0 * len(order) + 2, 3.8))
    data = [boot[m].values for m in order]
    bp = ax.boxplot(data, whis=(10, 90), showfliers=False, patch_artist=True, widths=0.6,
                    medianprops=dict(color=TEXT, lw=1.5))
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(_c(m))
        patch.set_alpha(0.75)
        patch.set_edgecolor("white")
    for i, m in enumerate(order, start=1):
        ax.text(i, np.percentile(boot[m], 90), f"{boot[m].mean():.2f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=TEXT)
    ax.set_xticks(range(1, len(order) + 1), [_l(m) for m in order], rotation=30, ha="right")
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set(ylabel="bootstrapped IR", title=title)
    return _save(fig, path)


def ic_by_bucket(ic: pd.DataFrame, buckets: pd.Series, models: list[str], path=None):
    """Mean IC by volatility-shift quintile (1 = calm, 5 = largest shift)."""
    g = ic.join(buckets.rename("bucket"), how="inner").groupby("bucket")
    mean, se = g[models].mean(), g[models].std() / np.sqrt(g.size().values[:, None])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    width = 0.8 / len(models)
    x = np.arange(len(mean))
    for i, m in enumerate(models):
        ax.bar(x + (i - (len(models) - 1) / 2) * width, mean[m], width * 0.92, yerr=1.96 * se[m],
               color=_c(m), label=_l(m), error_kw=dict(lw=1, ecolor="#666666"))
    ax.set_xticks(x, [f"Q{int(b)}" + (" calm" if b == 1 else " shift" if b == len(mean) else "") for b in mean.index])
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set(ylabel="mean daily rank IC (95% CI)", xlabel="volatility-shift quintile of the day",
           title="Predictive power vs. size of the volatility shift")
    ax.legend(ncol=2, fontsize=8)
    return _save(fig, path)


def decile_cumulative(deciles: dict[str, pd.DataFrame], path=None):
    """Cumulative excess return of each prediction decile (paper's portfolio figure)."""
    cmap = plt.get_cmap("RdBu")
    fig, axes = plt.subplots(1, len(deciles), figsize=(5.6 * len(deciles), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, dec) in zip(axes, deciles.items()):
        cum = dec.fillna(0).cumsum()
        n = dec.shape[1]
        for j, col in enumerate(cum.columns):
            ax.plot(cum.index, cum[col], color=cmap(0.08 + 0.84 * j / (n - 1)), lw=1.6, label=f"D{int(col)}")
        ax.set_title(_l(name))
        ax.set_ylabel("cumulative excess return (%)")
    axes[-1].legend(ncol=2, fontsize=8, title="decile", loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    return _save(fig, path)


def cumulative_long_short(bts: dict[str, pd.DataFrame], regime_dates=None, path=None, cost_bps: float | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    net_title = f"Long-short D10-D1, net of a {cost_bps:g} bp half-spread" if cost_bps is not None else "Long-short D10-D1, net of costs"
    for ax, col, title in zip(axes, ["gross", "net"], ["Long-short D10-D1, gross", net_title]):
        for m, bt in bts.items():
            ax.plot(bt.index, bt[col].cumsum(), color=_c(m), label=_l(m), lw=1.6)
        if regime_dates is not None:
            for d in regime_dates:
                ax.axvline(d, color="#ec4647", alpha=0.12, lw=2)
        ax.axhline(0, color="#9c9c9c", lw=1)
        ax.set(title=title, ylabel="cumulative return (%, simple sum)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def market_regimes(market: pd.DataFrame, shift: pd.Series, regime_dates, start, path=None):
    m = market.set_index("date").loc[start:]
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    axes[0].plot(m.index, m["ew_ret"].cumsum(), color=TEXT, lw=1.4)
    axes[0].set(ylabel="EW market, cum. %", title="Test period: market and volatility-shift days")
    s = shift.loc[start:]
    axes[1].plot(s.index, s, color="#9c9c9c", lw=1)
    axes[1].scatter(regime_dates, s.reindex(regime_dates), color="#ec4647", s=12, zorder=3, label="regime-shift day")
    axes[1].set(ylabel="|Δ log σ|")
    axes[1].legend(loc="upper right")
    for d in regime_dates:
        axes[0].axvline(d, color="#ec4647", alpha=0.15, lw=1.5)
    fig.tight_layout()
    return _save(fig, path)


def sharpe_vs_cost(sweeps: dict[str, pd.DataFrame], title: str, breakeven: dict | None = None, path=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m, sw in sweeps.items():
        lab = _l(m) + (f"  (break-even {breakeven[m]:.1f} bp)" if breakeven else "")
        ax.plot(sw.index, sw["sharpe"], color=_c(m), marker="o", ms=4, label=lab)
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set(xlabel="half-spread paid on every trade (bp per unit traded)", ylabel="annualised Sharpe (long-short)",
           title=title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def rolling_sharpe_plot(series: dict[str, pd.Series], title: str, path=None):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for m, s in series.items():
        ax.plot(s.index, s, color=_c(m), lw=1.6, label=_l(m))
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set(ylabel="rolling 3-month Sharpe", title=title)
    ax.legend(fontsize=8, ncol=3)
    return _save(fig, path)


def turnover_plot(turnovers: dict[str, pd.Series], title: str, path=None):
    fig, ax = plt.subplots(figsize=(9, 3.0))
    for m, s in turnovers.items():
        ax.plot(s.index, s.rolling(21, min_periods=1).mean(), color=_c(m), lw=1.6,
                label=f"{_l(m)}  (avg {s.mean():.0f}%)")
    ax.set(ylabel="daily turnover, % of gross book\n(21-day avg)", title=title, ylim=(0, None))
    ax.legend(fontsize=8, ncol=3)
    return _save(fig, path)


def strategy_cumulative(bts: dict[str, pd.DataFrame], title: str, path=None):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for m, bt in bts.items():
        ax.plot(bt.index, (bt["net"] / 100).cumsum() * 100, color=_c(m), lw=1.6, label=_l(m))
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set(ylabel="cumulative net return (%)", title=title)
    ax.legend(fontsize=8, ncol=3)
    return _save(fig, path)


def strategy_sharpe_bars(summary: pd.DataFrame, order: list[str], title: str, path=None):
    costs = sorted(summary["half_spread_bps"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(order))
    h = 0.8 / len(costs)
    for k, c in enumerate(costs):
        s = summary[summary.half_spread_bps == c].set_index("model").reindex(order)["sharpe_net"]
        bars = ax.barh(y + (k - (len(costs) - 1) / 2) * h, s, h * 0.9, color=[_c(m) for m in order],
                       alpha=1.0 if k == len(costs) - 1 else 0.55, label=f"{c:g} bp half-spread")
        for b, v in zip(bars, s):
            ax.text(v + (0.05 if v >= 0 else -0.05), b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=7, color=TEXT)
    ax.set_yticks(y, [_l(m) for m in order])
    ax.invert_yaxis()
    ax.axvline(0, color="#9c9c9c", lw=1)
    lo, hi = summary["sharpe_net"].min(), summary["sharpe_net"].max()
    span = max(hi, 0) - min(lo, 0)
    ax.set_xlim(min(lo, 0) - 0.2 * span, max(hi, 0) + 0.2 * span)
    ax.set(xlabel="annualised net Sharpe (mean-variance, L1 costs)", title=title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)

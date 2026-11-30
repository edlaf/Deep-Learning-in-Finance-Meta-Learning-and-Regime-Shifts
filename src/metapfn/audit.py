"""Audit of the authors' own published predictions (daily CSI 500, test 2022-01 -> 2023-04).

The official repository ships ``results/finpfn_perf_csi500.csv.gz`` with, per
(date, stock): FinPFN / TabPFN / LightGBM / RF / MLP / Ridge predictions, the
realised return (``return``) and the ``target`` used to score FinPFN, which is
the return z-scored *inside the random 50-stock group* the stock was predicted in.

This module (i) reproduces the paper's headline IR exactly, (ii) re-scores every
model against the *same* realised return, and (iii) runs simple look-ahead
diagnostics (IC against t-1 and t+1 returns).
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics
from .plotting import TEXT

URL = "https://github.com/wangy8989/FinPFN/raw/master/results/finpfn_perf_csi500.csv.gz"
# regime-shift windows hard-coded in the official notebook (cell 25)
PAPER_REGIME_WINDOWS = [
    ("2022-03-11", "2022-03-14"), ("2022-03-14", "2022-03-17"), ("2022-04-08", "2022-04-11"),
    ("2022-04-22", "2022-04-25"), ("2022-08-01", "2022-08-04"), ("2022-10-21", "2022-10-24"),
    ("2022-10-28", "2022-10-31"),
]
MODELS = {
    "finpfn_median_pred": "FinPFN (median)",
    "finpfn_mean_pred": "FinPFN (mean)",
    "lgbm_pred": "LightGBM",
    "mlp_pred": "MLP",
    "ridge_pred": "Ridge",
    "rf_pred": "Random forest",
    "tabpfn_median_pred": "TabPFN zero-shot",
    "neg_prev": "−(yesterday's return)",
}


def load_official_predictions(path: str | Path = "data/external/finpfn_perf_csi500.csv.gz") -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    d = pd.read_csv(path, compression="gzip", index_col=0, parse_dates=["date"])
    d["neg_prev"] = -d["prev_target"]  # naive reversal signal (the paper's "Prev" with its sign flipped)
    d = d.sort_values(["id", "date"])
    d["ret_next"] = d.groupby("id")["return"].shift(-1)
    d["ret_prev"] = d.groupby("id")["return"].shift(1)
    return d.sort_values(["date", "id"]).reset_index(drop=True)


def regime_mask(index: pd.DatetimeIndex) -> pd.Series:
    """Exactly the notebook's selection: `between(start, end)` on 09:30 timestamps."""
    s = index.to_series()
    mask = pd.Series(False, index=index)
    for a, b in PAPER_REGIME_WINDOWS:
        mask |= s.between(a, b)
    return mask


def audit(d: pd.DataFrame) -> pd.DataFrame:
    models = list(MODELS)
    ic_paper = metrics.daily_ic(d, models, target="target")  # how the paper scores FinPFN
    ic_fair = metrics.daily_ic(d, models, target="return")  # one target for everybody
    ic_next = metrics.daily_ic(d, models, target="ret_next")  # look-ahead diagnostic
    ic_prev = metrics.daily_ic(d, models, target="ret_prev")
    # what the paper reports: FinPFN/TabPFN vs group-z target, the others vs raw return
    paper_way = ic_fair.copy()
    for m in ("finpfn_median_pred", "finpfn_mean_pred", "tabpfn_median_pred"):
        paper_way[m] = ic_paper[m]
    reg = regime_mask(ic_fair.index)
    ir = lambda x: x.mean() / x.std()
    out = pd.DataFrame(
        {
            "mean_IC": ic_fair.mean(),
            "IR_as_reported": ir(paper_way),
            "IR_consistent": ir(ic_fair),
            "IR_regime_as_reported": ir(paper_way[reg]),
            "IR_regime_consistent": ir(ic_fair[reg]),
            "IC_vs_next_day": ic_next.mean(),
            "IC_vs_prev_day": ic_prev.mean(),
        }
    )
    out.attrs["n_days"], out.attrs["n_regime_days"] = len(ic_fair), int(reg.sum())
    out.attrs["ic_fair"] = ic_fair
    return out.rename(index=MODELS)


def audit_figure(table: pd.DataFrame, path=None):
    order = ["FinPFN (median)", "LightGBM", "MLP", "Ridge", "Random forest", "FinPFN (mean)", "−(yesterday's return)"]
    t = table.loc[order]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(t))
    ax.barh(y - 0.19, t["IR_as_reported"], 0.36, color="#b8b8b8", label="as reported (FinPFN vs group-z target)")
    ax.barh(y + 0.19, t["IR_consistent"], 0.36, color="#257de0", label="consistent (all vs realised return)")
    for yi, (a, b) in enumerate(zip(t["IR_as_reported"], t["IR_consistent"])):
        ax.text(a + 0.01, yi - 0.19, f"{a:.2f}", va="center", fontsize=8, color=TEXT)
        ax.text(b + 0.01, yi + 0.19, f"{b:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, t.index)
    ax.invert_yaxis()
    ax.set_xlabel("IR = mean / std of daily rank IC")
    ax.set_title("Authors' own predictions, daily CSI 500, 2022-01 → 2023-04")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=8)
    ax.set_xlim(0, t[["IR_as_reported", "IR_consistent"]].max().max() * 1.12)
    ax.grid(axis="y", visible=False)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def lookahead_figure(table: pd.DataFrame, path=None):
    """Mean IC of predictions made at t against returns of t-1, t (target) and t+1."""
    order = ["FinPFN (median)", "LightGBM", "Ridge", "MLP", "Random forest"]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    x = np.arange(len(order))
    bars = [("IC_vs_prev_day", "r(t-1 → t): already known", "#b8b8b8"),
            ("mean_IC", "r(t → t+1): the target", "#257de0"),
            ("IC_vs_next_day", "r(t+1 → t+2): future", "#ec4647")]
    for k, (col, lab, c) in enumerate(bars):
        ax.bar(x + (k - 1) * 0.27, table.loc[order, col], 0.25, color=c, label=lab)
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set_xticks(x, order, rotation=12)
    ax.set_ylim(-0.45, 0.2)
    ax.set_ylabel("mean daily rank IC")
    ax.set_title("Look-ahead diagnostic on the authors' predictions")
    ax.legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    if path is not None:
        fig.savefig(path)
    return fig


# --------------------------------------------------------------------------- execution timing
def _yahoo_symbol(jq_id: str) -> str:
    return jq_id.replace(".XSHE", ".SZ").replace(".XSHG", ".SS")


def timing_audit(d: pd.DataFrame, n_stocks: int = 300, seed: int = 1) -> dict[str, pd.DataFrame]:
    """Pin down the label's time window and test for look-ahead *inside* it.

    1. Correlate the authors' ``return`` with candidate return windows built from
       public Yahoo prices of the same stocks -> which window is the label?
    2. Split that window into pieces and compute every model's IC on each piece.
       A feature that peeks inside the target window shows up as a large IC on
       the intraday piece open(t)->close(t).
    """
    import yfinance as yf

    rng = np.random.default_rng(seed)
    sample = list(rng.choice(d["id"].unique(), n_stocks, replace=False))
    tk = {i: _yahoo_symbol(i) for i in sample}
    px = yf.download(list(tk.values()), start="2021-12-01", end="2023-04-20", auto_adjust=True,
                     progress=False, threads=True)
    inv = {v: k for k, v in tk.items()}
    O, C = px["Open"].rename(columns=inv), px["Close"].rename(columns=inv)
    sub = d.assign(day=d["date"].dt.normalize())

    def ic_against(window: pd.DataFrame, cols: list[str]) -> pd.Series:
        s = window.stack().rename("x")
        s.index.names = ["day", "id"]
        m = sub.merge(s.reset_index(), on=["day", "id"]).dropna(subset=["x"])
        return pd.Series({c: m.groupby("day").apply(lambda g: g[c].corr(g["x"], method="spearman"),
                                                    include_groups=False).mean() for c in cols})

    candidates = {
        "open(t) -> open(t+1)": O.shift(-1) / O - 1,
        "close(t-1) -> close(t)": C / C.shift(1) - 1,
        "close(t) -> close(t+1)": C.shift(-1) / C - 1,
        "open(t+1) -> open(t+2)": O.shift(-2) / O.shift(-1) - 1,
    }
    label = pd.DataFrame({k: ic_against(w, ["return"]) for k, w in candidates.items()}).T
    label.columns = ["rank corr. with authors' label"]

    pieces = {
        "gap close(t-1)->open(t)  [known at open]": O / C.shift(1) - 1,
        "intraday open(t)->close(t)  [inside target]": C / O - 1,
        "overnight close(t)->open(t+1)  [inside target]": O.shift(-1) / C - 1,
        "intraday t-1  [past]": C.shift(1) / O.shift(1) - 1,
    }
    cols = ["finpfn_median_pred", "finpfn_mean_pred", "lgbm_pred", "ridge_pred", "mlp_pred", "prev_target"]
    by_piece = pd.DataFrame({k: ic_against(w, cols) for k, w in pieces.items()}).T.rename(columns=MODELS)
    return {"label_window": label.sort_values(label.columns[0], ascending=False), "ic_by_piece": by_piece,
            "n_stocks": int(C.notna().any().sum())}


def timing_figure(by_piece: pd.DataFrame, path=None):
    cols = ["FinPFN (median)", "LightGBM", "Ridge"]
    colors = ["#257de0", "#00b894", "#f2a600"]
    t = by_piece[cols]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = np.arange(len(t))
    for k, (c, col) in enumerate(zip(cols, colors)):
        ax.barh(y + (k - 1) * 0.26, t[c], 0.24, color=col, label=c)
    ax.axvline(0, color="#9c9c9c", lw=1)
    ax.set_yticks(y, [s.replace("  [", "\n[") for s in t.index], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("mean daily rank IC of the prediction made at t")
    ax.set_title("Which part of the price path do the predictions know?")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax.grid(axis="y", visible=False)
    if path is not None:
        fig.savefig(path)
    return fig


# --------------------------------------------------------------------------- feature timing (authors' data)
def feature_timing(test: pd.DataFrame, features: list[str], n_stocks: int = 300, seed: int = 0) -> pd.DataFrame:
    """Mean daily rank IC of every feature (dated t) with pieces of the price path.

    A feature computed with prices *inside* the target window open(t)->open(t+1)
    would correlate with the intraday return open(t)->close(t).  A feature computed
    up to close(t-1) correlates with the intraday return of t-1 instead.
    """
    import yfinance as yf

    rng = np.random.default_rng(seed)
    sample = list(rng.choice(test["id"].unique(), n_stocks, replace=False))
    tk = {i: _yahoo_symbol(i) for i in sample}
    px = yf.download(list(tk.values()), start="2021-12-01", end="2023-04-20", auto_adjust=True,
                     progress=False, threads=True)
    inv = {v: k for k, v in tk.items()}
    O, C = px["Open"].rename(columns=inv), px["Close"].rename(columns=inv)
    pieces = {"intraday t-1 (past)": C.shift(1) / O.shift(1) - 1, "gap close(t-1)->open(t)": O / C.shift(1) - 1,
              "intraday t (inside target)": C / O - 1, "overnight t->t+1 (inside target)": O.shift(-1) / C - 1}
    sub = test[test["id"].isin(sample)].assign(day=lambda x: x["date"].dt.normalize())
    res = {}
    for name, w in pieces.items():
        s = w.stack().rename("x")
        s.index.names = ["day", "id"]
        m = sub.merge(s.reset_index(), on=["day", "id"]).dropna(subset=["x"])
        r = m.groupby("day")[features + ["x"]].rank()
        r["day"] = m["day"].values
        res[name] = {f: r.groupby("day").apply(lambda g: g[f].corr(g["x"]), include_groups=False).mean() for f in features}
    return pd.DataFrame(res)


def feature_timing_figure(t: pd.DataFrame, path=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x, y = t["intraday t-1 (past)"], t["intraday t (inside target)"]
    ax.scatter(x, y, s=28, color="#257de0", zorder=3)
    for f in t.index:
        if abs(x[f]) > 0.2 or abs(y[f]) > 0.04:
            ax.annotate(f, (x[f], y[f]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.axvline(0, color="#9c9c9c", lw=1)
    ax.set(xlabel="IC with intraday return of t-1 (already known)", ylabel="IC with intraday return of t\n(inside the target window)",
           title="Each of the authors' 30 features, dated t")
    ax.set_ylim(-0.3, 0.3)
    if path is not None:
        fig.savefig(path)
    return fig

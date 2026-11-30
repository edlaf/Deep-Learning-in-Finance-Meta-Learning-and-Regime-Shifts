"""PART 1 of the report: re-run the AUTHORS' FinPFN on the AUTHORS' data (CSI 500, daily).

    python scripts/reproduce_authors.py [--device mps] [--stages protocol seed2 benchmarks contamination evaluate]

Needs data/external/finpfn/30features_csi500.parquet (authors' OneDrive) and
models/finpfn_30feats_csi500.ckpt (authors' GitHub). Outputs -> results/authors_repro/.
"""
import argparse
import json
from pathlib import Path

import metapfn  # noqa: F401
import numpy as np
import pandas as pd

from metapfn import metrics, plotting
from metapfn.audit import load_official_predictions, regime_mask
from metapfn.official import fit_benchmarks_on_authors_data, load_authors_dataset, nll_by_year, run_authors_protocol
from metapfn.utils import get_device

OUT = Path("results/authors_repro")
CKPT = {"finpfn": "models/finpfn_30feats_csi500.ckpt", "tabpfn": "models/tabpfn-v2-regressor.ckpt"}
STAGES = ["protocol", "seed2", "benchmarks", "contamination", "evaluate", "strategy"]


def evaluate(data):
    plotting.set_style()
    fig = OUT / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    test = data["test"][["date", "id", "target"]].rename(columns={"target": "ret_pct"})
    test["ret_z"] = test.groupby("date")["ret_pct"].transform(lambda x: (x - x.mean()) / x.std())

    # our run of their protocol: average duplicate draws of the same stock-day
    run = pd.read_parquet(OUT / "protocol_seed42.parquet")
    group_z = run.groupby(["date", "id"])["target"].mean().rename("target_groupz")
    preds = run.drop(columns="target").groupby(["date", "id"]).mean()
    bench = pd.read_parquet(OUT / "benchmarks.parquet").set_index(["date", "id"])
    df = test.set_index(["date", "id"]).join(preds, how="inner").join(group_z).join(bench, how="left").reset_index()
    df = df.sort_values(["id", "date"])
    df["prev"] = -df.groupby("id")["ret_pct"].shift(1)  # sign-flipped yesterday's return
    df = df.sort_values(["date", "id"])
    models = {"finpfn_median_pred": "finpfn", "finpfn_mean_pred": "finpfn_mean", "tabpfn_median_pred": "tabpfn",
              "lgbm": "lgbm", "ridge": "ridge", "mlp": "mlp", "rf": "rf", "prev": "prev"}
    df = df.rename(columns=models)
    names = list(models.values())

    ic_fair = metrics.daily_ic(df, names, target="ret_pct")
    ic_paper = ic_fair.copy()
    for m in ("finpfn", "finpfn_mean", "tabpfn"):
        ic_paper[m] = metrics.daily_ic(df, [m], target="target_groupz")[m]
    reg = regime_mask(ic_fair.index)
    ir = lambda x: x.mean() / x.std()
    table = pd.DataFrame({"mean_IC": ic_fair.mean(), "IR_paper_way": ir(ic_paper), "IR_consistent": ir(ic_fair),
                          "IR_regime_paper_way": ir(ic_paper[reg]), "IR_regime_consistent": ir(ic_fair[reg])})

    rows, bts = {}, {}
    for m in names:
        bt = metrics.long_short_backtest(df, m, ret="ret_pct", cost_bps=0)
        bts[m] = bt
        sw = metrics.cost_sweep(bt, [0, 1.5, 2, 5])
        rows[m] = {"turnover_%_of_book": metrics.one_way_turnover_pct(bt).mean(),
                   "breakeven_half_spread_bp": metrics.breakeven_cost_bps(bt),
                   **{f"sharpe@{c:g}bp": sw.loc[c, "sharpe"] for c in sw.index}}
    table = table.join(pd.DataFrame(rows).T)
    table.round(4).to_csv(OUT / "table_reproduction.csv")

    # stability of the protocol itself: same weights, different random groups
    stab = {}
    if (OUT / "protocol_seed7.parquet").exists():
        r2 = pd.read_parquet(OUT / "protocol_seed7.parquet").drop(columns="target").groupby(["date", "id"]).mean()
        j = preds.join(r2, rsuffix="_s7", how="inner")
        stab["corr_seed42_vs_seed7_finpfn_median"] = float(j["finpfn_median_pred"].corr(j["finpfn_median_pred_s7"]))
    pub = load_official_predictions().set_index(["date", "id"])
    j = preds.join(pub[["finpfn_median_pred", "finpfn_mean_pred"]], rsuffix="_pub", how="inner")
    stab["corr_ours_vs_published_finpfn_median"] = float(j["finpfn_median_pred"].corr(j["finpfn_median_pred_pub"]))
    stab["n_dates"], stab["unique_stocks_per_day"] = int(df.date.nunique()), float(df.groupby("date").id.nunique().mean())
    json.dump(stab, open(OUT / "stability.json", "w"), indent=2)

    bts["finpfn_authors"], rows["finpfn_authors"] = bts["finpfn"], rows["finpfn"]  # label as the authors' model
    trade = ["finpfn_authors", "lgbm", "ridge", "rf", "prev"]
    plotting.sharpe_vs_cost({m: metrics.cost_sweep(bts[m], [0, 1, 1.5, 2, 3, 5, 7.5, 10]) for m in trade},
                            "CSI 500 (authors' model, re-run): Sharpe when paying the spread",
                            {m: rows[m]["breakeven_half_spread_bp"] for m in trade}, fig / "sharpe_vs_cost.png")
    plotting.rolling_sharpe_plot({m: metrics.rolling_sharpe(bts[m].gross) for m in trade},
                                 "CSI 500: rolling 3-month Sharpe (gross)", fig / "rolling_sharpe.png")
    plotting.turnover_plot({m: metrics.one_way_turnover_pct(bts[m]) for m in trade},
                           "CSI 500: daily turnover of the long-short", fig / "turnover.png")
    # apples-to-apples: our re-run vs. the authors' *published* benchmark predictions, same rows, same target
    same = pub.join(preds.add_prefix("rerun_"), how="inner").join(
        test.set_index(["date", "id"])[["ret_pct"]], how="left").reset_index()
    cols = {"rerun_finpfn_median_pred": "FinPFN re-run (median)", "rerun_finpfn_mean_pred": "FinPFN re-run (mean)",
            "finpfn_median_pred": "FinPFN published (median)", "lgbm_pred": "LightGBM published",
            "ridge_pred": "Ridge published", "mlp_pred": "MLP published", "rf_pred": "RF published",
            "neg_prev": "-(yesterday's return)"}
    ic_same = metrics.daily_ic(same, list(cols), target="ret_pct")
    reg_s = regime_mask(ic_same.index)
    same_tab = pd.DataFrame({"IR_all": ir(ic_same), "IR_regime": ir(ic_same[reg_s])})
    same_tab["p_rerun_better"] = [metrics.paired_bootstrap_pvalue(ic_same, "rerun_finpfn_median_pred", c)
                                  if c != "rerun_finpfn_median_pred" else np.nan for c in ic_same.columns]
    same_tab.rename(index=cols).round(4).to_csv(OUT / "same_rows_comparison.csv")
    stab["same_rows_stocks_per_day"] = float(same.groupby("date").size().mean())
    json.dump(stab, open(OUT / "stability.json", "w"), indent=2)
    print(table.round(3).to_string())
    print(same_tab.rename(index=cols).round(3).to_string())
    print(json.dumps(stab, indent=2))


def contamination_figure(t, path):
    import matplotlib.pyplot as plt

    plotting.set_style()
    colors = {"train": "#257de0", "valid": "#f2a600", "test": "#ec4647"}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(t.index.astype(str), t["gain"], color=[colors[p] for p in t["period"]])
    for x, (g, p) in enumerate(zip(t["gain"], t["period"])):
        ax.text(x, g + 0.002, f"{g:.3f}", ha="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, ["train (fine-tuning)", "valid", "test"], fontsize=8, loc="upper left", ncol=3)
    ax.set(ylabel="NLL(TabPFN) - NLL(FinPFN)", ylim=(0, t["gain"].max() * 1.45),
           title="Authors' checkpoint: gain over the base model, by year")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def strategy(data):
    """Mean-variance portfolio for every model, evaluated on the TRUE (un-winsorised) open-to-open returns.

    The authors' ``target`` is cross-sectionally demeaned and winsorised to [-4.97%, +6.81%], so it is not a
    tradable return. P&L and covariance use public open(t)->open(t+1) returns instead (|r| > 25% treated as
    data errors; A-share limits are 10-20%). Also reported with a one-day execution delay.
    """
    from metapfn.official import download_true_returns
    from metapfn.portfolio import run_strategy

    plotting.set_style()
    fig = OUT / "figures"
    ids = pd.concat([data["valid"], data["test"]])["id"].unique()
    tr = download_true_returns(ids)
    tr = tr[tr["true_ret"].abs() < 25].rename(columns={"day": "date"})
    run = pd.read_parquet(OUT / "protocol_seed42.parquet").drop(columns="target").groupby(["date", "id"]).mean()
    run.index = run.index.set_levels(pd.to_datetime(run.index.levels[0]).normalize(), level=0)
    bench = pd.read_parquet(OUT / "benchmarks.parquet")
    bench["date"] = pd.to_datetime(bench["date"]).dt.normalize()
    df = tr.set_index(["date", "id"]).join(run, how="left").join(bench.set_index(["date", "id"]), how="left")
    ours = Path("results/csi500_ours/pfn_predictions.parquet")
    if ours.exists():  # our own FinPFN implementation, fine-tuned on the same CSI data
        o = pd.read_parquet(ours)[["date", "id", "finpfn"]].rename(columns={"finpfn": "finpfn_ours_csi"})
        o["date"] = pd.to_datetime(o["date"]).dt.normalize()
        df = df.join(o.set_index(["date", "id"]), how="left")
    df = df.reset_index().sort_values(["id", "date"])
    df["neg_prev"] = -df.groupby("id")["true_ret"].shift(1)  # -(true return open(t-1) -> open(t))
    df = df.rename(columns={"finpfn_median_pred": "finpfn_authors", "tabpfn_median_pred": "tabpfn"})
    test_days = df["finpfn_authors"].notna()
    df.loc[~test_days, "neg_prev"] = np.nan  # trade only on test days
    models = [m for m in ["finpfn_authors", "finpfn_ours_csi", "tabpfn", "lgbm", "ridge", "rf", "mlp", "neg_prev"]
              if m in df.columns]
    summary, bts = run_strategy(df, models, (1.5, 2.0), (50.0,), ret="true_ret", delays=(0, 1))
    summary.to_csv(OUT / "strategy_summary.csv", index=False)
    main = summary[summary.delay == 0]
    order = list(main[main.half_spread_bps == 2.0].sort_values("sharpe_net", ascending=False).model)
    plotting.strategy_sharpe_bars(main, order, "CSI 500, true returns: mean-variance strategy", fig / "strategy_sharpe.png")
    lag = summary[summary.delay == 1]
    plotting.strategy_sharpe_bars(lag, order, "CSI 500, true returns, execution delayed one day", fig / "strategy_sharpe_delay1.png")
    focus = [m for m in ["finpfn_authors", "finpfn_ours_csi", "lgbm", "ridge", "rf", "neg_prev"] if m in models]
    plotting.strategy_cumulative({m: bts[(m, 2.0, 50.0, 0)] for m in focus},
                                 "CSI 500 (true returns): mean-variance strategy, net of a 2 bp half-spread", fig / "strategy_cumulative.png")
    plotting.rolling_sharpe_plot({m: metrics.rolling_sharpe(bts[(m, 2.0, 50.0, 0)]["net"]) for m in focus},
                                 "CSI 500: rolling 3-month Sharpe of the strategy (net, 2 bp)", fig / "strategy_rolling_sharpe.png")
    print(summary.pivot_table(index="model", columns=["delay", "half_spread_bps"], values="sharpe_net").round(2).to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    p.add_argument("--max-dates", type=int, default=None)
    a = p.parse_args()
    device = get_device(a.device)
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_authors_dataset()
    if "protocol" in a.stages:
        run_authors_protocol(data["test"], data["features"], CKPT, device=device, seed=42,
                             max_dates=a.max_dates).to_parquet(OUT / "protocol_seed42.parquet")
    if "seed2" in a.stages:  # same weights, other random groups (first 60 days) -> protocol noise
        run_authors_protocol(data["test"], data["features"], {"finpfn": CKPT["finpfn"]}, device=device, seed=7,
                             max_dates=60).to_parquet(OUT / "protocol_seed7.parquet")
    if "benchmarks" in a.stages:
        fit_benchmarks_on_authors_data(data).to_parquet(OUT / "benchmarks.parquet")
    if "contamination" in a.stages:
        t = nll_by_year(data, CKPT, device)
        t["gain"] = t["tabpfn"] - t["finpfn"]
        t.to_csv(OUT / "nll_by_year.csv")
        print(t.round(4).to_string())
    if "contamination" in a.stages or "evaluate" in a.stages:
        contamination_figure(pd.read_csv(OUT / "nll_by_year.csv", index_col=0), OUT / "figures" / "contamination.png")
    if "evaluate" in a.stages:
        evaluate(data)
    if "strategy" in a.stages:
        strategy(data)


if __name__ == "__main__":
    main()

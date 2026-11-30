"""Single entry point that regenerates every result of the project.

    python -m metapfn.pipeline --config configs/default.yaml            # everything
    python -m metapfn.pipeline --config configs/default.yaml --stages evaluate

Stages (each one caches its output under ``results/<name>/``):

    data       download prices, build features / panel in DuckDB
    train      episodic fine-tuning TabPFN -> FinPFN (early-stopped on validation)
    predict    out-of-sample predictions of FinPFN (+ zero-shot TabPFN, extra ckpts)
    baselines  ridge / LightGBM / RF / MLP / local ridge / naive signals
    evaluate   IC, IR, bootstrap, regime days, portfolios, figures, tables
    strategy   daily mean-variance portfolio (alpha = predictions, realised-return covariance,
               L1 execution costs) for every model at 1.5 / 2 bp half-spread
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, plotting, regimes
from .baselines import run_baselines
from .config import ExperimentConfig
from .data import MarketDatabase, build_database
from .episodes import CrossSectionStore
from .model import FinPFN
from .predict import predict_period
from .train import fine_tune
from .utils import get_device, get_logger, set_seed

# numpy>=2 + Apple Accelerate emit spurious "encountered in matmul" warnings in sklearn
warnings.filterwarnings("ignore", message=".*encountered in matmul")
warnings.filterwarnings("ignore", category=FutureWarning)
log = get_logger()
STAGES = ["data", "train", "predict", "baselines", "evaluate", "strategy"]


class Pipeline:
    def __init__(self, cfg: ExperimentConfig, retrain: bool = False):
        self.cfg = cfg
        self.retrain = retrain
        self.out = cfg.results_path
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "figures").mkdir(exist_ok=True)
        cfg.save(self.out / "config.yaml")
        set_seed(cfg.train.seed)
        self._panel = None
        self._store = None
        self._features = None

    # ------------------------------------------------------------ cached data
    @property
    def panel(self) -> pd.DataFrame:
        if self._panel is None:
            with MarketDatabase(self.cfg.data.db_path, read_only=True) as db:
                self._panel = db.read_panel(start=self.cfg.split.train_start, end=self.cfg.split.test_end)
        return self._panel

    @property
    def features(self) -> list[str]:
        if self._features is None:
            with MarketDatabase(self.cfg.data.db_path, read_only=True) as db:
                self._features = db.feature_names()
        return self._features

    @property
    def store(self) -> CrossSectionStore:
        if self._store is None:
            self._store = CrossSectionStore(self.panel, self.features)
        return self._store

    def test_indices(self) -> np.ndarray:
        return self.store.date_indices(self.cfg.split.test_start, self.cfg.split.test_end)

    # ------------------------------------------------------------ stages
    def data(self):
        db = build_database(self.cfg.data)
        log.info("\n" + db.summary().to_string(index=False))
        db.close()

    def train(self):
        best = Path(self.cfg.train.output_checkpoint)
        if best.exists() and not (self.retrain or self.cfg.train.resume):
            log.info(f"Found trained weights at {best} -> skipping training (use --retrain to train again).")
            return
        fine_tune(self.store, self.cfg.split, self.cfg.episode, self.cfg.train, log_dir=self.out / "training")

    def predict(self):
        c, device = self.cfg, get_device(self.cfg.train.device)
        jobs = {"finpfn": c.train.output_checkpoint}
        if c.predict.zero_shot_tabpfn:
            jobs["tabpfn"] = c.train.base_checkpoint
        for name, path in c.predict.extra_checkpoints.items():
            if Path(path).exists():
                jobs[name] = path
            else:
                log.warning(f"checkpoint {path} not found - skipping {name}")
        frames = []
        for name, path in jobs.items():
            log.info(f"Predicting test period with {name} ({path})")
            model = FinPFN.load(path, device=device, seed=c.train.seed)
            frames.append(
                predict_period(model, self.store, self.test_indices(), c.episode.seq_len, c.episode.n_past,
                               device, c.predict.n_repeats, c.predict.batch_size, seed=c.train.seed, name=name)
            )
        preds = frames[0]
        for f in frames[1:]:
            preds = preds.merge(f, on=["date", "id"], how="outer")
        preds.to_parquet(self.out / "pfn_predictions.parquet", index=False)

    def baselines(self):
        preds = run_baselines(self.panel, self.features, self.cfg.split, self.cfg.baselines, self.cfg.train.seed)
        preds.to_parquet(self.out / "baseline_predictions.parquet", index=False)

    def evaluate(self):
        c, fig = self.cfg, self.out / "figures"
        plotting.set_style()
        test = self.panel[self.panel.date >= c.split.test_start][["date", "id", "target"]]
        pfn = pd.read_parquet(self.out / "pfn_predictions.parquet")
        base = pd.read_parquet(self.out / "baseline_predictions.parquet")
        df = test.merge(pfn, on=["date", "id"], how="left").merge(base, on=["date", "id"], how="left")
        models = [m for m in plotting.MODEL_COLORS if m in df.columns]
        df.to_parquet(self.out / "all_predictions.parquet", index=False)

        # ---- information coefficients
        ic = metrics.daily_ic(df, models).dropna(how="all")
        ic.to_csv(self.out / "daily_ic.csv")
        with MarketDatabase(c.data.db_path, read_only=True) as db:
            market = db.read_table("market")
        shift = regimes.volatility_shift(market, c.eval.regime_method, c.eval.vol_window, c.eval.shift_lag)
        reg_days = regimes.regime_days(shift, ic.index, c.eval.regime_quantile)
        buckets = regimes.shift_buckets(shift, ic.index)
        ic_reg = ic.loc[ic.index.intersection(reg_days)]

        s_all, s_reg = metrics.ic_summary(ic, c.eval.ann_factor), metrics.ic_summary(ic_reg, c.eval.ann_factor)
        s_all.to_csv(self.out / "ic_summary_all_days.csv")
        s_reg.to_csv(self.out / "ic_summary_regime_days.csv")
        boot_all = metrics.bootstrap_ir(ic, c.eval.n_boot, c.eval.boot_size, seed=c.train.seed)
        boot_reg = metrics.bootstrap_ir(ic_reg, c.eval.n_boot, max(10, len(ic_reg)), seed=c.train.seed)
        pvals = {
            m: {"all_days": metrics.paired_bootstrap_pvalue(ic, "finpfn", m),
                "regime_days": metrics.paired_bootstrap_pvalue(ic_reg, "finpfn", m)}
            for m in models if m != "finpfn"
        }

        # ---- portfolios
        bts, port_rows, deciles = {}, [], {}
        for m in models:
            bt = metrics.long_short_backtest(df, m, n=c.eval.n_deciles, cost_bps=c.eval.cost_bps)
            bts[m] = bt
            g, n = metrics.performance_stats(bt.gross), metrics.performance_stats(bt.net)
            port_rows.append({"model": m, "sharpe_gross": g["sharpe"], "sharpe_net": n["sharpe"],
                              "ann_return_gross_%": g["ann_return_%"], "ann_return_net_%": n["ann_return_%"],
                              "max_dd_gross_%": g["max_drawdown_%"], "avg_daily_turnover": bt.turnover.mean()})
        portfolios = pd.DataFrame(port_rows).set_index("model")
        portfolios["turnover_%_of_book"] = [metrics.one_way_turnover_pct(bts[m]).mean() for m in portfolios.index]
        portfolios["breakeven_half_spread_bp"] = [metrics.breakeven_cost_bps(bts[m]) for m in portfolios.index]
        for cbp in c.eval.report_costs_bps:
            portfolios[f"sharpe@{cbp:g}bp"] = [metrics.cost_sweep(bts[m], [cbp], c.eval.ann_factor)["sharpe"].iloc[0]
                                              for m in portfolios.index]
        portfolios.to_csv(self.out / "portfolio_summary.csv")
        spreads = sorted({0, 1, 1.5, 2, 3, 5, 7.5, 10, *c.eval.report_costs_bps})
        sweeps = {m: metrics.cost_sweep(bts[m], spreads, c.eval.ann_factor) for m in models}
        pd.concat(sweeps, names=["model"]).to_csv(self.out / "cost_sweep.csv")
        for m in ["finpfn", "lgbm"]:
            if m in models:
                deciles[m] = metrics.decile_returns(df, m, n=c.eval.n_deciles)

        # ---- figures
        order = list(s_all.sort_values("IR", ascending=False).index)
        hist_path = self.out / "training" / "history.csv"
        if hist_path.exists():
            plotting.training_curve(pd.read_csv(hist_path), fig / "training_curve.png")
        plotting.ir_bars({"All test days": s_all, f"Regime-shift days (n={len(ic_reg)})": s_reg}, order,
                         fig / "ir_bars.png")
        plotting.bootstrap_box(boot_all, order, "Bootstrapped IR - all test days", fig / "bootstrap_ir_all.png")
        plotting.bootstrap_box(boot_reg, order, "Bootstrapped IR - regime-shift days", fig / "bootstrap_ir_regime.png")
        focus = [m for m in ["finpfn", "tabpfn", "ridge_local", "lgbm", "ridge"] if m in models]
        plotting.ic_by_bucket(ic, buckets, focus, fig / "ic_by_vol_shift.png")
        plotting.decile_cumulative(deciles, fig / "deciles.png")
        plotting.cumulative_long_short({m: bts[m] for m in focus}, None, fig / "long_short.png", c.eval.cost_bps)
        plotting.market_regimes(market, shift, reg_days, c.split.test_start, fig / "market_regimes.png")
        trade = [m for m in ["finpfn", "ridge_local", "lgbm", "ridge", "rf"] if m in models]
        plotting.sharpe_vs_cost({m: sweeps[m] for m in trade}, "Long-short Sharpe when paying the spread",
                                {m: portfolios.loc[m, "breakeven_half_spread_bp"] for m in trade}, fig / "sharpe_vs_cost.png")
        plotting.rolling_sharpe_plot({m: metrics.rolling_sharpe(bts[m].gross) for m in trade},
                                     "Rolling 3-month Sharpe of the long-short (gross)", fig / "rolling_sharpe.png")
        plotting.turnover_plot({m: metrics.one_way_turnover_pct(bts[m]) for m in trade},
                               "Daily turnover of the long-short", fig / "turnover.png")

        headline = {
            "n_test_days": int(ic.shape[0]),
            "n_regime_days": int(len(ic_reg)),
            "regime_days": [str(d.date()) for d in reg_days],
            "IR_all": s_all["IR"].round(4).to_dict(),
            "IR_regime": s_reg["IR"].round(4).to_dict(),
            "mean_IC_all": s_all["mean_IC"].round(5).to_dict(),
            "p_value_finpfn_better": pvals,
            "sharpe_long_short_gross": portfolios["sharpe_gross"].round(3).to_dict(),
            "sharpe_long_short_net": portfolios["sharpe_net"].round(3).to_dict(),
            "turnover_pct_of_book": portfolios["turnover_%_of_book"].round(1).to_dict(),
            **{f"sharpe_at_{cbp:g}bp": portfolios[f"sharpe@{cbp:g}bp"].round(3).to_dict() for cbp in c.eval.report_costs_bps},
            "breakeven_half_spread_bp": portfolios["breakeven_half_spread_bp"].round(2).to_dict(),
        }
        with open(self.out / "headline.json", "w") as fh:
            json.dump(headline, fh, indent=2)
        log.info("\n=== IC summary, all test days ===\n" + s_all.round(4).to_string())
        log.info("\n=== IC summary, regime-shift days ===\n" + s_reg.round(4).to_string())
        log.info("\n=== Long-short portfolios ===\n" + portfolios.round(3).to_string())
        return headline

    def strategy(self):
        from .portfolio import MVOConfig, run_strategy

        c, fig = self.cfg, self.out / "figures"
        plotting.set_style()
        preds = pd.read_parquet(self.out / "all_predictions.parquet").drop(columns="target")
        start = self.store.dates[max(0, int(self.test_indices()[0]) - 200)]
        hist = self.panel[self.panel.date >= start][["date", "id", "target"]]
        df = hist.merge(preds, on=["date", "id"], how="left")
        models = [m for m in plotting.MODEL_COLORS if m in df.columns and m != "prev_year"]
        summary, bts = run_strategy(df, models, tuple(c.eval.report_costs_bps), (50.0,))
        sens, _ = run_strategy(df, ["finpfn", "lgbm", "ridge", "rf", "ridge_local"], (2.0,), (20.0, 100.0))
        summary.to_csv(self.out / "strategy_summary.csv", index=False)
        sens.to_csv(self.out / "strategy_gamma_sensitivity.csv", index=False)
        pd.concat({f"{m}|{cb:g}": bt for (m, cb, g), bt in bts.items()}, names=["run"]).to_parquet(self.out / "strategy_daily.parquet")
        order = list(summary[summary.half_spread_bps == 2.0].sort_values("sharpe_net", ascending=False).model)
        plotting.strategy_sharpe_bars(summary, order, "US residual returns: mean-variance strategy", fig / "strategy_sharpe.png")
        focus = [m for m in ["finpfn", "ridge_local", "lgbm", "ridge", "rf"] if m in models]
        plotting.strategy_cumulative({m: bts[(m, 2.0, 50.0)] for m in focus},
                                     "US: mean-variance strategy, net of a 2 bp half-spread", fig / "strategy_cumulative.png")
        plotting.rolling_sharpe_plot({m: metrics.rolling_sharpe(bts[(m, 2.0, 50.0)]["net"]) for m in focus},
                                     "US: rolling 3-month Sharpe of the strategy (net, 2 bp)", fig / "strategy_rolling_sharpe.png")
        log.info("\n=== Mean-variance strategy ===\n" + summary.round(3).to_string(index=False))

    def run(self, stages=STAGES):
        for st in stages:
            log.info(f"===== stage: {st} =====")
            getattr(self, st)()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    p.add_argument("--resume", action="store_true", help="resume training from the last checkpoint")
    p.add_argument("--retrain", action="store_true", help="train even if trained weights already exist")
    args = p.parse_args(argv)
    cfg = ExperimentConfig.from_yaml(args.config)
    cfg.train.resume = cfg.train.resume or args.resume
    _check_inputs(cfg, args.stages)
    Pipeline(cfg, retrain=args.retrain).run(args.stages)


def _check_inputs(cfg: ExperimentConfig, stages) -> None:
    """Fail early with an actionable message when the raw data or weights are missing."""
    db = Path(cfg.data.db_path)
    needs_db = any(st in stages for st in ["train", "predict", "baselines", "evaluate", "strategy"])
    if "data" in stages and cfg.data.source == "intraday" and not Path(cfg.data.intraday_dir).exists():
        raise SystemExit(
            f"Intraday data folder '{cfg.data.intraday_dir}' not found (vendor data, not distributed: ~1 GB).\n"
            "  * To look at the results: open notebooks/finpfn_report.ipynb - it only reads results/ (committed).\n"
            "  * To rebuild everything on free data: python -m metapfn.pipeline --config configs/sp500_yahoo.yaml\n"
            "  * Otherwise set data.intraday_dir in configs/default.yaml to your folder of YYYYMMDD.csv files.")
    if needs_db and "data" not in stages and not db.exists():
        raise SystemExit(f"Database {db} not found - run the 'data' stage first (see message above / README).")
    if "predict" in stages and not Path(cfg.train.base_checkpoint).exists():
        raise SystemExit("TabPFN base weights missing: python scripts/fetch_checkpoints.py")


if __name__ == "__main__":
    main()

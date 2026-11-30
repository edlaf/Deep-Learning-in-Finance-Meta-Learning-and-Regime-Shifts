"""Typed experiment configuration.

Every tunable number of the pipeline lives here, so an experiment is fully
described by one YAML file (see ``configs/``).  Unknown keys in the YAML raise
an error instead of being silently ignored.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class DataConfig:
    """Where the data comes from and how the panel is built."""

    db_path: str = "data/market.duckdb"
    # "intraday": 15-min bars with residualised returns (US, 2010-2014, headline data)
    # "yahoo"   : daily OHLCV from Yahoo Finance (S&P 500, alternative/robustness)
    # "parquet" : a ready-made panel, e.g. the authors' CSI 500 dataset (target = return in fraction)
    source: str = "intraday"
    intraday_dir: str = "../data_intraday"  # folder of YYYYMMDD.csv files
    parquet_path: str = "data/external/finpfn/30features_csi500.parquet"  # source "parquet": a ready panel (date, id, target, features)
    ff_path: Optional[str] = "data/external/ff5_daily.parquet"  # Fama-French 5 daily factors
    daily_parquet: str = "data/processed/us_daily_resid.parquet"
    panel_parquet: str = "data/processed/panel.parquet"
    warmup_days: int = 120  # feature warm-up (intraday source)
    # "sp500" = current S&P 500 constituents (Wikipedia); otherwise a path to a
    # CSV file with a ``ticker`` column.
    universe: str = "sp500"
    max_tickers: Optional[int] = None  # cut the universe (useful for quick runs)
    start: str = "2004-01-01"  # download start (features need ~1y of warm-up)
    end: Optional[str] = None  # None = today
    min_price: float = 2.0  # drop penny stocks on a given day
    min_dollar_volume: float = 1e6  # drop very illiquid stock-days (20d avg, USD)
    max_abs_return: float = 0.5  # |daily return| above this is treated as a data error
    feature_norm: str = "paper"  # paper (median-impute, winsorise 1/99, z-score) | rank_gauss | rank_uniform
    winsor: float = 0.01  # cross-sectional winsorisation level (paper: 1st/99th pct)


@dataclass
class SplitConfig:
    """Chronological train / validation / test split (no shuffling across time)."""

    train_start: str = "2006-01-01"
    valid_start: str = "2019-01-01"
    test_start: str = "2021-01-01"
    test_end: Optional[str] = None


@dataclass
class EpisodeConfig:
    """How a meta-learning *task* (episode) is cut out of the panel.

    One episode = ``n_past`` context days + 1 query day, each with
    ``seq_len // (n_past + 1)`` stocks (same stocks on every day of the window).
    """

    seq_len: int = 100
    n_past: int = 1


@dataclass
class TrainConfig:
    base_checkpoint: str = "models/tabpfn-v2-regressor.ckpt"
    output_checkpoint: str = "models/finpfn_sp500.ckpt"  # best model (lowest validation NLL)
    checkpoint_dir: str = "models/finpfn_sp500"  # last.ckpt, epoch_XXX.ckpt, optimiser state
    save_every: int = 5  # keep a snapshot every N epochs (0 = never)
    resume: bool = False  # continue from checkpoint_dir/last.ckpt if present
    device: str = "auto"  # auto | cpu | mps | cuda
    seed: int = 42
    learning_rate: float = 3e-5
    weight_decay: float = 0.0
    batch_size: int = 16  # episodes per optimiser step
    steps_per_epoch: int = 25
    max_epochs: int = 40
    patience: int = 8  # epochs without validation improvement before stopping
    grad_clip: float = 1.0
    time_limit_min: float = 60.0
    n_valid_dates: int = 120  # validation episodes are drawn from this many dates
    n_valid_groups: int = 4  # ... and this many stock groups per date


@dataclass
class PredictConfig:
    n_repeats: int = 3  # random stock partitions averaged per test day
    batch_size: int = 64
    zero_shot_tabpfn: bool = True  # also predict with the *un*-fine-tuned base model
    # optional extra PFN checkpoints evaluated zero-shot, e.g. the authors' released
    # {"finpfn_authors_us": "models/finpfn_90feats_us.ckpt"} (skipped if file missing)
    extra_checkpoints: dict = field(default_factory=dict)


@dataclass
class BaselineConfig:
    models: list = field(
        default_factory=lambda: ["ridge", "lgbm", "rf", "mlp", "ridge_local", "prev", "prev_year"]
    )
    max_train_rows: int = 400_000
    ridge_alpha: float = 10.0
    local_ridge_alpha: float = 100.0


@dataclass
class EvalConfig:
    regime_method: str = "realized"  # realized | vix
    regime_quantile: float = 0.95  # top (1-q) share of test days = regime-shift days
    vol_window: int = 5
    shift_lag: int = 5
    n_boot: int = 1000
    boot_size: int = 200
    n_deciles: int = 10
    cost_bps: float = 2.0  # half-spread paid per unit traded, used for the 'net' long-short curve
    report_costs_bps: list = field(default_factory=lambda: [1.5, 2.0])  # net Sharpe reported at these half-spreads
    ann_factor: int = 252


@dataclass
class ExperimentConfig:
    name: str = "default"
    results_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    predict: PredictConfig = field(default_factory=PredictConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path) as fh:
            raw = yaml.safe_load(fh) or {}
        return _build(cls, raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    @property
    def results_path(self) -> Path:
        return Path(self.results_dir) / self.name


def _build(cls, raw: dict):
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise KeyError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in raw.items():
        default = getattr(cls(), name)
        kwargs[name] = _build(type(default), value) if is_dataclass(default) else value
    return cls(**kwargs)

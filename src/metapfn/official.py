"""Re-run the AUTHORS' model on the AUTHORS' data with the AUTHORS' protocol.

Inputs (not committed):
    data/external/finpfn/30features_csi500.parquet   the authors' CSI 500 dataset (OneDrive)
    models/finpfn_30feats_csi500.ckpt                 the authors' released FinPFN weights
    models/tabpfn-v2-regressor.ckpt                   TabPFN v2 base weights

Protocol, written from a reading of the official notebook ``finpfn.ipynb`` (cells 6, 13, 14):

* split: train < 2021-01-01 <= valid < 2022-01-01 <= test; target in percent (x100);
* for each pair of consecutive test dates (t-1, t): keep stocks present on both dates;
  draw ``ceil(n / 50)`` groups of 50 stocks *with replacement* (``np.random.seed(42)``);
* in each group, z-score the target per date; context = the group's rows at t-1
  (features + z-scored target), query = the same stocks at t;
* ``TabPFNRegressor(model_path=ckpt).fit(context).predict(query, output_type="full")``
  with TabPFN's *default* inference preprocessing: the notebook defines a config that
  disables it, but the argument is commented out.  Both variants are supported here.

The code below is my own re-implementation of that protocol, not a copy.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .utils import get_logger

log = get_logger()

SPLIT1, SPLIT2 = "2021-01-01", "2022-01-01"


def load_authors_dataset(path: str | Path = "data/external/finpfn/30features_csi500.parquet",
                         percentage: bool = True) -> dict[str, pd.DataFrame]:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    if percentage:
        df["target"] = df["target"] * 100
    return {
        "train": df[df["date"] < SPLIT1],
        "valid": df[(df["date"] >= SPLIT1) & (df["date"] < SPLIT2)],
        "test": df[df["date"] >= SPLIT2],
        "features": [c for c in df.columns if c not in ("date", "id", "target")],
    }


def _zscore(x: pd.Series) -> pd.Series:
    sd = x.std()
    return (x - x.mean()) / sd if sd != 0 else x * 0


_MODEL_CACHE: dict = {}


def _cache_checkpoint_loading() -> None:
    """``TabPFNRegressor.fit`` re-reads the 44 MB checkpoint from disk on *every* call.
    Memoise the loader: identical weights and outputs, ~10x faster for 100-row tasks."""
    import copy

    import tabpfn.regressor as reg

    if getattr(reg, "_metapfn_cached", False):
        return
    original = reg.initialize_tabpfn_model

    def cached(model_path, which, fit_mode, static_seed):
        key = (str(model_path), which, fit_mode, static_seed)
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = original(model_path=model_path, which=which, fit_mode=fit_mode, static_seed=static_seed)
        model, config, bardist = _MODEL_CACHE[key]
        return model, config, copy.deepcopy(bardist)

    reg.initialize_tabpfn_model = cached
    reg._metapfn_cached = True


def _make_regressor(model_path: str, device: str, preprocessing: bool, n_estimators: int | None):
    from tabpfn import TabPFNRegressor

    _cache_checkpoint_loading()

    kw = dict(model_path=model_path, device=device)
    if device == "mps":  # tabpfn 2.0.8 cannot estimate free memory on MPS; batching is irrelevant at 100 rows
        kw["memory_saving_mode"] = False
    if n_estimators is not None:
        kw["n_estimators"] = n_estimators
    if not preprocessing:
        from tabpfn.config import ModelInterfaceConfig, PreprocessorConfig

        kw["inference_config"] = ModelInterfaceConfig(
            FINGERPRINT_FEATURE=False, PREPROCESS_TRANSFORMS=[PreprocessorConfig(name="none")]
        )
    return TabPFNRegressor(**kw)


def run_authors_protocol(
    test: pd.DataFrame,
    features: list[str],
    checkpoints: dict[str, str],
    device: str = "cpu",
    seq_len: int = 100,
    seed: int = 42,
    preprocessing: bool = True,
    n_estimators: int | None = None,
    max_dates: int | None = None,
) -> pd.DataFrame:
    """One row per (query stock draw); columns ``<name>_mean_pred`` / ``<name>_median_pred``."""
    np.random.seed(seed)  # the notebook seeds the global numpy RNG
    k = seq_len // 2
    regs = {name: _make_regressor(path, device, preprocessing, n_estimators) for name, path in checkpoints.items()}
    dates = sorted(test["date"].unique())
    pairs = list(zip(dates[:-1], dates[1:]))[: max_dates]
    by_date = {d: g.set_index("id") for d, g in test.groupby("date")}
    out = []
    t0 = time.time()
    for d0, d1 in tqdm(pairs, desc="authors' protocol"):
        a, b = by_date[d0], by_date[d1]
        stocks = a.index.intersection(b.index).sort_values()
        count = int(np.ceil(len(stocks) / k))
        draws = np.random.choice(stocks, size=(count, k), replace=True)
        for stks in draws:
            ctx, qry = a.loc[stks], b.loc[stks]
            y_ctx = _zscore(ctx["target"]).to_numpy(np.float32)
            res = pd.DataFrame({"id": stks, "date": d1, "target": _zscore(qry["target"]).to_numpy()})
            for name, reg in regs.items():
                reg.fit(ctx[features].to_numpy(np.float32), y_ctx)
                full = reg.predict(qry[features].to_numpy(np.float32), output_type="full")
                res[f"{name}_mean_pred"] = full["mean"]
                res[f"{name}_median_pred"] = full["median"]
            out.append(res)
    log.info(f"authors' protocol: {len(pairs)} dates in {(time.time() - t0) / 60:.1f} min")
    df = pd.concat(out, ignore_index=True)
    # notebook cell 15: sort and drop exact duplicates (same stock drawn twice in one group)
    return df.sort_values(["date", "id"]).drop_duplicates(["id", "date", "target"]).reset_index(drop=True)


def fit_benchmarks_on_authors_data(data: dict, seed: int = 42, max_train_rows: int = 400_000) -> pd.DataFrame:
    """The authors' benchmark training code is not in the repository; re-fit them with our settings."""
    from .baselines import fit_static_models, predict_static
    from .config import BaselineConfig, SplitConfig

    panel = pd.concat([data["train"], data["valid"], data["test"]])
    split = SplitConfig(train_start=str(panel.date.min().date()), valid_start=SPLIT1, test_start=SPLIT2)
    cfg = BaselineConfig(models=["ridge", "lgbm", "rf", "mlp"], max_train_rows=max_train_rows)
    models = fit_static_models(panel, data["features"], split, cfg, seed)
    return predict_static(models, data["test"], data["features"])


# --------------------------------------------------------------------------- contamination test
def nll_by_year(data: dict, checkpoints: dict[str, str], device: str, dates_per_year: int = 60,
                groups_per_date: int = 4, seed: int = 0) -> pd.DataFrame:
    """Validation-style NLL of each checkpoint on episodes from every calendar year.

    If a fine-tuned checkpoint had been trained on (part of) the test period, its gain
    over the base model would be as large in the test years as in the training years.
    """
    from .episodes import CrossSectionStore, EpisodeSampler
    from .model import FinPFN
    from .train import evaluate_nll

    panel = pd.concat([data["train"], data["valid"], data["test"]])
    store = CrossSectionStore(panel, data["features"])
    sampler = EpisodeSampler(store, 100, 1)
    years = pd.DatetimeIndex(store.dates).year
    episodes = {y: sampler.fixed_episodes(np.flatnonzero(years == y), dates_per_year, groups_per_date, seed)
                for y in sorted(set(years))}
    rows = []
    for name, path in checkpoints.items():
        model = FinPFN.load(path, device=device)
        for y, eps in episodes.items():
            rows.append({"model": name, "year": y, "nll": evaluate_nll(model, eps, device)})
    out = pd.DataFrame(rows).pivot(index="year", columns="model", values="nll")
    out["period"] = ["test" if y >= 2022 else "valid" if y == 2021 else "train" for y in out.index]
    return out


# --------------------------------------------------------------------------- true (un-winsorised) returns
def download_true_returns(ids, start: str = "2020-12-01", end: str = "2023-04-20",
                          path: str | Path = "data/external/csi500_true_open_returns.parquet") -> pd.DataFrame:
    """The authors' ``target`` is winsorised (it never leaves [-4.97%, +6.81%]); A-shares move up to
    +/-10% (+/-20% on ChiNext/STAR). Rebuild the *true* open(t)->open(t+1) return from public
    (split/dividend-adjusted) Yahoo prices: one row per (date, id), column ``true_ret`` in %."""
    import yfinance as yf

    path = Path(path)
    if path.exists():
        return pd.read_parquet(path)
    sym = {i: i.replace(".XSHE", ".SZ").replace(".XSHG", ".SS") for i in ids}
    frames = []
    syms = list(sym.values())
    for k in range(0, len(syms), 100):
        px = yf.download(syms[k:k + 100], start=start, end=end, auto_adjust=True, progress=False, threads=True)
        frames.append(px["Open"])
    opens = pd.concat(frames, axis=1)
    opens.index = pd.to_datetime(opens.index).tz_localize(None).normalize()
    inv = {v: k for k, v in sym.items()}
    ret = (opens.shift(-1) / opens - 1).rename(columns=inv) * 100  # open(t) -> open(t+1), in %
    out = ret.stack().rename("true_ret").reset_index()
    out.columns = ["day", "id", "true_ret"]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out

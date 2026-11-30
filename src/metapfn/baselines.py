"""Benchmark predictors.

Static ("fixed mapping") models - the paper's benchmarks
    ridge, lgbm, rf, mlp : fitted once on the pooled training period
                           (cross-sectionally z-scored target), then frozen.

Naive signals - also in the paper
    prev      : yesterday's return  r_{i,t}           (short-term momentum)
    prev_year : trailing 1-year mean daily return      (long-term momentum)

Extra ablation (not in the paper)
    ridge_local : a ridge regression re-fitted *every day* on yesterday's
                  full cross-section.  It sees exactly the information FinPFN
                  conditions on (the most recent feature-return pairs) but has
                  no meta-learned prior.  If FinPFN does not beat it, the gain
                  comes from "use recent data", not from meta-learning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from .config import BaselineConfig, SplitConfig
from .utils import get_logger

log = get_logger()


def _zscore_by_date(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby("date")[col]
    return (df[col] - g.transform("mean")) / g.transform("std")


def _subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df.sample(n=n, random_state=seed) if len(df) > n else df


def fit_static_models(
    panel: pd.DataFrame, features: list[str], split: SplitConfig, cfg: BaselineConfig, seed: int = 42
) -> dict:
    """Fit the pooled benchmark models on the training period."""
    train = panel[(panel.date >= split.train_start) & (panel.date < split.valid_start)].copy()
    valid = panel[(panel.date >= split.valid_start) & (panel.date < split.test_start)].copy()
    train["y"] = _zscore_by_date(train, "target")
    valid["y"] = _zscore_by_date(valid, "target")
    train, valid = train.dropna(subset=["y"]), valid.dropna(subset=["y"])
    sub = _subsample(train, cfg.max_train_rows, seed)
    X, y = sub[features].to_numpy(np.float32), sub["y"].to_numpy(np.float32)
    Xv, yv = valid[features].to_numpy(np.float32), valid["y"].to_numpy(np.float32)

    models = {}
    if "ridge" in cfg.models:
        log.info("Fitting ridge...")
        models["ridge"] = Ridge(alpha=cfg.ridge_alpha).fit(X, y)
    if "lgbm" in cfg.models:
        log.info("Fitting LightGBM (early stopping on validation)...")
        from lightgbm import LGBMRegressor, early_stopping, log_evaluation  # lazy: see metapfn/__init__.py
        m = LGBMRegressor(
            n_estimators=2000, learning_rate=0.02, num_leaves=31, min_child_samples=500,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=seed, verbose=-1,
            # single thread: deterministic, and avoids a libomp clash with torch on macOS
            n_jobs=1, deterministic=True, force_row_wise=True,
        )
        m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
        models["lgbm"] = m
    if "rf" in cfg.models:
        log.info("Fitting random forest...")
        models["rf"] = RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=200, max_features=0.33,
            max_samples=0.25, n_jobs=-1, random_state=seed,
        ).fit(X, y)
    if "mlp" in cfg.models:
        log.info("Fitting MLP...")
        models["mlp"] = MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, batch_size=1024,
            max_iter=50, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
            random_state=seed,
        ).fit(X, y)
    return models


def predict_static(models: dict, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = test[["date", "id"]].copy()
    X = test[features].to_numpy(np.float32)
    for name, m in models.items():
        out[name] = m.predict(X)
    return out


def local_ridge(panel: pd.DataFrame, features: list[str], test_dates, alpha: float) -> pd.DataFrame:
    """Ridge re-fitted each day on the previous day's cross-section (no meta-learning)."""
    dates = np.sort(panel["date"].unique())
    by_date = {d: g for d, g in panel.groupby("date")}
    rows = []
    for t in test_dates:
        i = np.searchsorted(dates, np.datetime64(t))
        if i == 0:
            continue
        prev, cur = by_date[dates[i - 1]], by_date[dates[i]]
        y = prev["target"].to_numpy()
        y = (y - y.mean()) / y.std()
        m = Ridge(alpha=alpha).fit(prev[features].to_numpy(np.float32), y)
        rows.append(pd.DataFrame({"date": cur["date"].values, "id": cur["id"].values,
                                  "ridge_local": m.predict(cur[features].to_numpy(np.float32))}))
    return pd.concat(rows, ignore_index=True)


def naive_signals(panel: pd.DataFrame) -> pd.DataFrame:
    """prev = r_{i,t} (known at t); prev_year = mean of r_{i,t-251..t}."""
    p = panel[["date", "id", "ret"]].sort_values(["id", "date"]).copy()
    p["prev"] = p["ret"]
    p["prev_year"] = p.groupby("id")["ret"].transform(lambda s: s.rolling(252, min_periods=120).mean())
    return p[["date", "id", "prev", "prev_year"]]


def run_baselines(
    panel: pd.DataFrame, features: list[str], split: SplitConfig, cfg: BaselineConfig, seed: int = 42
) -> pd.DataFrame:
    """All benchmark predictions on the test period, as one long frame."""
    end = split.test_end or "2100-01-01"
    test = panel[(panel.date >= split.test_start) & (panel.date < end)]
    static = [m for m in cfg.models if m in ("ridge", "lgbm", "rf", "mlp")]
    preds = test[["date", "id"]].copy()
    if static:
        models = fit_static_models(panel, features, split, cfg, seed)
        preds = predict_static(models, test, features)
    if "ridge_local" in cfg.models:
        log.info("Running daily local ridge...")
        preds = preds.merge(local_ridge(panel, features, np.sort(test.date.unique()), cfg.local_ridge_alpha),
                            on=["date", "id"], how="left")
    if {"prev", "prev_year"} & set(cfg.models):
        naive = naive_signals(panel)
        keep = ["date", "id"] + [c for c in ("prev", "prev_year") if c in cfg.models]
        preds = preds.merge(naive[keep], on=["date", "id"], how="left")
    return preds

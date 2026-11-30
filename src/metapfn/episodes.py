"""Meta-learning tasks ("episodes") built from the cross-section of stocks.

This module is the heart of the paper's idea.  A conventional return model
learns one fixed mapping ``f: x -> r`` from a pooled training sample.  FinPFN
instead learns a mapping from a *dataset* to a predictor:

    p(r_{i,t+1} | x_{i,t},  D_t),    D_t = {(x_{j,t-1}, r_{j,t})}_{j in S}

where ``D_t`` (the *context*) contains the most recent feature/return pairs of
a group of stocks ``S``.  At every date the model re-reads the current
feature-return relationship from ``D_t`` - no gradient step, no regime label.

Episode layout (``n_past = 1``, ``seq_len = 100`` -> ``k = 50`` stocks)::

    context : x_{S, t-1}  (k x F)   y_{S, t-1}  (k)    <- labels are known
    query   : x_{S, t}    (k x F)   y_{S, t}    (k)    <- labels to predict

Targets are z-scored per date *within the episode*, as in the official code,
so the model learns relative (cross-sectional) returns.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass
class Episode:
    x_ctx: np.ndarray  # (n_past * k, F)
    y_ctx: np.ndarray  # (n_past * k,)
    x_qry: np.ndarray  # (k, F)
    y_qry: np.ndarray  # (k,)  z-scored realised targets (only used for the loss)
    qry_ids: np.ndarray  # (k,) stock identifiers of the query rows
    date: pd.Timestamp


def _zscore(y: np.ndarray) -> np.ndarray:
    sd = y.std(ddof=1) if y.size > 1 else 0.0
    return (y - y.mean()) / sd if sd > 0 else np.zeros_like(y)


class CrossSectionStore:
    """Per-date arrays of the panel for fast episode slicing.

    ``store.ids[d]``, ``store.X[d]``, ``store.y[d]`` hold the stocks, features
    and *raw* targets of the d-th date (sorted by stock id).
    """

    def __init__(self, panel: pd.DataFrame, features: list[str], target: str = "target"):
        panel = panel.sort_values(["date", "id"])
        self.features = list(features)
        self.dates: list[pd.Timestamp] = []
        self.ids: list[np.ndarray] = []
        self.X: list[np.ndarray] = []
        self.y: list[np.ndarray] = []
        for date, g in panel.groupby("date", sort=True):
            self.dates.append(pd.Timestamp(date))
            self.ids.append(g["id"].to_numpy())
            self.X.append(g[self.features].to_numpy(np.float32))
            self.y.append(g[target].to_numpy(np.float32))
        self._date_pos = {d: i for i, d in enumerate(self.dates)}

    def __len__(self) -> int:
        return len(self.dates)

    def index_of(self, date) -> int:
        return self._date_pos[pd.Timestamp(date)]

    def date_indices(self, start=None, end=None) -> np.ndarray:
        """Indices of dates in [start, end)."""
        d = pd.DatetimeIndex(self.dates)
        mask = np.ones(len(d), bool)
        if start is not None:
            mask &= d >= pd.Timestamp(start)
        if end is not None:
            mask &= d < pd.Timestamp(end)
        return np.flatnonzero(mask)

    def common_window(self, t: int, n_past: int):
        """Stocks present on every date of the window [t-n_past, ..., t].

        Returns (ids, rows) where ``rows[j]`` are the positions of ``ids`` in
        date ``t - n_past + j``.
        """
        if t - n_past < 0:
            raise IndexError("not enough history for this window")
        window = range(t - n_past, t + 1)
        common = self.ids[t]
        for d in window:
            common = np.intersect1d(common, self.ids[d], assume_unique=True)
        rows = [np.searchsorted(self.ids[d], common) for d in window]
        return common, rows

    def make_episode(self, t: int, n_past: int, stock_pos: np.ndarray, ids: np.ndarray, rows: list) -> Episode:
        """Build one episode for query date ``t`` from positions in the common set."""
        x_ctx = np.concatenate([self.X[t - n_past + j][rows[j][stock_pos]] for j in range(n_past)])
        y_ctx = np.concatenate([_zscore(self.y[t - n_past + j][rows[j][stock_pos]]) for j in range(n_past)])
        x_qry = self.X[t][rows[n_past][stock_pos]]
        y_qry = _zscore(self.y[t][rows[n_past][stock_pos]])
        return Episode(x_ctx, y_ctx, x_qry, y_qry, ids[stock_pos], self.dates[t])


class EpisodeSampler:
    """Draws episodes for training, validation and out-of-sample prediction."""

    def __init__(self, store: CrossSectionStore, seq_len: int = 100, n_past: int = 1):
        if seq_len // (n_past + 1) < 2:
            raise ValueError("seq_len too small for n_past")
        self.store = store
        self.n_past = n_past
        self.k = seq_len // (n_past + 1)  # stocks per date

    # -------------------------------------------------------------- training
    def random_batch(self, date_pool: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[Episode]:
        """i.i.d. episodes: random query date from ``date_pool``, random stock group."""
        pool = date_pool[date_pool >= self.n_past]
        episodes = []
        for t in rng.choice(pool, size=batch_size, replace=True):
            ids, rows = self.store.common_window(int(t), self.n_past)
            pos = rng.choice(len(ids), size=self.k, replace=len(ids) < self.k)
            episodes.append(self.store.make_episode(int(t), self.n_past, pos, ids, rows))
        return episodes

    # -------------------------------------------------------------- validation
    def fixed_episodes(self, date_pool: np.ndarray, n_dates: int, n_groups: int, seed: int = 0) -> list[Episode]:
        """A deterministic set of episodes (evenly spaced dates, disjoint groups)."""
        rng = np.random.default_rng(seed)
        pool = date_pool[date_pool >= self.n_past]
        chosen = pool[np.linspace(0, len(pool) - 1, min(n_dates, len(pool))).astype(int)]
        episodes = []
        for t in chosen:
            ids, rows = self.store.common_window(int(t), self.n_past)
            perm = rng.permutation(len(ids))
            for g in range(min(n_groups, len(ids) // self.k)):
                episodes.append(self.store.make_episode(int(t), self.n_past, perm[g * self.k : (g + 1) * self.k], ids, rows))
        return episodes

    # -------------------------------------------------------------- prediction
    def partition_date(self, t: int, rng: np.random.Generator) -> list[Episode]:
        """Cover *every* stock of date ``t`` once: random partition into groups
        of ``k``; the last group is padded with randomly re-drawn stocks (their
        duplicate predictions are dropped downstream)."""
        ids, rows = self.store.common_window(t, self.n_past)
        n = len(ids)
        perm = rng.permutation(n)
        n_groups = int(np.ceil(n / self.k))
        pad = n_groups * self.k - n
        if pad:
            extra = rng.choice(perm[: n - (n % self.k)] if n >= self.k else perm, size=pad, replace=n < self.k)
            perm = np.concatenate([perm, extra])
        return [
            self.store.make_episode(t, self.n_past, perm[g * self.k : (g + 1) * self.k], ids, rows)
            for g in range(n_groups)
        ]


def collate(episodes: list[Episode], device: str = "cpu") -> dict[str, torch.Tensor]:
    """Stack episodes into TabPFN's (sequence, batch, feature) layout."""
    def stack(attr):
        arr = np.stack([getattr(e, attr) for e in episodes], axis=1)  # (seq, batch[, F])
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)

    return {
        "x_ctx": stack("x_ctx"),
        "y_ctx": stack("y_ctx"),
        "x_qry": stack("x_qry"),
        "y_qry": stack("y_qry"),
    }

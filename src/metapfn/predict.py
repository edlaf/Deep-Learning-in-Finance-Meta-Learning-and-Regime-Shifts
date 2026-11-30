"""Out-of-sample prediction with an in-context (PFN) model.

For every test date ``t`` the cross-section is randomly partitioned into
groups of ``k`` stocks; each group is predicted from its own context
(the same stocks on ``t-1``).  ``n_repeats`` different partitions are averaged,
which reduces the noise coming from the arbitrary grouping.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .episodes import CrossSectionStore, EpisodeSampler, collate
from .model import FinPFN


@torch.no_grad()
def predict_period(
    model: FinPFN,
    store: CrossSectionStore,
    date_idx: np.ndarray,
    seq_len: int,
    n_past: int,
    device: str,
    n_repeats: int = 3,
    batch_size: int = 64,
    seed: int = 0,
    name: str = "finpfn",
) -> pd.DataFrame:
    """Return a long frame [date, id, <name>, <name>_median, <name>_std]."""
    model.eval()
    sampler = EpisodeSampler(store, seq_len, n_past)
    rng = np.random.default_rng(seed)
    out = []
    for t in tqdm(date_idx[date_idx >= n_past], desc=f"predict {name}", leave=False):
        rows = []
        # all partitions (x n_repeats) of the day go through the model together
        eps = [e for _ in range(n_repeats) for e in sampler.partition_date(int(t), rng)]
        for i in range(0, len(eps), batch_size):
            chunk = eps[i : i + batch_size]
            b = collate(chunk, device)
            pred = {k: v.cpu().numpy() for k, v in model.predict(b["x_ctx"], b["y_ctx"], b["x_qry"]).items()}
            for j, e in enumerate(chunk):
                rows.append(pd.DataFrame({"id": e.qry_ids, name: pred["mean"][:, j],
                                          f"{name}_median": pred["median"][:, j], f"{name}_std": pred["std"][:, j]}))
        day = pd.concat(rows).groupby("id", sort=True).mean()  # average duplicates + repeats
        day.insert(0, "date", store.dates[int(t)])
        out.append(day.reset_index())
    return pd.concat(out, ignore_index=True)[["date", "id", name, f"{name}_median", f"{name}_std"]]

"""The episode construction is where look-ahead bias would hide: test it."""
import numpy as np
import pandas as pd

from metapfn.episodes import CrossSectionStore, EpisodeSampler, collate

FEATS = ["f0", "f1", "f2"]


def test_context_is_strictly_before_query(toy_panel):
    store = CrossSectionStore(toy_panel, FEATS)
    sampler = EpisodeSampler(store, seq_len=100, n_past=1)
    t = 10
    ids, rows = store.common_window(t, 1)
    ep = store.make_episode(t, 1, np.arange(sampler.k), ids, rows)
    prev_day = toy_panel[toy_panel.date == store.dates[t - 1]].set_index("id")
    today = toy_panel[toy_panel.date == store.dates[t]].set_index("id")
    # context features are yesterday's, query features today's - for the same stocks
    np.testing.assert_allclose(ep.x_ctx, prev_day.loc[ep.qry_ids, FEATS].to_numpy(), rtol=1e-6)
    np.testing.assert_allclose(ep.x_qry, today.loc[ep.qry_ids, FEATS].to_numpy(), rtol=1e-6)
    assert ep.date == store.dates[t]


def test_targets_are_zscored_per_date(toy_panel):
    store = CrossSectionStore(toy_panel, FEATS)
    sampler = EpisodeSampler(store, seq_len=100, n_past=1)
    ep = sampler.random_batch(np.arange(len(store)), 1, np.random.default_rng(0))[0]
    for y in (ep.y_ctx, ep.y_qry):
        assert abs(y.mean()) < 1e-5 and abs(y.std(ddof=1) - 1) < 1e-4


def test_multi_day_context_shapes(toy_panel):
    store = CrossSectionStore(toy_panel, FEATS)
    sampler = EpisodeSampler(store, seq_len=120, n_past=3)
    eps = sampler.random_batch(np.arange(len(store)), 4, np.random.default_rng(1))
    b = collate(eps)
    assert b["x_ctx"].shape == (3 * 30, 4, 3)
    assert b["x_qry"].shape == (30, 4, 3)
    assert b["y_ctx"].shape == (90, 4)


def test_partition_covers_every_stock_once(toy_panel):
    store = CrossSectionStore(toy_panel, FEATS)
    sampler = EpisodeSampler(store, seq_len=100, n_past=1)
    t = 5
    ids, _ = store.common_window(t, 1)
    eps = sampler.partition_date(t, np.random.default_rng(0))
    covered = np.concatenate([e.qry_ids for e in eps])
    assert set(covered) == set(ids)
    assert all(len(e.qry_ids) == sampler.k for e in eps)
    # within an episode a stock never appears twice
    assert all(len(set(e.qry_ids)) == len(e.qry_ids) for e in eps)

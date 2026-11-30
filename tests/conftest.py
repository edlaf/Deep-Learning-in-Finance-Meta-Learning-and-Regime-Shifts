import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_panel():
    """Synthetic panel: 30 dates x 120 stocks, 3 features; target depends on feature 0."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=30)
    ids = [f"S{i:03d}" for i in range(120)]
    rows = []
    for d in dates:
        x = rng.standard_normal((len(ids), 3)).astype(np.float32)
        y = 0.5 * x[:, 0] + rng.standard_normal(len(ids))
        keep = rng.random(len(ids)) > 0.05  # a few missing stocks each day
        for i in np.flatnonzero(keep):
            rows.append((d, ids[i], float(y[i]), float(y[i]), *x[i]))
    return pd.DataFrame(rows, columns=["date", "id", "ret", "target", "f0", "f1", "f2"])

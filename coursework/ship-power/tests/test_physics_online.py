import numpy as np
import pandas as pd
import pytest
from scipy.optimize import lsq_linear

from ship_power.sequential import stats, stream


@pytest.mark.parametrize("bounds", [(0, 10), (-3, 0), (0, 0)])
def test_constrained_stream(bounds):
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-30", periods=240, freq="h", tz="UTC")
    x = rng.normal(size=(len(idx), 4))
    x[:, 1] += x[:, 0]
    y = np.column_stack([-2 * x[:, 0] + x[:, 1], 2 * x[:, 0] - x[:, 2]])
    d = pd.DataFrame(np.exp(y), columns=["power", "fuel"], index=idx)
    d["week"] = idx.isocalendar().week.astype(int)
    pred = stream(d, 1, 3, [4], features=x, slope_bounds=bounds)
    use = np.arange(0, len(d) - 4, 5)
    w = 2 ** ((use - use[-1]) / 72)
    w /= w.mean()
    mx = np.average(x[use], axis=0, weights=w)
    my = np.average(y[use], axis=0, weights=w)
    z = x[use] - mx
    scale = np.sqrt(np.average(z**2, axis=0, weights=w))
    mat = np.vstack([z * np.sqrt(w[:, None]), 2 * np.diag(scale)])
    for j in range(2):
        rhs = np.r_[(y[use, j] - my[j]) * np.sqrt(w), np.zeros(4)]
        if bounds == (0, 0):
            coef = np.r_[0, np.linalg.lstsq(mat[:, 1:], rhs, rcond=None)[0]]
        else:
            coef = lsq_linear(
                mat, rhs, bounds=([bounds[0]] + [-np.inf] * 3, [bounds[1]] + [np.inf] * 3)
            ).x
        np.testing.assert_allclose(np.log(pred[-1, 0, j]), my[j] + (x[-1] - mx) @ coef, atol=1e-8)


def test_interval_score():
    r = stats(np.array([0, 2, 4]), np.ones(3), np.full(3, 3), 0.9)
    assert r["coverage"] == pytest.approx(100 / 3)
    assert r["interval_score"] == pytest.approx(2 + 40 / 3)

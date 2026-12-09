import numpy as np
import pandas as pd
import pytest

from battery_capacity.model import (
    block_groups,
    coefficients,
    make_model,
    metrics,
    select,
    temporal_split,
)


def toy(n=40):
    rows = [{"battery": b, "cycle": c} for b in ("A", "B", "C") for c in range(1, n + 1)]
    return pd.DataFrame(rows)


def test_temporal_split_no_leak():
    tr, late, other = temporal_split(toy(), ["A", "B"], "C", 0.6)
    assert set(tr["battery"]) == {"A", "B"} and set(other["battery"]) == {"C"}
    for b in ("A", "B"):
        assert tr.loc[tr.battery == b, "cycle"].max() < late.loc[late.battery == b, "cycle"].min()
    assert len(tr) + len(late) + len(other) == len(toy())


def test_block_groups_keep_neighbours():
    g = block_groups(toy(), 10)
    assert g[0] == g[9] != g[10]
    assert len(set(g)) == 3 * 4


def test_ols_recovers_linear_law():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = 1.5 + 2.0 * X[:, 0] - 0.5 * X[:, 1]
    m = make_model("ols").fit(X, y)
    assert metrics(y, m.predict(X))["RMSE"] < 1e-10
    sd = X.std(axis=0)
    c = coefficients(m, ["a", "b"])
    assert c["a"] == pytest.approx(2.0 * sd[0]) and c["b"] == pytest.approx(-0.5 * sd[1])


def test_scaling_inside_pipeline():
    """Стандартизация внутри Pipeline: сдвиг и масштаб признака не меняют прогноз OLS."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 1))
    y = 3.0 * X[:, 0]
    p1 = make_model("ridge", alpha=1.0).fit(X, y).predict(X)
    p2 = make_model("ridge", alpha=1.0).fit(1000 * X + 5, y).predict(1000 * X + 5)
    assert np.allclose(p1, p2)


def test_select_prefers_true_degree():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, size=(120, 1))
    y = 1.0 + X[:, 0] ** 2 + 0.01 * rng.normal(size=120)
    groups = np.repeat(np.arange(12), 10)
    best, curve = select("ols", X, y, groups, 4, [1, 2], [None])
    assert best["degree"] == 2 and len(curve) == 2


def test_metrics_perfect_and_constant():
    y = np.array([1.0, 2.0, 3.0])
    assert metrics(y, y) == {"MAE": 0.0, "RMSE": 0.0, "R2": 1.0}
    assert metrics(y, np.full(3, 2.0))["R2"] == pytest.approx(0.0)

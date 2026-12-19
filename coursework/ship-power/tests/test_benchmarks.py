import numpy as np
import optuna
import pandas as pd
import pytest

from ship_power import mixtures, nested, sequential
from ship_power.weather_only import START


def test_matrix_excludes_measurements():
    d = pd.DataFrame(10.0, index=range(3), columns=nested.FEATURES)
    a = nested.matrix(d)
    d[["power", "torque", "fuel", "me_rpm", "shaft_rpm"]] = -123
    np.testing.assert_array_equal(nested.matrix(d), a)


@pytest.mark.parametrize("name", nested.MODELS)
def test_candidate(name):
    x = np.random.default_rng(42).normal(size=(320, 9))
    y = np.exp(7 + 0.2 * x[:, 0])
    trial = optuna.trial.FixedTrial(
        {
            "width": 16,
            "alpha": 0.01 if name != "ridge" else 10,
            "l1": 0.4,
            "rate": 0.04,
            "depth": 3,
            "reg": 1.0,
            "steps": 60,
            "max_depth": 5,
            "n_estimators": 48,
            "max_features": 0.8,
            "min_samples_leaf": 8,
            "min_samples_split": 6,
            "bootstrap": True,
        }
    )
    p = nested.fit(name, nested.params(name, trial), x, y).predict(x[:3])
    assert np.isfinite(p).all() and p.shape == (3,)


def test_outer_boundary_before_gap():
    ix = pd.date_range(START, periods=18 * 7 * 24, freq="h")
    d = pd.DataFrame({"week": (ix - START).days // 7 + 1}, index=ix)
    a, b = nested.split(d[~d.week.isin([14, 15])], 13, 26)
    assert a.index.max() < START + pd.Timedelta(weeks=13, hours=-3)
    assert b.week.min() == 16


def test_unavailable_regime():
    d = pd.DataFrame({"stw": 10.0}, index=pd.date_range(START, periods=1500, freq="min"))
    original = sequential.regimes(d)
    d.iloc[-1, 0] = 20.0
    np.testing.assert_array_equal(original[:-1], sequential.regimes(d)[:-1])
    assert original[-1] != sequential.regimes(d)[-1]


def test_contiguous_episodes():
    idx = START + pd.to_timedelta([0, 1, 5, 6, 7, 8], unit="min")
    err = pd.Series([-0.11, -0.12, -0.2, 0, -0.2, -0.25], index=idx)
    assert list(mixtures.runs(err)) == [2, 1, 2]

import numpy as np
import pandas as pd
import pytest

from ship_power.trials import (
    BARE,
    DAY,
    FEATURES,
    GEOM,
    PSV,
    START,
    bank,
    curve,
    friction,
    sea_curves,
    solve,
)


@pytest.mark.parametrize("table", [PSV, BARE])
def test_projection_and_support(table):
    speeds = np.array([9.0, 12.0, 13.0, 13.0, 13.0, 16.0, 17.0])
    depths = np.array([6.4, 6.4, 6.4, 6.65, 6.9, 6.4, 6.4])
    p, ok = curve(speeds, depths, table, GEOM[:, 0])
    assert ok.tolist() == [False, True, True, True, True, True, False]
    assert p[0] / p[1] == pytest.approx((9 / 12) ** 3)
    assert p[6] / p[5] == pytest.approx((17 / 16) ** 3)
    assert p[3] == pytest.approx((p[2] + p[4]) / 2)


def test_sea_axis():
    v = np.array([11 + 7 * (218 - 81.5) / (758.8 - 81.5)])
    p, _ = curve(v, np.array([12.2]), sea_curves(), np.array([6.4, 12.2]))
    assert p[0] == pytest.approx(3834.9, abs=0.1)


def test_ittc_units():
    v = 13 * 1852 / 3600
    f, w = friction(13, 12.2, 20)
    expected = 1025 / 2 * 11044 * v**3 / 1000
    assert f == pytest.approx(expected * 0.075 / (np.log10(v * 220.7 / 1.05e-6) - 2) ** 2)
    assert w == pytest.approx(expected * v**2 / (9.81 * 220.7))
    with pytest.raises(ValueError):
        friction(0, 12.2, 20)


@pytest.mark.parametrize("mode", ["plain", "mean", "week", "robust"])
def test_penalty(mode):
    rng = np.random.default_rng(42)
    a = rng.random((60, 3))
    y = rng.random(60)
    weeks = np.repeat([1, 2, 3], 20)
    pred = solve(a, y, weeks, mode)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    if mode in ("mean", "week"):

        def loss(beta):
            e = a @ beta - y
            m = e.mean() if mode == "mean" else e.reshape(3, 20).mean(axis=1)
            return np.mean(e**2) + 4 * np.mean(m**2)

        assert loss(pred) <= loss(solve(a, y, weeks, "plain")) + 1e-10


def test_journal_cutoff_and_weather_only():
    days = pd.date_range(START, periods=10)
    d = pd.DataFrame(1.0, index=days, columns=FEATURES)
    d["stw"] = 13
    j = pd.DataFrame(7.0, index=days, columns=["draft", "disp", "Fwd Draft", "Aft Draft"])
    ref = bank(d, j)
    j.loc[START + 2 * DAY :, "draft"] = 11.0
    check = bank(d, j)
    pd.testing.assert_frame_equal(ref.iloc[:5], check.iloc[:5])
    assert ref.jtank.iloc[5] != check.jtank.iloc[5]
    pd.testing.assert_frame_equal(ref.filter(regex="^w"), check.filter(regex="^w"))
    with pytest.raises(AssertionError):
        bank(d, j, delay=1)

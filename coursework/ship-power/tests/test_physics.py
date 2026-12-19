import numpy as np
import pandas as pd
import pytest

from ship_power.physics import (
    COLS,
    DAY,
    START,
    daily_frame,
    delayed_draft,
    forward_power,
    fuel_predictions,
    physical,
    similarity,
    with_draft,
)


def test_dimensionless():
    f, r = similarity(3600 / 1852, 1e-6)
    assert f == pytest.approx(1 / np.sqrt(9.81 * 217))
    assert r == pytest.approx(217e6)


def test_no_future_draft():
    j = pd.DataFrame({"draft": [8, 11]}, index=[START, START + DAY])
    idx = pd.DatetimeIndex([START + DAY * i for i in [2, 3, 4, 5]])
    np.testing.assert_allclose(delayed_draft(j, idx), [np.nan, 8, 11, np.nan])


def test_delayed_load():
    i = pd.date_range(START, periods=9)
    j = pd.DataFrame({"draft": np.arange(9)}, index=i)
    x = pd.DataFrame({"cube": 2}, index=i)
    z = with_draft(x, j)
    j.loc[i[6] :, "draft"] = 999
    pd.testing.assert_frame_equal(z, with_draft(x, j))


def test_guard():
    i = pd.date_range(START, periods=10, freq="h")
    with pytest.raises(AssertionError):
        physical(pd.DataFrame({"cube": 2}, index=i), pd.Series(1, index=i[:8]), i[8:])


def test_crossfit():
    i = pd.date_range(START, periods=364 * 4, freq="6h")
    d = pd.DataFrame(
        {"power": np.arange(len(i)) + 100.0, "steady": True, "week": (i - START).days // 7 + 1},
        index=i,
    )
    x = pd.DataFrame({"cube": np.ones(len(i))}, index=i)
    p = forward_power(d, x)
    for start, stop in [(2, 6), (6, 10), (10, 13), (13, 26), (26, 39), (39, 52)]:
        check = d.copy()
        check.loc[START + DAY * 7 * start - pd.Timedelta(hours=3) :, "power"] = 1e7
        end = START + DAY * 7 * stop
        pd.testing.assert_series_equal(
            p[p.index < end], forward_power(check, x).loc[: end - pd.Timedelta("1ns")]
        )


@pytest.mark.parametrize("h", [0, 12, 24])
def test_journal_isolation(h):
    i = pd.date_range(START, periods=364)
    a = pd.DataFrame(
        np.random.default_rng(42).normal(size=(364, 10)),
        columns=COLS + ["p_hat", "logfuel", "measured"],
        index=i,
    )
    a["week"] = (i - START).days // 7 + 1
    cols = ["weather", "combined", "power"]
    ref = fuel_predictions(a, h)[cols]
    for end in (13, 26, 39):
        poison = a.copy()
        poison["measured"] = 999
        poison.loc[START + DAY * 7 * end - pd.Timedelta(hours=48 + h) :, "logfuel"] = 1e8
        mask = a.week.reindex(ref.index)
        pd.testing.assert_frame_equal(
            ref[mask <= end + 13], fuel_predictions(poison, h)[cols][mask <= end + 13]
        )


def test_daily_availability():
    i = pd.date_range(START, periods=1440, freq="min")
    d = pd.DataFrame(1.0, index=i, columns=COLS + ["power"])
    j = pd.DataFrame({"logfuel": [42.0]}, index=[START])
    p = pd.Series(2.0, index=i)
    assert daily_frame(d, p, j, 24).p_hat.iloc[0] == 2
    assert daily_frame(d, p.iloc[1:], j, 24).empty

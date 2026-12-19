import numpy as np
import pandas as pd
import pytest

from ship_power.sequential import naive, solve
from ship_power.weather_only import split


def test_delay():
    idx = pd.date_range("2024-01-01", periods=361, freq="min", tz="UTC")
    d = pd.DataFrame({"power": np.arange(361, dtype=float), "steady": True, "stw": 11.0}, index=idx)
    d.loc[idx[179], "steady"] = False
    a = naive(d, idx[-1:], "power")
    assert a["last"].item() == 178
    assert a.mean60.item() == pytest.approx(148.5)
    d.loc[idx[180] :, "power"] = 1000000.0
    pd.testing.assert_frame_equal(a, naive(d, idx[-1:], "power"))


def test_separated_windows():
    idx = pd.date_range("2024-01-01", periods=24 * 7 * 15, freq="h", tz="UTC")
    d = pd.DataFrame({"week": idx.isocalendar().week}, index=idx)
    fit, rank, test = split(d, 13, 26)
    for left, right in [(fit, rank), (rank, test)]:
        assert idx[left].max() + pd.Timedelta(hours=3) < idx[right].min()
        assert set(d.week[left]).isdisjoint(d.week[right])


@pytest.mark.parametrize("bound", [3, 4, 5, np.inf])
def test_slope(bound):
    lhs = np.array([[2.0, 0.25], [0.25, 1.0]])
    rhs = np.array([[10.0, 0.0], [1.0, 1.0]])
    b = solve(lhs, rhs, (0, bound))
    assert 0 <= b[0, 0] + 3 <= bound
    assert (lhs @ b)[1, 0] == pytest.approx(1)
    np.testing.assert_allclose(b[:, 1], np.linalg.solve(lhs, rhs)[:, 1])

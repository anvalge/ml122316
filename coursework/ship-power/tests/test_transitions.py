import numpy as np
import pandas as pd
import pytest

from ship_power.sequential import age_groups, quantiles, regimes


def test_time_after_gap():
    idx = pd.to_datetime(
        ["2024-01-01 01:00", "2024-01-01 07:00", "2024-01-01 10:00", "2024-01-01 11:00"]
    )
    assert age_groups(idx).tolist() == ["24+", "0-3", "3-12", "3-12"]


def test_jump_uses_past():
    idx = pd.date_range("2024-01-01", periods=1801, freq="min")
    d = pd.DataFrame({"stw": 10.0}, index=idx)
    d.iloc[-181:] = 11.5
    assert regimes(d)[-1] == "jump"
    d.iloc[-1] = 10
    assert regimes(d)[-1] == "stable"


@pytest.mark.parametrize("conditional", [True, False])
def test_future_errors_excluded(conditional):
    idx = pd.date_range("2024-01-01", periods=11001, freq="min")
    e = np.ones(len(idx))
    cut = idx[-1].floor("h") - pd.Timedelta(hours=3)
    e[idx >= cut] = 999
    r = quantiles(e, idx, np.arange(len(e)) % 2, idx[-1:], np.array([0.9, 0.95]), conditional)
    np.testing.assert_array_equal(r, [[1.0, 1.0]])

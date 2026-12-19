import numpy as np
import pandas as pd

from ship_power.nested import FEATURES as HYDRO
from ship_power.nested import folds, split
from ship_power.reference import empirical_q, match, prior


def test_nested_cutoffs():
    idx = pd.date_range("2024-01-01", periods=52 * 7 * 4, freq="6h", tz="UTC")
    d = pd.DataFrame({"week": idx.isocalendar().week}, index=idx)
    d = d[~d.week.isin([20, 25, 26, 27, 36, 40, 41])]
    for end, stop in [(13, 26), (26, 39), (39, 53)]:
        a, b = split(d, end, stop)
        for u, v in folds(d, end):
            assert u.week.max() < v.week.min() <= v.week.max() <= a.week.max() < b.week.min()
            assert u.index.max() + pd.Timedelta(hours=3) < v.index.min()


def test_no_extrapolation():
    d = pd.DataFrame(
        {"aft": [7.8] * 4, "bow": [5.0, 5.0, 5.0, 8.0], "stw": [11.9, 12.25, 16.01, 12.0]}
    )
    matched = match(
        d, {"sample": ((5.0, 7.8), 12.0, [3059, 3525, 4000, 4500, 5000, 5500, 6000, 6500, 7000])}
    )
    assert matched.pdt.notna().tolist() == [False, True, False, False]
    assert matched.pdt.iloc[1] == (3059 + 3525) / 2


def test_purge_and_covariates():
    start = pd.Timestamp("2024-04-01", tz="UTC")
    d = pd.DataFrame(index=pd.date_range(start - pd.Timedelta(hours=4), periods=6, freq="h"))
    assert len(prior(d, start)) == 1
    assert not {"shaft_rpm", "power", "fuel", "logfuel", "torque", "thrust"}.intersection(HYDRO)


def test_calibration_rank():
    assert empirical_q(np.arange(1, 21), 0.9) == 19

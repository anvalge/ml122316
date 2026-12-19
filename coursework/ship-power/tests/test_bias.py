import numpy as np
import pandas as pd

from ship_power.bias import DAY, GAP, START, past_error


def test_delay_and_left_endpoint():
    t = START + 10 * DAY
    edge = t - GAP
    minute = pd.Timedelta(minutes=1)
    idx = [edge - 7 * DAY - minute, edge - 7 * DAY, edge - minute, edge, t]
    err = pd.Series([999, 2, 4, 999, 999], index=idx)
    assert past_error(err, pd.DatetimeIndex([t]), 7)[0] == 3


def test_no_error_after_gap():
    err = pd.Series([1.0, 2.0], index=[START, START + DAY])
    times = pd.DatetimeIndex([START, START + 10 * DAY])
    np.testing.assert_array_equal(past_error(err, times, 7), [0, 0])


def test_future_errors_do_not_affect_prediction():
    idx = pd.date_range(START, periods=440, freq="h")
    err = pd.Series(np.arange(len(idx)), index=idx)
    times = idx[:300]
    ref = past_error(err, times, 7)
    err.loc[times[-1] - GAP :] = 100000
    np.testing.assert_array_equal(ref, past_error(err, times, 7))

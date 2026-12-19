import numpy as np
import pandas as pd
import pytest

from ship_power.weather_only import FEATURES, START, design, run


def sample():
    idx = pd.date_range(START, periods=52 * 7 * 4, freq="6h")
    d = pd.DataFrame(
        np.random.default_rng(42).uniform(1, 10, (len(idx), len(FEATURES))),
        index=idx,
        columns=FEATURES,
    )
    return d.assign(week=(idx - START).days // 7 + 1, steady=True, power=2 * d.stw**3)


def test_feature_allowlist():
    with pytest.raises(AssertionError):
        design(sample())


def test_rolling_time():
    x = sample()[FEATURES].iloc[:4].copy()
    x.index = START + pd.to_timedelta([0, 14, 15, 16], unit="min")
    x.stw = [1.0, 2.0, 4.0, 100.0]
    assert design(x)["phys15"].cube.iloc[2] == 27


def test_block_poison():
    d = sample()
    ref, _ = run(d)
    for end, stop in [(13, 26), (26, 39), (39, 53)]:
        a = d.copy()
        a.loc[a.week > end, "power"] = -100
        got, _ = run(a)
        idx = d.index[d.week.between(end + 1, stop)]
        pd.testing.assert_frame_equal(got["blocks"].loc[idx], ref["blocks"].loc[idx])
        pd.testing.assert_frame_equal(got["frozen"], ref["frozen"])

import numpy as np
import pandas as pd
import pytest

from ship_power.data import WEATHER, eligible
from ship_power.sequential import predict, reservoir


def fixture_data():
    idx = pd.date_range("2024-01-01", periods=24 * 45, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    d = pd.DataFrame(rng.uniform(1, 2, (len(idx), len(WEATHER))), index=idx, columns=WEATHER)
    d["week"] = idx.isocalendar().week.astype(int)
    d["stw"] += 9
    d["power"] = rng.uniform(2000, 5000, len(d))
    d["fuel"] = rng.uniform(500, 1000, len(d))
    d["steady"] = True
    d["turn_rate"] = 1.0
    return d


@pytest.mark.parametrize("clock", ["week", "hour"])
def test_outcome_and_future_poisoning(clock):
    d = fixture_data()
    date = pd.Timestamp("2024-02-13 12:00", tz="UTC")
    boundary = date if clock == "hour" else date.normalize() - pd.Timedelta(days=date.day_of_week)
    cut = boundary - pd.Timedelta(hours=3)
    v = d.copy()
    v.loc[cut:, "steady"] = False
    v.loc[cut:, ["power", "fuel"]] = np.nan
    assert eligible(v).equals(eligible(d))
    v.loc[v.index > date, "wind_head"] += 1000
    n = ((d.week >= 6) & (d.index <= date)).sum()
    a, b = [predict(g, reservoir(g, 1), "esn1", clock, 3, 100)[:n] for g in [d, v]]
    np.testing.assert_allclose(a, b, rtol=1e-10)

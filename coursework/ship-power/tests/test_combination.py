import numpy as np
import pandas as pd
import pytest

from ship_power.mixtures import MODES, expert, history, inputs, weight


@pytest.mark.parametrize("kind", MODES)
def test_unavailable_outcomes_and_future_conditions(kind):
    idx = pd.date_range("2024-01-30", periods=24 * 60 * 8, freq="min", tz="UTC")
    rng = np.random.default_rng(12)
    d = pd.DataFrame(
        {
            "stw": rng.uniform(8, 14, len(idx)),
            "wind_head": rng.normal(size=len(idx)),
            "wind_cross": rng.uniform(0, 5, len(idx)),
            "wave_h_mb": rng.uniform(0, 2, len(idx)),
            "power": rng.uniform(1000, 4000, len(idx)),
            "fuel": rng.uniform(100, 1100, len(idx)),
            "steady": True,
            "week": idx.isocalendar().week.astype(int),
        },
        index=idx,
    )
    dt = pd.Timestamp("2024-02-05 13:15", tz="UTC")
    cut = dt.floor("h") - pd.Timedelta(hours=3)
    v = d.copy()
    v.loc[cut:, ["power", "fuel"]] = np.nan
    v.loc[cut:, "steady"] = False
    v.loc[v.index > dt, ["stw", "wind_head", "wave_h_mb"]] = 55.0
    pd.testing.assert_frame_equal(
        history(d, idx[idx <= dt][-30:]), history(v, idx[idx <= dt][-30:])
    )
    a, b = [expert(g, kind, g.steady).loc[:dt] for g in (d, v)]
    np.testing.assert_allclose(a, b, rtol=1e-10)


def test_mixing_and_missing_lags():
    z = np.array([0.0, 0.5, 1.0])
    np.testing.assert_array_equal(weight(z, "hard", 0.5), [0, 1, 1])
    np.testing.assert_allclose(weight(z, "smooth", 0.5), [0, 0.5, 0.8])
    idx = pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00", "2024-01-01 04:00"])
    d = pd.DataFrame(
        {"stw": [8.0, 10.0, 11.0], "wind_head": 1.0, "wind_cross": 2.0, "wave_h_mb": 1.0}, index=idx
    )
    a = inputs(d, True)
    assert a[1, 4] == 2 and a[2, 7] == 1 and a[2, 8] == 3

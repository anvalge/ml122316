import numpy as np
import pandas as pd

from ship_power import model as M


def test_power_law_recovers_cube():
    rng = np.random.default_rng(0)
    v = rng.uniform(8, 14, 500)
    p = 3.0 * v**3 * np.exp(rng.normal(0, 0.01, 500))
    m = M.PowerLaw().fit(v[:, None], p)
    assert abs(m.n_ - 3) < 0.05
    cube = M.PowerLaw(fixed_n=3.0).fit(v[:, None], p)
    assert np.allclose(cube.predict(v[:, None]), p, rtol=0.05)


def test_metrics_perfect():
    y = np.array([1.0, 2.0, 3.0])
    r = M.metrics(y, y)
    assert r["mae"] == 0 and r["rmse"] == 0 and r["r2"] == 1


def test_long_stops_and_periods():
    idx = pd.date_range("2024-01-01", "2024-01-31 23:59", freq="1h", tz="UTC")
    sog = np.full(len(idx), 12.0)
    idle = (idx >= "2024-01-10") & (idx < "2024-01-20")
    sog[idle] = 0.0
    m = pd.DataFrame({"sog": sog}, index=idx)
    stops = M.long_stops(m, min_days=7)
    assert len(stops) == 1
    assert stops[0][0] == pd.Timestamp("2024-01-10", tz="UTC")
    h = M.add_hull_state(m, stops)
    assert h["period"].iloc[0] == 0 and h["period"].iloc[-1] == 1
    assert h["days_since_stop"].iloc[-1] < 12


def test_true_head_wind_is_zero_in_calm():
    m = pd.DataFrame(
        {
            "wind_rel": [12.0],
            "wind_rel_dir": [0.0],
            "stw": [12.0],
            "sog": [12.0],
            "wave_dir": [0.0],
            "heading": [0.0],
        }
    )
    f = M.add_features(m)
    assert abs(f["wind_head"].iloc[0]) < 1e-9


def test_unknown_days_cannot_make_a_stop():
    idx = pd.date_range("2024-01-01", periods=24 * 10, freq="h", tz="UTC")
    m = pd.DataFrame({"sog": 0.0}, index=idx)
    m.iloc[96:144] = np.nan
    assert not M.long_stops(m, min_days=7, max_gap_days=4)


def test_real_observation_after_gap():
    from ship_power.reference import _interp

    idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    result = _interp(pd.Series([1.0, 2.0], index=idx[[0, 5]]), idx)
    assert result.iloc[1:5].isna().all()
    assert result.iloc[-1] == 2.0

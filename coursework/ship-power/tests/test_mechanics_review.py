import numpy as np
import pandas as pd

from ship_power.sequential import regime_labels, slopes


def test_within_week_exponent():
    v = np.array([7, 9, 10, 11, 13, 14], float)
    g = pd.DataFrame({"stw": v, "week": [1] * 3 + [2] * 3, "power": v**2 * np.repeat([1, 4], 3)})
    r = slopes(g)
    assert np.isclose(r["within"], 2) and r["pooled"] > 2


def test_reference_excludes_unavailable_history():
    idx = pd.date_range("2024-01-01", periods=361, freq="min", tz="UTC")
    d = pd.DataFrame({"stw": 10.0, "wind_head": 0.0, "wave_h_mb": 1.0, "steady": True}, index=idx)
    d.loc[idx[180] :, "stw"] = 11.5
    assert regime_labels(d, idx[-1:])["speed"][0] == "up"
    d.loc[idx[-1], "stw"] = 8.5
    assert regime_labels(d, idx[-1:])["speed"][0] == "down"

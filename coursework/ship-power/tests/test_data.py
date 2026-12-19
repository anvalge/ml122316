import numpy as np
import pandas as pd

from ship_power import reference as D


def test_to_minutes_mean_and_circular():
    t = pd.date_range("2024-01-01", periods=8, freq="15s", tz="UTC")
    df = pd.DataFrame(index=t, columns=list(D.COLUMNS.values()), dtype="float32")
    df = df.drop(columns=D.DROP)
    df["power"] = [1, 2, 3, 4, 5, 6, 7, 8]
    df["me_rpm"] = 80.0
    df["heading"] = [359, 1, 359, 1, 10, 10, 10, 10]
    df.loc[t[0], D.HOURLY] = 1.0
    m = D.to_minutes(df)
    assert len(m) == 2
    assert m["power"].tolist() == [2.5, 6.5]
    # среднее 359° и 1° должно быть около 0°, а не 180°
    h = m["heading"].iloc[0]
    assert min(h, 360 - h) < 1e-3
    assert m["n_obs"].tolist() == [4, 4]


def test_interp_does_not_bridge_long_gaps():
    idx = pd.date_range("2024-01-01", periods=10 * 60, freq="1min", tz="UTC")
    s = pd.Series([0.0, 1.0, 5.0], index=idx[[0, 60, 540]])
    out = D._interp(s, idx, max_gap="3h")
    assert np.isclose(out.iloc[30], 0.5)
    assert np.isnan(out.iloc[300])

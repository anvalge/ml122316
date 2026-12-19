import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ship_power.adaptive import COMPONENTS, combine, fit, kalman, ridge


def test_poison_predictions():
    idx = pd.date_range("2024-01-21", periods=60 * 24 * 17, freq="min", tz="UTC")
    rng = np.random.default_rng(42)
    a = pd.DataFrame(index=idx)
    for name in ["wind_head", "wind_cross", "wave_h_mb", "stw", "power", "fuel"]:
        a[name] = rng.uniform(6, 14, len(idx))
    a["week"] = idx.isocalendar().week.astype(int)
    a["steady"] = True
    date = pd.Timestamp("2024-02-06 09:14", tz="UTC")
    cut = date.floor("h") - pd.Timedelta(hours=3)
    b = a.copy()
    b.loc[cut:, ["power", "fuel"]] = np.nan
    b.loc[cut:, "steady"] = False
    b.loc[b.index > date, ["wind_head", "wind_cross", "wave_h_mb", "stw"]] = 1000.0
    pd.testing.assert_frame_equal(fit(a).loc[:date], fit(b).loc[:date], rtol=1e-10, atol=1e-10)


def test_poison_weights():
    idx = pd.date_range("2024-03-01", periods=1500, freq="min", tz="UTC")
    a = pd.DataFrame(
        np.random.default_rng(1).normal(size=(len(idx), 5)), index=idx, columns=COMPONENTS
    )
    y = pd.Series(np.arange(len(a)), index=idx)
    end = idx[-1].floor("h") - pd.Timedelta(hours=3)
    pd.testing.assert_frame_equal(combine(a, y), combine(a, y.where(idx < end)))


def test_solver():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 8))
    y = rng.normal(size=(500, 3))
    w = rng.uniform(0.1, 2, len(x))
    z = x[:20]
    actual = ridge(x, y, w, z, 100)
    s = StandardScaler().fit(x, sample_weight=w)
    model = Ridge(alpha=100).fit(s.transform(x), y, sample_weight=w / w.mean())
    np.testing.assert_allclose(actual, model.predict(s.transform(z)), atol=1e-12)


def test_kalman_prefix():
    idx = pd.date_range("2024-02-01", periods=30, freq="h")
    y = np.arange(60).reshape(-1, 2)
    np.testing.assert_allclose(kalman(y, idx, 0.01)[:20], kalman(y[:20], idx[:20], 0.01))

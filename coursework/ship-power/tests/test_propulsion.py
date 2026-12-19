import numpy as np
import pandas as pd
import pytest

from ship_power.propulsion import MODELS, START, dynamics, forecast, infer


def test_load_switches_ignore_gaps_and_midnight():
    ix = pd.to_datetime(
        [
            "2024-01-01 23:57",
            "2024-01-01 23:58",
            "2024-01-02 00:00",
            "2024-01-02 00:01",
            "2024-01-02 00:04",
        ],
        utc=True,
    )
    p = pd.Series([2000, 8000, 3000, 3100, 7500], index=ix)
    a = dynamics(p, ix.normalize())
    np.testing.assert_allclose(a["switch"], [1, 0])
    np.testing.assert_allclose(a.low, [0.5, 2 / 3])
    assert a.square.iloc[0] == 12 * (2000**2 + 8000**2)


def sample():
    ix = pd.date_range(START, periods=181)
    a = pd.DataFrame(index=ix)
    for k in sorted({c for v in MODELS.values() for c in v}):
        a[k] = np.linspace(3000, 6000, len(ix))
    a["week"] = (ix - START).days // 7 + 1
    a["logfuel"] = a.p_hat * 0.004
    return a


def test_power_laws():
    a = sample()
    p = infer(a.iloc[:80], a.iloc[80:].drop(columns="logfuel"))
    for name in ("prop", "linear", "quadratic", "law"):
        np.testing.assert_allclose(p[name], a.logfuel.iloc[80:])


@pytest.mark.parametrize("hour", [0, 12, 24])
def test_unavailable_reports(hour):
    a = sample()
    expected = forecast(a, hour, [(13, 26)])
    delayed = a.index + pd.Timedelta(hours=hour + 48) >= START + pd.Timedelta(weeks=13)
    a.loc[delayed, "logfuel"] = 1e8
    a["measured"] = a.logfuel
    pd.testing.assert_frame_equal(expected, forecast(a, hour, [(13, 26)]))
    assert expected.train_n.eq((~delayed).sum()).all()

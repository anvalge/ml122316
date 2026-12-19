import numpy as np
import pandas as pd
import pytest

from ship_power import data, diagnostics, fuel
from ship_power.common import FEATURES
from ship_power.weather_only import START, compare, labels


def test_delay():
    bound = START + pd.Timedelta(days=1)
    ix = pd.date_range(bound - pd.Timedelta(hours=4), periods=241, freq="min")
    d = pd.DataFrame({"power": 1.0, "steady": True}, index=ix)
    assert labels(d, bound).index.max() == ix[55]


def test_sensor_poison():
    idx = pd.date_range(START, periods=601, freq="min")
    v = pd.Series(10.0, index=idx[360:])
    p = pd.Series(1000.0, index=idx)
    old = diagnostics.gates(v, p)
    p.loc[START + pd.Timedelta(hours=7) :] = 0
    pd.testing.assert_frame_equal(old, diagnostics.gates(v, p))
    assert old.past_sensor.all()


def test_mask():
    x = pd.DataFrame(1.0, columns=data.WEATHER, index=range(3))
    x["stw"] = [6, 5, 10]
    x["turn_rate"] = [5, 0, -6]
    x["power"] = np.nan
    assert data.eligible(x).tolist() == [True, False, False]
    x.loc[0, "sst"] = np.nan
    assert not data.eligible(x).any()


def test_features():
    assert not set(FEATURES).intersection(
        ["power", "fuel", "torque", "me_rpm", "shaft_rpm", "steady"]
    )
    assert len(FEATURES) == 9


def test_metrics():
    y = pd.Series([1.0, 3.0])
    m = fuel.metrics(y, y + 1)
    assert m["wape"] == 50 and m["bias"] == 1 and m["rmse"] == 1


def test_pairs():
    y = pd.Series(np.arange(39, dtype=float))
    r = compare(y, y + 1, y + 2, pd.Series(range(14, 53)))
    assert r["lo"] == r["hi"] == r["delta"] == -1 and r["wins"] == 39


def test_missing_or_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/default.toml").write_text(
        '[data]\nraw_file="raw.csv"\nsha256="wrong"\n[noon]\n'
    )
    with pytest.raises(FileNotFoundError):
        data.check_inputs()
    (tmp_path / "raw.csv").write_text("test")
    with pytest.raises(ValueError, match="SHA256"):
        data.check_inputs()

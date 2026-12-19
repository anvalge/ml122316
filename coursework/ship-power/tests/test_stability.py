import numpy as np
import pandas as pd
import pytest

from ship_power.stability import (
    DAY,
    FEATURES,
    START,
    calibrate,
    features,
    fit_block,
    loading,
    prequential,
)


def sample():
    idx = pd.date_range(START, periods=52 * 7 * 12, freq="2h")
    rng = np.random.default_rng(954)
    d = pd.DataFrame(rng.uniform(0.1, 0.9, (len(idx), len(FEATURES))), columns=FEATURES, index=idx)
    d["week"] = (idx - START).days // 7 + 1
    d["stw"] = rng.uniform(9, 14, len(d))
    d["wave_t"] = 4.0
    d["steady"] = True
    d["power"] = 2 * d.stw**3 + 100 * d.wave_h
    days = pd.date_range(START, periods=365)
    j = pd.DataFrame(
        {"draft": 7.0, "Fwd Draft": 6.0, "Aft Draft": 8.0, "disp": 42000.0}, index=days
    )
    return d, j


def test_corrected_journal():
    _, j = sample()
    j.loc[START + 4 * DAY :] = [12.0, 12.0, 12.0, 73000.0]
    z = loading(j, j.index)
    assert z.jump.sum() == 1 and z.jump.iloc[7]
    assert not z.reliable.iloc[7:10].any() and z.reliable.iloc[10]
    assert z.filtered.iloc[6] == 7 and z.filtered.iloc[7] == 12
    with pytest.raises(AssertionError):
        loading(j, j.index, 2)


def test_direction_and_wave_units():
    d, j = sample()
    d.wave_cos = 1.0
    d.swell_h = 2.0
    x = features(d, j)
    l = 9.81 * 16 / (2 * np.pi)
    np.testing.assert_allclose(x.length / x.front, l / 217)
    np.testing.assert_allclose(x.meet / x.front, 0.25 + d.stw * (1852 / 3600) / l)
    assert x.windsea.eq(0).all() and x.alpha.between(0.15, 0.5).all()


def test_missing_log_and_response_blind():
    d, j = sample()
    z = features(d.drop(columns=["power", "steady"]), j.iloc[:0])
    pd.testing.assert_series_equal(z.weather, z.verified, check_names=False)
    assert not z.stable.any()


def test_future_inputs():
    d, j = sample()
    t = START + 40 * DAY
    ref = features(d, j)
    d.loc[t:, "wave_t"] = 8.0
    j.loc[t - 3 * DAY :, "draft"] = 13.0
    alt = features(d, j)
    pd.testing.assert_frame_equal(ref[ref.index < t], alt[alt.index < t])


def test_frozen_labels_and_intervals():
    d, j = sample()
    x = features(d, j)
    prior = prequential(d, x)

    def forecast():
        p, _ = fit_block(d, x, 13, 53)
        return calibrate(d, prior, p, 13)[0]

    ref = forecast()
    cut = START + 91 * DAY - pd.Timedelta(hours=3)
    d.loc[cut:, "power"] = 999999
    d.loc[cut:, "steady"] = False
    prior.loc[cut:] = 0
    pd.testing.assert_frame_equal(ref, forecast())
    assert ref.w_mid_radius.nunique() == 1


def test_split_excludes_current_segment():
    d, j = sample()
    x = features(d, j)
    x.loc[START + 55 * DAY :, "segment"] = 1
    v, meta = fit_block(d, x, 13, 26, purge=True)
    assert meta["last"] < START + 55 * DAY
    assert v.index.min() == START + 91 * DAY

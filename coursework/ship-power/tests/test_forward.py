import numpy as np
import pandas as pd

from ship_power.reference import rolling_cube


def test_weekly_update_excludes_current_and_future():
    data = pd.DataFrame(
        {"week": [1, 1, 4, 4, 5], "power": [1000, 1000, 3000, 3000, 5000], "stw": [10] * 5}
    )
    pred = rolling_cube(data.iloc[:2], data.iloc[2:])
    np.testing.assert_allclose(pred, [1000, 1000, 3000])
    data.loc[3, "power"] = 12000
    np.testing.assert_allclose(rolling_cube(data.iloc[:2], data.iloc[2:]), [1000, 1000, 6000])


def test_provider_units_and_signs():
    from ship_power.reference import provider_features

    d = pd.DataFrame(
        {
            "heading": [0.0, 90.0],
            "wind_dir_mb": [0.0, 90.0],
            "wind_mb": [10.0, 10.0],
            "wind_e": [0.0, -1.0],
            "wind_n": [-1.0, 0.0],
            "cur_e_mb": [0.0, 1.0],
            "cur_n_mb": [1.0, 0.0],
            "cur_e": [0.0, 1.0],
            "cur_n": [1.0, 0.0],
        }
    )
    result = provider_features(d)
    np.testing.assert_allclose(result.head_mb, 10)
    np.testing.assert_allclose(result.head_s, 3600 / 1852)
    np.testing.assert_allclose(result.cross_s, 0, atol=1e-10)
    np.testing.assert_allclose(result.flow_mb, 3600 / 1852)
    np.testing.assert_allclose(result.flow_s, 3600 / 1852)


def test_noon_coverage():
    from ship_power.common import ROOT
    from ship_power.fuel import read_noon

    if not (ROOT / "data/raw/noon").exists():
        import pytest

        pytest.skip("Требуются журналы")
    log = read_noon()
    assert len(log) == 366 and log.index.is_unique
    assert (log[["draft", "disp"]] > 0).all().all()


def test_exponent_with_group_intercepts():
    from ship_power.reference import estimates

    v = np.tile([7.0, 8.0, 10.0, 11.0], 4)
    period = np.repeat([0, 0, 1, 1], 4)
    d = pd.DataFrame(
        {
            "stw": v,
            "power": v**3 * (1 + period),
            "period": period,
            "week": np.repeat([1, 2, 3, 4], 4),
        }
    )
    assert np.isclose(estimates(d)["n"], 3)


def test_training_cutoff_and_history_length():
    from ship_power.reference import history

    idx = pd.date_range("2024-01-01", periods=7 * 24 * 7, freq="h", tz="UTC")
    frame = pd.DataFrame({"week": idx.isocalendar().week}, index=idx)
    prior = history(frame, 7)
    assert list(prior["recent"].week.unique()) == [3, 4, 5, 6]
    assert prior["all"].index.max() < frame[frame.week == 7].index.min() - pd.Timedelta(hours=3)


def test_paired_constant_errors():
    from ship_power.reference import paired

    data = pd.DataFrame({"week": [1, 1, 2, 3], "actual": [2] * 4, "a": [3] * 4, "b": [5] * 4})
    result = paired(data, "a", "b")
    assert result["wins"] == 3
    assert result["difference"] == result["lo"] == result["hi"] == -2


def test_journal_never_uses_same_day_or_target():
    from ship_power.reference import enrich

    days = pd.date_range("2024-01-01", periods=3, tz="UTC")
    daily = pd.DataFrame(
        {"draft": [5.0, 9.0, 15.0], "disp": [100.0, 200.0, 300.0], "logfuel": [11.0, 12.0, 13.0]},
        index=days,
    )
    d = pd.DataFrame(
        {"wind_rel": 1.0, "wind_rel_dir": 0.0, "wave_h_mb": 2.0, "wave_h": 3.0, "wave_cos": 1.0},
        index=days[-1:] + pd.Timedelta(hours=13),
    )
    row = enrich(d, daily).iloc[0]
    assert row.draft_1 == 9 and row.draft_2 == 5 and "logfuel" not in row
    assert np.isclose(row.log_disp_1, np.log(200.0))
    assert row.wave_energy == 4 and row.wave_direction == 9


def test_shap_log_ridge():
    from ship_power import model as M
    from ship_power.reference import explain

    x = np.array([[7.0, 3.0], [10.0, 2.0], [12.0, 4.0]])
    fitted = M.make_model("ridge", {"alpha": 100.0}, 0).fit(x, np.array([1100.0, 2000.0, 3500.0]))
    assert np.allclose(explain(fitted, x).mean(0), 0)

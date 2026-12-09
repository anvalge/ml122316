from pathlib import Path

import numpy as np
import pytest

from battery_capacity.data import FEATURES, add_physical, cycle_features, load_battery


def synthetic_cycle(current=2.0, t_load=3600.0, t_rest=300.0, dt=10.0):
    """Разряд постоянным током, затем пауза без тока (как в записях NASA)."""
    t = np.arange(0.0, t_load + t_rest + dt, dt)
    on = (t > 0) & (t <= t_load)
    i = np.where(on, -current, 0.0)
    v = np.where(on, 4.0 - 1.2 * t / t_load, 3.3)
    temp = 24.0 + 10.0 * np.where(on, t / t_load, 0.5)
    return {
        "Time": t,
        "Voltage_measured": v,
        "Current_measured": i,
        "Temperature_measured": temp,
    }


def test_load_phase_only():
    f = cycle_features(synthetic_cycle())
    assert set(f) == set(FEATURES)
    assert f["I_mean_A"] == pytest.approx(2.0)
    assert f["t_dis_s"] == pytest.approx(3600.0 - 10.0)
    assert f["V_min_V"] == pytest.approx(2.8)  # напряжение после снятия нагрузки не учитывается
    assert f["T_max_C"] == pytest.approx(34.0)


def test_coulomb_counting_units():
    f = cycle_features(synthetic_cycle(current=2.0, t_load=3610.0))
    q = add_physical(__import__("pandas").DataFrame([f]))["Q_cc_Ah"].iloc[0]
    assert q == pytest.approx(2.0, rel=1e-9)  # 2 А · 3600 с / 3600 = 2 А·ч


def test_no_load_raises():
    d = synthetic_cycle(current=0.5)
    with pytest.raises(ValueError):
        cycle_features(d)


RAW = Path("data/raw/B0005.mat")


@pytest.mark.skipif(not RAW.exists(), reason="нет data/raw/B0005.mat (uv run python -m ...train)")
def test_real_battery_ranges():
    df = add_physical(load_battery(RAW, "B0005"))
    assert len(df) == 168 and df["cycle"].tolist() == list(range(1, 169))
    assert df["capacity_Ah"].between(1.0, 2.1).all()
    assert df["I_mean_A"].between(1.95, 2.05).all()  # паспортный ток разряда 2 А
    rel = (df["Q_cc_Ah"] - df["capacity_Ah"]).abs() / df["capacity_Ah"]
    assert rel.max() < 0.02  # ёмкость NASA согласуется с I·t

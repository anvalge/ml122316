import pandas as pd
import pytest

from grid_stability.data import DERIVED, FEATURES, LABEL, STAB, audit, load, p1_residual

ROWS = [
    [1.0, 2.0, 3.0, 4.0, 1.5, -0.5, -0.5, -0.5, 0.1, 0.2, 0.3, 0.4, -0.01, "stable"],
    [5.0, 6.0, 7.0, 8.0, 3.0, -1.0, -1.0, -1.0, 0.5, 0.6, 0.7, 0.8, 0.02, "unstable"],
]
COLS = ["tau1", "tau2", "tau3", "tau4", "p1", "p2", "p3", "p4"]
COLS += ["g1", "g2", "g3", "g4", "stab", "stabf"]


def frame():
    return pd.DataFrame(ROWS, columns=COLS)


def test_features_exclude_derived_and_targets():
    assert len(FEATURES) == 11
    assert DERIVED not in FEATURES
    assert STAB not in FEATURES and LABEL not in FEATURES


def test_load_checks_columns(tmp_path):
    path = tmp_path / "grid.csv"
    frame().to_csv(path, index=False)
    assert load(path).shape == (2, 14)
    frame().drop(columns="p1").to_csv(path, index=False)
    with pytest.raises(ValueError):
        load(path)


def test_p1_is_derived():
    assert p1_residual(frame()) == pytest.approx(0.0)


def test_audit_stab_matches_label():
    a = audit(frame())
    assert a["stab_label_consistent"]
    assert a["constant_columns"] == []

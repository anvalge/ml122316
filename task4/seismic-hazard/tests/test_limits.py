import json
from pathlib import Path

import numpy as np
import pytest

from seismic_hazard.baselines import threshold_for_fpr
from seismic_hazard.limits import loss_grad


@pytest.mark.parametrize("kind", ["bce", "weighted", "focal"])
def test_loss_grad(kind):
    z = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
    y = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    _, g = loss_grad(z, y, kind, 14.0)
    for j, u in enumerate(np.eye(len(y)) * 1e-5):
        diff = (loss_grad(z + u, y, kind, 14.0)[0] - loss_grad(z - u, y, kind, 14.0)[0]) / 2e-5
        assert g[j] == pytest.approx(diff, abs=1e-8)


def test_limits():
    folder = Path("data/processed")
    if not (folder / "limits.json").exists():
        pytest.skip("Нет результатов повторной проверки")
    test = set(json.loads((folder / "metrics.json").read_text())["split"]["test_index"])
    rows = json.loads((folder / "limits.json").read_text())
    assert len(rows) == 50
    for i in range(0, 50, 5):
        idx = [j for r in rows[i : i + 5] for j in r["eval"]]
        assert len(idx) == len(set(idx)) == 1938 and test.isdisjoint(idx)
    for r in rows:
        a, b, c = [set(r[k]) for k in ("fit", "val", "eval")]
        assert len(a | b | c) == len(a) + len(b) + len(c) == 1938
        assert test.isdisjoint(a | b | c)
        for k in ["logreg", "hgb", "bce", "weighted", "focal"]:
            s = np.array(r[k]["val"])
            assert np.isfinite(s).all() and np.isfinite(r[k]["eval"]).all()
            for rate in [10 / 604, 50 / 604, 100 / 604, 200 / 604, 300 / 604, r["rate"]]:
                t = threshold_for_fpr(s, r["yv"], rate)
                assert np.mean(s[np.array(r["yv"]) == 0] > t) <= rate

import math

import numpy as np

from kovasznay_pinn import data

CFG = {
    "seed": 0,
    "problem": {"re": 20.0, "x_min": -0.5, "x_max": 1.0, "y_min": -0.5, "y_max": 1.0},
    "data": {
        "n_interior": 50,
        "n_boundary": 20,
        "n_val_interior": 10,
        "n_val_boundary": 5,
        "test_grid": 8,
    },
}


def test_lambda_re20():
    assert math.isclose(data.lam(20.0), 10 - math.sqrt(100 + 4 * math.pi**2))
    assert -1.82 < data.lam(20.0) < -1.80


def test_generation_is_reproducible(tmp_path):
    assert data.generate(CFG) == data.generate(CFG)
    path = tmp_path / "p.csv"
    path.write_text(data.generate(CFG), encoding="utf-8")
    pts = data.load(path)
    assert {k: len(v) for k, v in pts.items()} == {
        "train_interior": 50,
        "train_boundary": 20,
        "val_interior": 10,
        "val_boundary": 5,
        "test": 64,
    }


def test_boundary_points_on_perimeter():
    rng = np.random.default_rng(0)
    pts = data.sample_boundary(rng, 200, (-0.5, 1.0, -0.5, 1.0))
    on = (
        np.isclose(pts[:, 0], -0.5)
        | np.isclose(pts[:, 0], 1.0)
        | np.isclose(pts[:, 1], -0.5)
        | np.isclose(pts[:, 1], 1.0)
    )
    assert on.all()


def test_test_grid_disjoint_from_training(tmp_path):
    path = tmp_path / "p.csv"
    path.write_text(data.generate(CFG), encoding="utf-8")
    pts = data.load(path)
    train = np.vstack([pts["train_interior"][:, :2], pts["train_boundary"][:, :2]])
    d = np.linalg.norm(pts["test"][:, None, :2] - train[None], axis=2)
    assert d.min() > 1e-6

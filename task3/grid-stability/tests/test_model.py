import numpy as np
import pytest

from grid_stability import model as M


def test_split_disjoint():
    tr, te = M.split(100, 0.25, 0)
    assert len(te) == 25 and len(set(tr) & set(te)) == 0
    assert sorted([*tr, *te]) == list(range(100))


def test_scaling_kinds():
    X = np.random.default_rng(0).normal(5, 3, size=(200, 3))
    assert M.scaler("center").fit_transform(X).std(axis=0) == pytest.approx(X.std(axis=0))
    assert M.scaler("standard").fit_transform(X).std(axis=0) == pytest.approx(np.ones(3))


def test_reconstruction_zero_at_full_rank():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(300, 4))
    rec = M.reconstruction_errors(Z[:200], Z[200:], [1, 4], 0)
    assert rec["test"][-1] == pytest.approx(0.0, abs=1e-12)
    assert rec["train"][0] > 0.5


def test_metrics_skip_noise_and_single_cluster():
    X = np.random.default_rng(0).normal(size=(50, 2))
    one = M.cluster_metrics(X, np.r_[np.zeros(45, int), -np.ones(5, int)])
    assert one["n_clusters"] == 1 and one["silhouette"] is None
    assert one["noise_fraction"] == pytest.approx(0.1)
    two = M.cluster_metrics(X, np.r_[np.zeros(25, int), np.ones(25, int)])
    assert two["silhouette"] is not None and two["davies_bouldin"] is not None


def test_k_distance_sorted_and_knee():
    X = np.random.default_rng(0).uniform(size=(100, 2))
    kd = M.k_distance(X, 4)
    assert len(kd) == 100 and np.all(np.diff(kd) <= 0)
    assert 0 <= M.knee(kd) < 100

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score

from seismic_hazard.data import CATEGORICAL, CATEGORIES, NUMERIC
from seismic_hazard.model import (
    binary_metrics,
    make_net,
    make_preprocessor,
    n_params,
    n_params_formula,
    split_fit_val,
    threshold_for_fpr,
    train_net,
)


def toy(n=200, seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.choice(CATEGORIES[c][:2], n) for c in CATEGORICAL}
    d.update({c: rng.exponential(100, n) for c in NUMERIC})
    return pd.DataFrame(d)


def test_preprocessor_fitted_on_train_only():
    tr, te = toy(seed=0), toy(seed=1) * 1
    te["energy"] = te["energy"] + 1e6  # тест не должен влиять на стандартизацию
    pre = make_preprocessor().fit(tr)
    z = pre.transform(tr)
    n_cat = sum(len(CATEGORIES[c]) for c in CATEGORICAL)
    assert z.shape[1] == n_cat + len(NUMERIC)
    assert np.allclose(z[:, n_cat:].mean(0), 0, atol=1e-9)
    assert pre.transform(te)[:, n_cat + 1].mean() > 100


def test_log_energy_input():
    df = toy()
    z = make_preprocessor(log_energy_input=True).fit_transform(df)
    assert np.isfinite(z).all()


def test_param_count_formula():
    for hidden in ([8], [32, 32], [256] * 4):
        assert n_params(make_net(27, hidden)) == n_params_formula(27, hidden)


def test_training_restores_best_and_stops():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(float)
    hp = {
        "hidden": [16],
        "activation": "relu",
        "optimizer": "adam",
        "lr": 1e-2,
        "batch_size": 32,
        "weight_decay": 0.0,
        "max_epochs": 200,
        "patience": 5,
    }
    r = train_net(X[:200], y[:200], X[200:], y[200:], hp, seed=0)
    assert r["best_epoch"] <= r["stop_epoch"] < 200
    assert r["stop_epoch"] - r["best_epoch"] == 5
    assert r["best_val_loss"] == min(r["history"]["val_loss"])
    with torch.no_grad():
        logits = r["net"](torch.as_tensor(X[200:], dtype=torch.float32)).ravel()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.as_tensor(y[200:], dtype=torch.float32)
        )
    assert abs(loss.item() - r["best_val_loss"]) < 1e-5


def test_same_seed_same_result():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(100, 2)), rng.integers(0, 2, 100).astype(float)
    hp = {
        "hidden": [8],
        "activation": "tanh",
        "optimizer": "sgd",
        "lr": 0.1,
        "batch_size": 16,
        "weight_decay": 0.0,
        "max_epochs": 5,
        "patience": None,
    }
    a = train_net(X, y, X, y, hp, seed=3)["history"]["train_loss"]
    b = train_net(X, y, X, y, hp, seed=3)["history"]["train_loss"]
    assert a == b


def test_threshold_respects_fpr_budget():
    rng = np.random.default_rng(2)
    y = np.r_[np.zeros(300), np.ones(20)]
    s = rng.random(320) + 0.5 * y
    for fpr in (0.05, 0.2, 0.34):
        thr = threshold_for_fpr(s, y, fpr)
        assert ((s > thr) & (y == 0)).sum() <= int(np.floor(fpr * 300))


def test_metrics_match_sklearn():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    s = rng.random(200) + 0.3 * y
    m = binary_metrics(y, s, 0.6)
    pred = (s > 0.6).astype(int)
    assert np.isclose(m["pr_auc"], average_precision_score(y, s))
    assert np.isclose(m["balanced_accuracy"], balanced_accuracy_score(y, pred))
    assert np.isclose(m["f1_macro"], f1_score(y, pred, average="macro"))
    assert m["missed"] + m["confusion"][1][1] == y.sum()


def test_fit_val_split_stratified_disjoint():
    y = np.r_[np.zeros(90), np.ones(10)].astype(int)
    a, b = split_fit_val(y, 0.2, 0)
    assert not set(a) & set(b) and len(a) + len(b) == 100
    assert y[b].sum() == 2

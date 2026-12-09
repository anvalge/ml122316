import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from glass_type.model import MODEL_ORDER, auc_ovr_macro, make_model, split


def toy(n_per=20, seed=0):
    rng = np.random.default_rng(seed)
    classes = [1, 2, 3, 5, 6, 7]
    y = np.repeat(classes, n_per)
    X = rng.normal(size=(len(y), 3)) + y[:, None] * 0.5
    return pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "c": X[:, 2], "Type": y})


def test_split_stratified_and_disjoint():
    df = toy()
    tr, te = split(df, ["a", "b", "c"], "Type", 0.25, 0)
    assert len(set(tr) & set(te)) == 0
    assert len(tr) + len(te) == len(df)
    counts = df.iloc[te]["Type"].value_counts()
    assert counts.min() == counts.max() == 5


def test_scaling_only_in_distance_and_linear_models():
    for name in MODEL_ORDER:
        has = any(isinstance(s, StandardScaler) for _, s in make_model(name).steps)
        assert has == (name in {"logreg", "knn", "svm"}), name


def test_macro_auc_matches_sklearn():
    df = toy()
    X, y = df[["a", "b", "c"]].to_numpy(), df["Type"].to_numpy()
    m = make_model("logreg").fit(X, y)
    p = m.predict_proba(X)
    ref = roc_auc_score(y, p, multi_class="ovr", average="macro")
    assert np.isclose(auc_ovr_macro(y, p, m.classes_), ref)

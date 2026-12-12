"""Кривые обучения и проверка ограничений сложности на одних разбиениях."""

import json
import tomllib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from glass_type.data import FEATURES, TARGET, load, sha256
from glass_type.model import cv, split


def evaluate(x, y, a, b, params, seed, fold, name):
    model = RandomForestClassifier(**params, random_state=seed).fit(x[a], y[a])
    pred = model.predict(x[b])
    return {
        "fold": fold,
        "name": name,
        "size": len(a),
        "train": f1_score(y[a], model.predict(x[a]), average="macro"),
        "validation": f1_score(y[b], pred, average="macro"),
        "pred": pred.tolist(),
    }


def main():
    c = tomllib.loads(Path("configs/default.toml").read_text())
    path = Path(c["data"]["raw_file"])
    assert sha256(path) == c["data"]["sha256"]
    df = load(path)
    seed = c["seed"]
    tr, _ = split(df, FEATURES, TARGET, c["split"]["test_size"], seed)
    x, y = df[FEATURES].to_numpy()[tr], df[TARGET].to_numpy()[tr]
    out = Path("data/processed")
    p = json.loads((out / "extended.json").read_text())["params"]
    initial = {"n_estimators": 300, "class_weight": "balanced", "max_features": 0.5}
    models = {
        "initial": initial,
        "extended": p,
        "depth": p | {"max_depth": 6},
        "leaf": p | {"min_samples_leaf": 2},
        "regular": p | {"min_samples_leaf": 2, "max_depth": 6},
        "base_regular": initial | {"min_samples_leaf": 2, "max_depth": 6},
    }
    jobs = []
    folds = []
    for i, (a, b) in enumerate(cv(5, 5, seed + 407).split(x, y)):
        subsets = {}
        for size in (128, 104, 80, 56, 32):
            if size < len(a):
                a, _ = train_test_split(
                    a, train_size=size, stratify=y[a], random_state=seed + 407 + i
                )
            subsets[size] = np.asarray(tr)[a].tolist()
            for name, params in models.items():
                if size == 128 or name in ("initial", "extended"):
                    jobs.append(delayed(evaluate)(x, y, a, b, params, seed, i, name))
        folds.append(
            {"train": subsets, "validation": np.asarray(tr)[b].tolist(), "truth": y[b].tolist()}
        )
    results = Parallel(n_jobs=18, verbose=5)(jobs)
    (out / "diagnosis.json").write_text(
        json.dumps({"models": models, "folds": folds, "results": results}, indent=2)
    )


if __name__ == "__main__":
    main()

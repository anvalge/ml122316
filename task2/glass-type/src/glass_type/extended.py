"""Дополнительный эксперимент с тем же разбиением и метрикой."""

import json
import tomllib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score

from glass_type.data import FEATURES, TARGET, load
from glass_type.model import cv, split


def search_spaces():
    space = {
        "n_estimators": [100, 200, 500, 1000],
        "max_depth": [3, 5, 8, 10, 15, 20, None],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0],
        "min_samples_leaf": [1, 2, 3, 4, 5],
        "min_samples_split": [2, 3, 5, 8, 10],
        "criterion": ["entropy", "gini"],
        "ccp_alpha": [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01],
        "class_weight": [None, "balanced", "balanced_subsample"],
    }
    spaces = [
        dict(space, bootstrap=[True], max_samples=[0.5, 0.7, 0.85, None]),
        dict(space, bootstrap=[False], max_samples=[None]),
    ]
    return spaces


def local_grid(p):
    space = search_spaces()[0]

    def nearby(k, values):
        i = values.index(p[k])
        return values[max(0, min(i - 1, len(values) - 3)) :][:3]

    local = {
        "min_samples_leaf": nearby("min_samples_leaf", space["min_samples_leaf"]),
        "min_samples_split": [p["min_samples_split"], 2 if p["min_samples_split"] != 2 else 3],
        "max_features": [p["max_features"], 0.5 if p["max_features"] != 0.5 else "sqrt"],
        "ccp_alpha": nearby("ccp_alpha", space["ccp_alpha"]),
    }
    return local


def main():
    c = tomllib.loads(Path("configs/default.toml").read_text())
    seed = c["seed"]
    df = load(Path(c["data"]["raw_file"]))
    tr, _ = split(df, FEATURES, TARGET, c["split"]["test_size"], seed)
    x, y = df[FEATURES].to_numpy(), df[TARGET].to_numpy()
    spaces = search_spaces()
    opts = {
        "scoring": "f1_macro",
        "cv": cv(5, 3, seed),
        "n_jobs": 16,
        "verbose": 1,
        "error_score": "raise",
    }
    rf = RandomForestClassifier(random_state=seed)
    first = RandomizedSearchCV(rf, spaces, n_iter=200, random_state=seed, **opts).fit(x[tr], y[tr])
    print(first.best_params_, flush=True)
    p = first.best_params_

    local = local_grid(p)
    second = GridSearchCV(first.best_estimator_, local, **opts).fit(x[tr], y[tr])
    best = second.best_estimator_
    results = {}
    for name, m in [
        (
            "initial",
            RandomForestClassifier(
                n_estimators=300, max_features=0.5, class_weight="balanced", random_state=seed
            ),
        ),
        ("extended", best),
    ]:
        scores = cross_val_score(m, x[tr], y[tr], cv=cv(5, 10, seed), scoring="f1_macro", n_jobs=10)
        results[name] = {
            "mean": scores.mean(),
            "std": scores.std(),
        }
    results["params"] = {k: best.get_params()[k] for k in spaces[0]}
    for key, s in [("random", first), ("grid", second)]:
        results[key] = [
            {"params": results["params"] | a if key == "grid" else a, "score": b}
            for a, b in zip(s.cv_results_["params"], s.cv_results_["mean_test_score"])
        ]
    Path("data/processed/extended.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

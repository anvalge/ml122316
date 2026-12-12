"""Парная проверка двух процедур настройки на обучающей части Glass."""

import json
import tomllib
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from glass_type.data import FEATURES, TARGET, load, sha256
from glass_type.extended import local_grid, search_spaces
from glass_type.model import cv, search_space, split


def main():
    c = tomllib.loads(Path("configs/default.toml").read_text())
    seed = c["seed"]
    path = Path(c["data"]["raw_file"])
    assert sha256(path) == c["data"]["sha256"]
    df = load(path)
    tr, _ = split(df, FEATURES, TARGET, c["split"]["test_size"], seed)
    x, y = df[FEATURES].to_numpy()[tr], df[TARGET].to_numpy()[tr]
    grid = {k.removeprefix("clf__"): v for k, v in search_space("forest").items()}
    output = []
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=seed + 123).split(x, y)
    ):
        print("Fold", i + 1, flush=True)
        opts = {
            "scoring": "f1_macro",
            "cv": list(cv(3, 2, seed).split(x[a], y[a])),
            "n_jobs": 21,
            "error_score": "raise",
            "verbose": 1,
        }
        old = GridSearchCV(
            RandomForestClassifier(random_state=seed, n_estimators=300), grid, **opts
        ).fit(x[a], y[a])
        first = RandomizedSearchCV(
            RandomForestClassifier(random_state=seed),
            search_spaces(),
            n_iter=200,
            random_state=seed,
            **opts,
        ).fit(x[a], y[a])
        new = GridSearchCV(first.best_estimator_, local_grid(first.best_params_), **opts).fit(
            x[a], y[a]
        )
        record = {"indices": np.asarray(tr)[b].tolist(), "truth": y[b].tolist()}
        for key, m in [("initial", old), ("extended", new)]:
            pred = m.predict(x[b])
            record[key] = {
                "pred": pred.tolist(),
                "score": f1_score(y[b], pred, average="macro"),
                "inner": m.best_score_,
                "params": {k: m.best_estimator_.get_params()[k] for k in search_spaces()[0]},
            }
        output.append(record)
        print(record["initial"]["score"], record["extended"]["score"], flush=True)
        Path("data/processed/nested.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

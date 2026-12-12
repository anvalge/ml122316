"""Локальная чувствительность к настройкам леса на фиксированных разбиениях."""

import json
import tomllib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from glass_type.data import FEATURES, TARGET, load, sha256
from glass_type.extended import search_spaces
from glass_type.model import cv, split


def main():
    c = tomllib.loads(Path("configs/default.toml").read_text())
    seed = c["seed"]
    path = Path(c["data"]["raw_file"])
    assert sha256(path) == c["data"]["sha256"]
    df = load(path)
    tr, _ = split(df, FEATURES, TARGET, c["split"]["test_size"], seed)
    x, y = df[FEATURES].to_numpy()[tr], df[TARGET].to_numpy()[tr]
    out = Path("data/processed")
    p = json.loads((out / "extended.json").read_text())["params"]
    space = search_spaces()[0]
    space["bootstrap"] = [True, False]
    configs = []
    items = []
    for k, values in space.items():
        for v in values:
            q = p | {k: v}
            if k == "max_samples":
                q["bootstrap"] = True
            if not q["bootstrap"]:
                q["max_samples"] = None
            if q not in configs:
                configs.append(q)
            items.append({"key": k, "value": v, "index": configs.index(q)})
    grid = [{k: [v] for k, v in q.items()} for q in configs]
    fit = GridSearchCV(
        RandomForestClassifier(random_state=seed),
        grid,
        scoring="f1_macro",
        cv=cv(5, 3, seed),
        refit=False,
        n_jobs=6,
        error_score="raise",
        verbose=1,
    ).fit(x, y)
    for i, q in enumerate(configs):
        configs[i] = {
            "params": q,
            "scores": [fit.cv_results_[f"split{j}_test_score"][i] for j in range(15)],
        }
    (out / "sensitivity.json").write_text(
        json.dumps({"items": items, "configs": configs}, indent=2)
    )


if __name__ == "__main__":
    main()

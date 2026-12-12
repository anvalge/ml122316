"""Проверка сохранённых результатов дополнительного эксперимента."""

import json
from pathlib import Path

import pytest


def test_search_results():
    path = Path("data/processed/extended.json")
    if not path.exists():
        pytest.skip("Сначала выполните дополнительный эксперимент")
    d = json.loads(path.read_text())
    assert len(d["random"]) == 200
    assert len(d["grid"]) == 36
    for r in d["random"] + d["grid"]:
        p = r["params"]
        assert set(p) == set(d["params"])
        assert len(p) == 10
        assert p["bootstrap"] or p["max_samples"] is None
        assert 0 <= r["score"] <= 1
    winner = max(d["random"], key=lambda r: r["score"])
    assert winner in d["grid"]
    assert max(d["grid"], key=lambda r: r["score"])["params"] == d["params"]


def test_outer_predictions():
    import tomllib

    from sklearn.metrics import f1_score

    from glass_type.data import FEATURES, TARGET, load
    from glass_type.model import split

    path = Path("data/processed/nested.json")
    if not path.exists():
        pytest.skip("Нет результатов вложенной проверки")
    c = tomllib.loads(Path("configs/default.toml").read_text())
    df = load(Path(c["data"]["raw_file"]))
    tr, te = split(df, FEATURES, TARGET, c["split"]["test_size"], c["seed"])
    folds = json.loads(path.read_text())
    assert len(folds) == 5
    indices = [i for r in folds for i in r["indices"]]
    assert sorted(indices) == sorted(tr)
    assert set(indices).isdisjoint(te)
    for r in folds:
        assert r["truth"] == df[TARGET].to_numpy()[r["indices"]].tolist()
        for k in ("initial", "extended"):
            assert f1_score(r["truth"], r[k]["pred"], average="macro") == pytest.approx(
                r[k]["score"]
            )


def test_one_parameter():
    path = Path("data/processed/sensitivity.json")
    if not path.exists():
        pytest.skip("Нет результатов анализа чувствительности")
    d = json.loads(path.read_text())
    e = json.loads(path.with_name("extended.json").read_text())
    assert {t["key"] for t in d["items"]} == set(e["params"])
    for t in d["items"]:
        r = d["configs"][t["index"]]
        expected = e["params"] | {t["key"]: t["value"]}
        if not expected["bootstrap"]:
            expected["max_samples"] = None
        assert r["params"] == expected
        assert len(r["scores"]) == 15
        if expected == e["params"]:
            assert sum(r["scores"]) / 15 == pytest.approx(max(g["score"] for g in e["grid"]))


def test_diagnosis():
    from sklearn.metrics import f1_score

    path = Path("data/processed/diagnosis.json")
    if not path.exists():
        pytest.skip("Нет результатов диагностики")
    d = json.loads(path.read_text())
    ids = {i for f in json.loads(path.with_name("nested.json").read_text()) for i in f["indices"]}
    assert len(d["folds"]) == 25
    assert len(d["results"]) == 350
    for fold in d["folds"]:
        val = set(fold["validation"])
        assert len(val) == 32
        prev = set()
        for size in (32, 56, 80, 104, 128):
            train = set(fold["train"][str(size)])
            assert prev < train and len(train) == size and train.isdisjoint(val)
            prev = train
        assert prev | val == ids
    for r in d["results"]:
        truth = d["folds"][r["fold"]]["truth"]
        assert r["validation"] == pytest.approx(f1_score(truth, r["pred"], average="macro"))


def test_training_only_comparison():
    path = Path("data/processed/extended.json")
    if not path.exists():
        pytest.skip("Нет результатов поиска")
    data = json.loads(path.read_text())
    for name in ("initial", "extended"):
        assert set(data[name]) == {"mean", "std"}

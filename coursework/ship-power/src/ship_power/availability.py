"""Отбор минут по доступным признакам без использования текущей мощности."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import AUD, FEATURES, WINDOWS
from .mixtures import OUT
from .weather_only import split


def predict(train, test):
    a = train.iloc[::5]
    b = a[a.steady]
    args = {"n_estimators": 48, "min_samples_leaf": 30, "random_state": 122316, "n_jobs": 2}
    x = test[FEATURES]
    clf = ExtraTreesClassifier(**args).fit(a[FEATURES], a.steady)
    out = pd.DataFrame(index=x.index)
    out["score"] = clf.predict_proba(x)[:, list(clf.classes_).index(True)]
    for name, model in [
        ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=10))),
        ("trees", ExtraTreesRegressor(**args)),
    ]:
        out[name] = model.fit(b[FEATURES], b.power).predict(x)
    return out


def evaluate(p, d, method, threshold):
    use = p.score >= threshold
    ok = use & d.power.notna()
    err = p.loc[ok, method] - d.power[ok]
    return {
        "method": method,
        "threshold": threshold,
        "n": len(p),
        "issued": use.sum(),
        "scored": len(err),
        "coverage": 100 * use.mean(),
        "rmse": np.sqrt((err**2).mean()),
        "mae": err.abs().mean(),
        "bad": (ok & (d.power <= 0)).sum(),
    }


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    choices = []
    blocks = []
    for end, stop in WINDOWS:
        _, rank, _test = split(d, end, stop)
        val = d[rank]
        outer = d[(d.week > end) & (d.week <= stop)]
        gap = pd.Timedelta(hours=3)
        boundary = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(weeks=end)
        train = d[d.index < boundary - gap]
        first = d[d.index < val.index.min().floor("D") - gap]
        assert first.week.max() < val.week.min() and train.week.max() < outer.week.min()
        assert (
            first.index.max() + gap < val.index.min()
            and train.index.max() + gap < outer.index.min()
        )
        pv = predict(first, val[FEATURES])
        candidates = [
            evaluate(pv, val, m, t) for m in ["ridge", "trees"] for t in (0, 0.5, 0.7, 0.9)
        ]
        win = min((r for r in candidates if r["coverage"] >= 70), key=lambda r: r["rmse"])
        choices.extend(dict(end=end, selected=r is win, **r) for r in candidates)
        p = predict(train, outer[FEATURES])
        p["selected"] = p[win["method"]]
        p["accept"] = p.score >= win["threshold"]
        blocks.append(p)
    p = pd.concat(blocks)
    b = d[d.week > 13]
    assert p.index.equals(b.index) and np.isfinite(p).all().all()
    rows = [
        evaluate(p, b, m, t) for m in ["ridge", "trees", "selected"] for t in (0, 0.5, 0.7, 0.9)
    ]
    rows.append(
        dict(evaluate(p.assign(score=p.accept.astype(float)), b, "selected", 1), threshold=-1)
    )
    pd.DataFrame(rows).to_csv(OUT / "availability.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "availability_selection.csv", index=False)

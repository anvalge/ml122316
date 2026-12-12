"""Условные затраты и калибровка на внешних блоках."""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from seismic_hazard.limits_report import names

ratios = [5, 10, 20, 50]
out = Path("data/processed")


def cutoff(s, y, r):
    # При равных затратах выбирается вариант с меньшим числом пропусков.
    t = np.r_[np.unique(s), np.inf]
    alarm = s[:, None] >= t
    costs = alarm[y == 0].sum(0) + r * (~alarm[y == 1]).sum(0)
    return float(t[np.argmin(costs)])


def logit(s):
    p = np.clip(s, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def analyze(rows):
    results = {}
    for key in names:
        counts = np.zeros((4, 2))
        pred = []
        for row in rows:
            y = np.array(row["y"])
            if key != "rule":
                a = np.array(row[key]["val"])
                b = np.array(row[key]["eval"])
                v = np.array(row["yv"])
                cal = LogisticRegression(C=1.0, max_iter=1000).fit(logit(a), v)
                corrected = cal.predict_proba(logit(b))[:, 1]
                pred.append(np.column_stack([y, b, corrected, np.full(len(y), v.mean())]))
            for i, r in enumerate(ratios):
                alarm = np.array(row["rule"], bool) if key == "rule" else b >= cutoff(a, v, r)
                counts[i] += [alarm[y == 0].sum(), (~alarm[y == 1]).sum()]
        results[key] = {
            "costs": [
                {"fp": fp, "fn": fn, "cost": fp + r * fn}
                for (fp, fn), r in zip(counts / 10, ratios)
            ]
        }
        if pred:
            z = np.vstack(pred)
            results[key]["means"] = z.mean(0).tolist()
            results[key]["brier"] = ((z[:, 1:] - z[:, 0:1]) ** 2).mean(0).tolist()
            results[key]["bins"] = []
            for j in [1, 2]:
                results[key]["bins"].append(
                    [
                        [float(z[ix, j].mean()), float(z[ix, 0].mean())]
                        for ix in np.array_split(np.argsort(z[:, j]), 10)
                    ]
                )
    return results


if __name__ == "__main__":
    d = analyze(json.loads((out / "limits.json").read_text()))
    (out / "decision.json").write_text(json.dumps(d, indent=2))

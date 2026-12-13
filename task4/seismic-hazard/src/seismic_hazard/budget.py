"""Лимиты ложных тревог и эмпирические кривые обнаружения."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

from seismic_hazard.baselines import (
    make_baseline,
    make_preprocessor,
    split_fit_val,
    threshold_for_fpr,
)
from seismic_hazard.data import FEATURES, TARGET, load


def main():
    out = Path("data/processed")
    d = json.loads((out / "metrics.json").read_text())
    c = d["config"]
    df = load(Path(c["data"]["raw_file"]))
    x, y = df[FEATURES], df[TARGET].to_numpy()
    seed = c["seed"]
    dev, t = train_test_split(
        np.arange(len(y)), stratify=y, random_state=seed, test_size=c["split"]["test_size"]
    )
    assert list(t) == d["split"]["test_index"]
    a, b = split_fit_val(y[dev], c["split"]["val_size"], seed)
    f, v = dev[a], dev[b]
    pre = make_preprocessor().fit(x.iloc[f])
    budgets = [10, 25, 50, 100, 150, 200, 300]
    levels = [80, 90, 95, 100]
    n = int(sum(y[t] == 0))
    total = int(sum(y[t]))
    fig, ax = plt.subplots(figsize=(8, 4))
    data = {}
    for name, label in [("logreg", "Регрессия"), ("hgb", "Бустинг"), (d["selected"], "MLP")]:
        run = d["test"][name]["runs"][0]
        real = []
        if name == d["selected"]:
            z = np.asarray(run["val_score"])
            s = np.array(run["ev_score"])
        else:
            m = make_baseline(name, seed).fit(pre.transform(x.iloc[f]), y[f])
            z = m.predict_proba(pre.transform(x.iloc[v]))[:, 1]
            s = m.predict_proba(pre.transform(x.iloc[t]))[:, 1]
        for k in budgets:
            h = threshold_for_fpr(z, y[v], k / n)
            real.append(
                [int(sum((s > h) & (y[t] == 0))), int(sum((s > h) & (y[t] == 1))), float(h)]
            )
        assert (
            confusion_matrix(y[t], s > run["threshold"]).tolist() == run["metrics"]["confusion"]
        ), name
        fp, tp, _ = roc_curve(y[t], s, drop_intermediate=False)
        fp = np.rint(fp * n).astype(int)
        tp = np.rint(tp * total).astype(int)
        ax.step(fp, tp, where="post", label=label, lw=2)
        data[name] = {
            "observed": real,
            "detected": [int(max(tp[fp <= k])) for k in budgets],
            "required": [int(min(fp[100 * tp >= p * total])) for p in levels],
        }
    ax.set(
        xlabel="Ложные тревоги, смены",
        ylabel="Обнаруженные опасные смены",
        xlim=(0, n),
        ylim=(0, total + 1),
    )
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "budget.png", dpi=200)
    (out / "budget.json").write_text(
        json.dumps(
            {"budgets": budgets, "levels": levels, "total": total, "n": n, "data": data}, indent=2
        )
    )


if __name__ == "__main__":
    main()

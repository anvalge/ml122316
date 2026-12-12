"""Повторение сравнения функций потерь через основной цикл PyTorch."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from seismic_hazard.data import FEATURES, TARGET, load
from seismic_hazard.decision import analyze
from seismic_hazard.limits_report import levels, measure
from seismic_hazard.model import make_preprocessor, predict_net, sigmoid, train_net


def focal(z, y):
    ce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    return ((-torch.expm1(-ce)).square() * ce).mean()


def main():
    torch.set_num_threads(1)
    out = Path("data/processed")
    meta = json.loads((out / "metrics.json").read_text())
    c = meta["config"]
    df = load(Path(c["data"]["raw_file"]))
    x, y = df[FEATURES], df[TARGET].to_numpy().astype(int)
    hp = c["train"] | {"hidden": c["finalists"]["wide"]}
    rows = json.loads((out / "limits.json").read_text())
    for i, row in enumerate(rows):
        f, v, b = [np.array(row[k]) for k in ("fit", "val", "eval")]
        assert set(meta["split"]["test_index"]).isdisjoint(set(f) | set(v) | set(b))
        assert y[b].tolist() == row["y"] and y[v].tolist() == row["yv"]
        pre = make_preprocessor().fit(x.iloc[f])
        xf, xv, xb = [pre.transform(x.iloc[h]) for h in (f, v, b)]
        w = torch.tensor([float((y[f] == 0).sum() / y[f].sum())], dtype=torch.float32)
        for k, loss in [
            ("bce", None),
            ("weighted", torch.nn.BCEWithLogitsLoss(pos_weight=w)),
            ("focal", focal),
        ]:
            run = train_net(xf, y[f], xv, y[v], hp, i, loss_override=loss)
            if run["diverged"]:
                raise ArithmeticError((i, k))
            row[k] = {
                key: sigmoid(predict_net(run["net"], data)).tolist()
                for key, data in [("val", xv), ("eval", xb)]
            }
            row[k]["epoch"] = run["best_epoch"]
    summary = {
        k: [
            {"target": level, **{a: b for a, b in measure(rows, k, level).items() if a != "means"}}
            for level in levels
        ]
        for k in ["bce", "weighted", "focal", "logreg", "hgb", "rule"]
    }
    (out / "torch_limits.json").write_text(json.dumps(rows))
    (out / "torch_summary.json").write_text(
        json.dumps({"metrics": summary, "decision": analyze(rows)}, indent=2)
    )


if __name__ == "__main__":
    main()

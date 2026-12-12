"""Повторная проверка порогов. Независимый эксперимент с MLP на NumPy."""

import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from seismic_hazard.baselines import (
    make_baseline,
    make_preprocessor,
    split_fit_val,
)
from seismic_hazard.data import FEATURES, TARGET, load


def loss_grad(z, y, kind, w):
    from scipy.special import expit

    sign = 1 - 2 * y
    q = expit(sign * z)
    ce = np.logaddexp(0.0, sign * z)
    if kind == "focal":
        return (q**2 * ce).mean(), sign * q**2 * (q + 2 * (1 - q) * ce) / len(y)
    scale = np.where(y == 1, w, 1.0) if kind == "weighted" else 1.0
    return (ce * scale).mean(), sign * q * scale / len(y)


def forward(x, p):
    a, b, c, d, e, f = p
    u = np.maximum(x @ a + b, 0)
    v = np.maximum(u @ c + d, 0)
    return u, v, (v @ e + f).ravel()


def net(x, y, v, t, kind, seed):
    rng = np.random.default_rng(seed)
    p = []
    for i, j in [(x.shape[1], 128), (128, 128), (128, 1)]:
        for shape in [(i, j), (j,)]:
            p.append(rng.uniform(-1 / np.sqrt(i), 1 / np.sqrt(i), shape).astype("f"))
    m = [np.zeros_like(a) for a in p]
    s = [np.zeros_like(a) for a in p]
    step = 0
    best = np.inf
    w = (len(y) - sum(y)) / sum(y)
    for epoch in range(300):
        idx = rng.permutation(len(y))
        for start in range(0, len(y), 64):
            k = idx[start : start + 64]
            h = x[k]
            u, r, z = forward(h, p)
            _, g = loss_grad(z, y[k], kind, w)
            g = g[:, None].astype("f")
            dr = (g @ p[4].T) * (r > 0)
            du = (dr @ p[2].T) * (u > 0)
            step += 1
            for a, b, c, grad in zip(
                p, m, s, [h.T @ du, du.sum(0), u.T @ dr, dr.sum(0), r.T @ g, g.sum(0)]
            ):
                b *= 0.9
                b += 0.1 * grad
                c *= 0.999
                c += 0.001 * grad**2
                a *= 1 - 1e-7
                a -= 0.001 * (b / (1 - 0.9**step)) / (np.sqrt(c / (1 - 0.999**step)) + 1e-8)
        val = loss_grad(forward(v, p)[2], t, kind, w)[0]
        if val < best - 1e-6:
            best = val
            saved = [a.copy() for a in p]
            pos = epoch
        if epoch - pos >= 20:
            break
    return saved, pos + 1


def single(i, a, b, x, y):
    from scipy.special import expit

    j, k = split_fit_val(y[a], 0.2, i)
    f, v = a[j], a[k]
    pre = make_preprocessor().fit(x.iloc[f])
    xf, xv, xb = [pre.transform(x.iloc[h]) for h in [f, v, b]]
    rule = x.seismic.to_numpy() != "a"
    rate = rule[a][y[a] == 0].mean()
    res = {
        "fit": f.tolist(),
        "val": v.tolist(),
        "eval": b.tolist(),
        "y": y[b].tolist(),
        "yv": y[v].tolist(),
        "rate": float(rate),
        "rule": rule[b].astype(int).tolist(),
    }
    for name in ["logreg", "hgb", "bce", "weighted", "focal"]:
        if name in ["logreg", "hgb"]:
            model = make_baseline(name, i).fit(xf, y[f])
            sv, sb = [model.predict_proba(z)[:, 1] for z in [xv, xb]]
            epoch = None
        else:
            p, epoch = net(
                xf.astype("f"), y[f].astype("f"), xv.astype("f"), y[v].astype("f"), name, i
            )
            sv, sb = [expit(forward(z.astype("f"), p)[2].astype(float)) for z in [xv, xb]]
        res[name] = {"val": sv.tolist(), "eval": sb.tolist(), "epoch": epoch}
    return res


def main():
    out = Path("data/processed")
    d = json.loads((out / "metrics.json").read_text())
    c = d["config"]
    df = load(Path(c["data"]["raw_file"]))
    x, y = df[FEATURES], df[TARGET].to_numpy().astype(int)
    dev, test = train_test_split(
        np.arange(len(y)), stratify=y, test_size=0.25, random_state=c["seed"]
    )
    assert test.tolist() == d["split"]["test_index"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=c["seed"])
    rows = Parallel(n_jobs=10, verbose=5)(
        delayed(single)(i, dev[a], dev[b], x, y) for i, (a, b) in enumerate(cv.split(dev, y[dev]))
    )
    (out / "limits.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()

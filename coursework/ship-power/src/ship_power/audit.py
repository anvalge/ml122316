"""Повторная проверка выбора параметров и ошибок на следующих периодах."""

import json

import numpy as np
import pandas as pd

from .nested import AUD, OUT, WINDOWS, fit, matrix
from .verify_stability import GAP, START, features, independent, independent_predict, read_noon


def errors(y, p):
    pd.testing.assert_index_equal(y.index, p.index, exact="equiv")
    e = p.to_numpy(float) - y.to_numpy(float)
    if not len(e) or not np.isfinite(e).all() or not y.index.is_unique:
        raise ValueError("Неполный ряд или повторение временных меток")
    return np.array([np.sqrt(e @ e / len(e)), abs(e).mean(), e.mean()])


def compare(a, b, train, pred, row, name, mode):
    if a.index.max() + GAP >= b.index.min() or len(b) != row.n:
        raise ValueError("Нарушена граница обучения или размер проверки")
    past = errors(a, train)
    future = errors(b, pred)
    np.testing.assert_allclose(future, [row.rmse, row.mae, row.bias], atol=1e-4, rtol=1e-6)
    return {
        "model": name,
        "mode": mode,
        "end": row.end,
        "train_n": len(a),
        "test_n": len(b),
        "train_rmse": past[0],
        "test_rmse": future[0],
        "gap": future[0] - past[0],
        "test_mae": future[1],
        "test_bias": future[2],
    }


def audit():
    d = pd.read_parquet(AUD / "inputs.parquet")
    assert d.index.is_unique and d.index.is_monotonic_increasing
    scores = []
    x = features(d, read_noon())
    saved = pd.read_csv(OUT / "stability.csv")
    for end, stop in WINDOWS:
        b = d[d.steady & d.week.between(end + 1, stop)]
        for mode, cut in [("blocks", end), ("frozen", 13)]:
            a = d[d.index < START + pd.Timedelta(weeks=cut) - GAP].iloc[::5].query("steady")
            beta = independent(d, x, cut, stop)
            tr = independent_predict(x.loc[a.index], beta)
            te = independent_predict(x.loc[b.index], beta)
            for k in ["w_half", "w_mid", "j_half", "q_mid"]:
                (row,) = saved[
                    (saved["mode"] == mode) & (saved.end == end) & (saved.method == k)
                ].itertuples()
                scores.append(compare(a.power, b.power, tr[k], te[k], row, k, mode))

    for name in ("rf", "extra", "ridge", "elastic", "hgb", "cat", "xgb", "mlp"):
        trials = pd.read_csv(OUT / f"trials_{name}.csv")
        pred = pd.read_parquet(OUT / f"pred_{name}.parquet")
        outer = pd.read_csv(OUT / f"outer_{name}.csv")
        assert len(outer) == (18 if name == "xgb" else 6)
        assert not outer.duplicated(["end", "target", "search"]).any()
        for row in outer.itertuples():
            group = trials[
                (trials.end == row.end)
                & (trials.target == row.target)
                & (trials.method == row.search)
            ]
            assert set(group.trial) == set(range(8)) and len(group) == 8
            best = group.loc[group.rmse.idxmin()]
            assert json.loads(row.params) == json.loads(best.params)
            np.testing.assert_allclose(row.inner, best.rmse)
            b = d[d.steady & d.week.between(row.end + 1, dict(WINDOWS)[row.end])]
            p = pred[
                (pred.end == row.end) & (pred.target == row.target) & (pred.search == row.search)
            ]
            y = b[row.target]
            assert len(y) == row.n
            np.testing.assert_array_equal(y, p.actual)
            np.testing.assert_allclose(
                errors(y, p.pred), [row.rmse, row.mae, row.bias], atol=1e-4, rtol=1e-6
            )
            if row.target == "power" and row.search == "TPE":
                cut = START + pd.Timedelta(weeks=row.end) - GAP
                a = d[d.steady & (d.index < cut)].iloc[::5]
                model = fit(name, json.loads(row.params), matrix(a), a.power.to_numpy(float))
                tr = pd.Series(np.exp(model.predict(matrix(a))), index=a.index)
                te = pd.Series(np.exp(model.predict(matrix(b))), index=b.index)
                np.testing.assert_allclose(te, p.pred, rtol=1e-5)
                scores.append(compare(a.power, y, tr, te, row, name, row.search))
    pd.DataFrame(scores).to_csv(OUT / "generalization.csv", index=False)


if __name__ == "__main__":
    audit()

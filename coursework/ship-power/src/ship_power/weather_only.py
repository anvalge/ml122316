"""Оценка мощности по скорости и погоде без переобучения внутри периода."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import AUD, FEATURES, WINDOWS


def split(b, end, stop):
    boundary = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(weeks=end)
    ok = b.index < boundary - pd.Timedelta(hours=3)
    weeks = sorted(b.week[ok].unique())[-8:]
    assert len(weeks) == 8
    rank_start = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(weeks=int(weeks[4]) - 1)
    fit = b.week.isin(weeks[:4]) & (b.index < rank_start - pd.Timedelta(hours=3))
    rank = b.week.isin(weeks[4:]) & ok
    test = (b.week > end) & (b.week <= stop)
    assert b.index[fit].max() < b.index[rank].min() < b.index[rank].max() < b.index[test].min()
    return fit, rank, test


def compare(y, p, q, week):
    block = (
        pd.DataFrame({"a": (p - y) ** 2, "b": (q - y) ** 2, "n": 1})
        .groupby(week)
        .sum()
        .reindex(range(14, 53), fill_value=0)
    )
    rng = np.random.default_rng(122316)
    ix = ((rng.integers(39, size=(5000, 10, 1)) + np.arange(4)) % 39).reshape(5000, 40)[:, :39]
    a, b, n = block.values[ix].sum(axis=1).T
    lo, hi = np.quantile(np.sqrt(a / n) - np.sqrt(b / n), [0.025, 0.975])
    return {
        "delta": np.sqrt(block.a.sum() / block.n.sum()) - np.sqrt(block.b.sum() / block.n.sum()),
        "lo": lo,
        "hi": hi,
        "wins": (block.a < block.b).sum(),
    }


START = pd.Timestamp("2024-01-01", tz="UTC")
GAP = pd.Timedelta(hours=3)


def design(x):
    assert list(x) == FEATURES and x.index.is_unique and x.index.is_monotonic_increasing
    x = x.astype(float)
    out = {"ridge": x, "cube": x[["stw"]] ** 3}
    head = x.wind_head + x.stw
    drag = head * np.hypot(head, x.wind_cross)
    z = pd.DataFrame(
        {"v": x.stw, "drag": drag, "wave": x.wave_h_mb**2, "front": x.wave_h**2 * (1 + x.wave_cos)}
    )
    for k in (1, 15, 60):
        s = z.rolling(f"{k}min", closed="right").mean()
        out[f"phys{k}"] = pd.DataFrame(
            {"cube": s.v**3, "air": s.v * s.drag, "sea": s.v * s.wave, "front": s.v * s.front}
        )
    return out


def fit_predict(bank, y, index):
    assert y.index.max() + GAP < index.min()
    p = pd.DataFrame(index=index)
    for name, x in bank.items():
        a = x.loc[y.index].to_numpy()
        b = x.loc[index].to_numpy()
        if name == "ridge":
            p[name] = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(a, y).predict(b)
        else:
            beta = nnls(a, y.to_numpy(float))[0]
            p[name] = np.maximum(b @ beta, 0)
    assert np.isfinite(p).all().all()
    return p


def labels(d, bound):
    a = d[d.index < bound - GAP].iloc[::5]
    return a.power[a.steady].astype(float)


def run(d):
    bank = design(d[FEATURES])
    pieces = []
    records = []
    for end, stop in WINDOWS:
        _, rank, test = split(d, end, stop)
        val = d[rank & d.steady]
        start = START + pd.Timedelta(weeks=int(d.week[rank].min()) - 1)
        v = fit_predict(bank, labels(d, start), val.index)
        score = np.sqrt(v.sub(val.power, axis=0).pow(2).mean())
        winner = score.idxmin()
        boundary = START + pd.Timedelta(weeks=end)
        assert val.index.max() + GAP < boundary
        y = labels(d, boundary)
        p = fit_predict(bank, y, d.index[test])
        p["selected"] = p[winner]
        records.append(
            dict(
                end=end,
                winner=winner,
                last_train=y.index.max(),
                first_test=p.index.min(),
                **score.to_dict(),
            )
        )
        pieces.append(p)
    full = pd.concat(pieces)
    frozen = fit_predict(bank, labels(d, START + pd.Timedelta(weeks=13)), full.index)
    return {"blocks": full, "frozen": frozen}, pd.DataFrame(records)


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    preds, choices = run(d)
    b = d[d.week > 13]
    results = []
    pairs = []
    weekly = []
    for mode, p in preds.items():
        assert p.index.equals(b.index)
        for group, mask in [
            ("steady", b.steady),
            ("measured", b.power.notna()),
            ("positive", b.power > 0),
        ]:
            y = b.power[mask].astype(float)
            w = b.week[mask]
            for m in p:
                e = p.loc[mask, m] - y
                results.append(
                    {
                        "mode": mode,
                        "group": group,
                        "method": m,
                        "n": len(y),
                        "rmse": np.sqrt((e**2).mean()),
                        "mae": e.abs().mean(),
                        "bias": e.mean(),
                    }
                )
                if group == "steady":
                    assert w.max() <= 52
                    pairs.append(
                        dict(
                            mode=mode,
                            method=m,
                            **compare(y, p.loc[mask, m], p.loc[mask, "ridge"], w),
                        )
                    )
                    for week, err in e.groupby(w):
                        weekly.append(
                            {
                                "mode": mode,
                                "method": m,
                                "week": week,
                                "n": len(err),
                                "rmse": np.sqrt((err**2).mean()),
                            }
                        )
    r = pd.DataFrame(results)
    print(r.query("group=='steady'").round(2).to_string(index=False))
    for name, data in [("scores", r), ("pairs", pairs), ("weekly", weekly), ("choices", choices)]:
        pd.DataFrame(data).to_csv(AUD / f"weather_{name}.csv", index=False)


if __name__ == "__main__":
    main()

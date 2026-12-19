"""Независимые проверки новых прогнозов и устойчивости различий."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .common import AUD, FEATURES, WINDOWS
from .fuel import read_noon
from .physics import COLS, OUT, SEED, daily_frame, forward_power, fuel_predictions, similarity
from .weather_only import GAP, START, design, labels


def interval(b):
    week = (
        b.assign(diff=(b.power - b.logfuel).abs() - (b.weather - b.logfuel).abs())
        .groupby("week")[["diff", "logfuel"]]
        .sum()
        .reindex(range(14, 54), fill_value=0)
    )
    rng = np.random.default_rng(SEED)
    ix = ((rng.integers(40, size=(5000, 10, 1)) + np.arange(4)) % 40).reshape(-1, 40)
    delta, total = week.values[ix].sum(axis=1).T
    assert (total > 0).all()
    return np.quantile(100 * delta / total, [0.025, 0.975])


def audit():
    d = pd.read_parquet(AUD / "inputs.parquet")
    p = pd.read_parquet(OUT / "matched.parquet")
    j = read_noon()
    x = design(d[FEATURES])["phys15"]
    assert p.index.equals(d.index[d.steady & (d.week > 13)])
    np.testing.assert_array_equal(p.actual, d.loc[p.index, "power"])
    np.testing.assert_allclose(
        p.lag, j.draft.reindex(p.index.normalize() - pd.Timedelta(days=3)).values
    )
    for k, row in pd.read_csv(OUT / "common_power.csv", index_col=0).iterrows():
        e = p[k].astype(float) - p.actual.astype(float)
        np.testing.assert_allclose(
            [row.rmse, row.mae, row.bias],
            [np.linalg.norm(e) / np.sqrt(len(e)), abs(e).mean(), e.mean()],
            rtol=1e-6,
        )
    pred = forward_power(d, x)
    np.testing.assert_allclose(p.NNLS, pred.loc[p.index], atol=1e-6)
    np.testing.assert_allclose(p.NNLS, p.OLS0, atol=1e-6)
    draft = j.draft.reindex(x.index.normalize() - pd.Timedelta(days=3)).values
    z = x.assign(load=x.cube * draft)
    rows = []
    for end, stop in WINDOWS:
        bound = START + pd.Timedelta(weeks=end)
        poison = d.copy()
        poison.loc[bound - GAP :, ["power", "fuel"]] = -9999
        poison.loc[bound - GAP :, "steady"] = False
        cutoff = bound + pd.Timedelta(weeks=5)
        poison.loc[cutoff:, FEATURES] = 0
        y = labels(d, bound)
        pd.testing.assert_series_equal(y, labels(poison, bound))
        idx = x.index[(x.index >= bound) & (x.index < cutoff)]
        altered = design(poison[FEATURES])["phys15"]
        pd.testing.assert_frame_equal(x.loc[idx], altered.loc[idx])
        a = x.loc[y.index]
        v = p[p.period == end]
        assert y.index.max() + GAP < v.index.min()
        beta = np.linalg.lstsq(a.values, y.values, rcond=None)[0]
        assert beta.min() > 0
        np.testing.assert_allclose(v.NNLS, (x.loc[v.index] @ beta).clip(lower=0), atol=1e-6)
        az = z.loc[y.index].dropna()
        coef = lsq_linear(az.values, y.loc[az.index].values, bounds=(0, np.inf), method="bvls").x
        np.testing.assert_allclose(v.draft, (z.loc[v.index] @ coef).clip(lower=0), atol=1e-5)
        err = (a @ beta).clip(lower=0) - y
        by_speed = err.groupby(np.floor(d.loc[y.index, "stw"])).mean()
        mapped = np.floor(d.loc[v.index, "stw"]).map(by_speed)
        rows.append(
            {
                "end": end,
                "mapped_n": mapped.count(),
                "mapped_bias": mapped.mean(),
                "matched_test": (v.NNLS - v.actual)[mapped.notna()].mean(),
                "train_bias": err.mean(),
                "train_speed": d.loc[y.index, "stw"].mean(),
                "test_speed": d.loc[v.index, "stw"].mean(),
                "draft_coef": coef[-1],
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "shift.csv", index=False)
    rows = []
    for nu in [1e-6, 1.18831e-6, 1.5e-6]:
        fr, re = similarity(d.loc[p.index, "stw"].astype(float), nu)
        rows.append({"nu": nu, "min": re.min(), "max": re.max(), "lo": fr.min(), "hi": fr.max()})
    pd.DataFrame(rows).to_csv(OUT / "dimensionless.csv", index=False)
    rows = []
    for h in (0, 12, 24):
        b = pd.read_csv(OUT / f"linked_{h}.csv", index_col=0, parse_dates=True)
        a = daily_frame(d, pred, j, h)
        assert b.index.equals(a.index[a.week > 13])
        np.testing.assert_allclose(
            b[COLS + ["p_hat", "logfuel"]], a.loc[b.index, COLS + ["p_hat", "logfuel"]]
        )
        old = pd.read_csv(AUD / "journal_model.csv")
        assert len(b) == old[(old.end_hour == h) & (old.model == "weather")].iloc[0].n
        scoring = pd.read_csv(OUT / "linked.csv")
        for model in ["weather", "power", "combined"]:
            score = scoring[(scoring.hour == h) & (scoring.method == model)].iloc[0]
            np.testing.assert_allclose(
                score.wape, 100 * abs(b[model] - b.logfuel).sum() / b.logfuel.sum()
            )
        for end, stop in WINDOWS:
            boundary = START + pd.Timedelta(weeks=end)
            train = a[a.index < boundary - pd.Timedelta(hours=h + 48)]
            v = b[b.week.between(end + 1, stop)]
            poison = a.copy()
            poison["measured"] = np.nan
            poison.loc[boundary - pd.Timedelta(hours=h + 48) :, "logfuel"] = 1e7
            for key, cols in [
                ("weather", COLS),
                ("power", ["p_hat"]),
                ("combined", COLS + ["p_hat"]),
            ]:
                m = train[cols].mean()
                s = train[cols].std(ddof=0).replace(0, 1)
                u = ((train[cols] - m) / s).values
                beta = np.linalg.solve(
                    u.T @ u + 10 * np.eye(len(cols)), u.T @ (train.logfuel - train.logfuel.mean())
                )
                np.testing.assert_allclose(
                    v[key], ((v[cols] - m) / s) @ beta + train.logfuel.mean()
                )
            keys = ["weather", "power", "combined"]
            np.testing.assert_allclose(v[keys], fuel_predictions(poison, h).loc[v.index, keys])
        lo, hi = interval(b)
        rows.append({"hour": h, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(OUT / "linked_ci.csv", index=False)


if __name__ == "__main__":
    audit()

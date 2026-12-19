"""Сопоставление на общих входах и связь мощности с суточным расходом."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .common import AUD, FEATURES, WINDOWS
from .fuel import metrics, read_noon
from .weather_only import GAP, START, compare, design, labels

OUT = AUD / "full"
SEED = 122316
DAY = pd.Timedelta(days=1)
COLS = ["stw", "wind_head", "wind_cross", "wave_h_mb", "swell_h", "current", "sst"]


def similarity(knots, nu=1.18831e-6):
    v = knots * 1852 / 3600
    return v / np.sqrt(9.81 * 217), v * 217 / nu


def delayed_draft(j, index):
    # Дата записи плюс сутки до самой поздней границы и ещё 48 ч.
    assert j.index.is_monotonic_increasing and j.index.is_unique
    return j.draft.reindex(
        index - 3 * DAY, method="ffill", tolerance=DAY - pd.Timedelta("1ns")
    ).set_axis(index)


def estimators():
    forest = {"n_estimators": 80, "min_samples_leaf": 20, "random_state": SEED, "n_jobs": 1}
    return {
        "NNLS": LinearRegression(positive=True, fit_intercept=False),
        "OLS0": LinearRegression(fit_intercept=False),
        "OLS": LinearRegression(),
        "Ridge": Ridge(alpha=10),
        "ElasticNet": ElasticNet(alpha=0.001, max_iter=10000),
        "RF": RandomForestRegressor(**forest),
        "ExtraTrees": ExtraTreesRegressor(**forest),
        "HistGB": HistGradientBoostingRegressor(
            max_iter=100, early_stopping=False, random_state=SEED
        ),
        "XGBoost": XGBRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.08, n_jobs=1, random_state=SEED
        ),
        "CatBoost": CatBoostRegressor(
            iterations=100,
            depth=5,
            learning_rate=0.08,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(32, 16),
            solver="adam",
            max_iter=500,
            random_state=SEED,
        ),
    }


def common_predictions(x, y, idx):
    assert y.index.max() + GAP < idx.min()
    p = pd.DataFrame(index=idx)
    for name, m in estimators().items():
        if name not in ("OLS0", "NNLS"):
            m = TransformedTargetRegressor(
                regressor=make_pipeline(StandardScaler(), m), transformer=StandardScaler()
            )
        p[name] = m.fit(x.loc[y.index], y).predict(x.loc[idx]).clip(0)
    return p


def stats(y, p):
    e = p - y
    assert y.index.equals(p.index) and np.isfinite(e).all()
    return {"n": len(e), "rmse": np.sqrt((e**2).mean()), "mae": e.abs().mean(), "bias": e.mean()}


def with_draft(x, j):
    z = x.copy()
    z["load"] = z.cube * delayed_draft(j, x.index)
    return z


def physical(x, y, idx):
    assert y.index.max() + GAP < idx.min()
    return (x.loc[idx] @ nnls(x.loc[y.index].to_numpy(), y.to_numpy())[0]).clip(lower=0)


def power(d, x, j):
    z = with_draft(x, j)
    predictions = []
    for end, stop in WINDOWS:
        bound = START + pd.Timedelta(weeks=end)
        y = labels(d, bound)
        idx = d.index[d.week.between(end + 1, stop) & d.steady]
        p = common_predictions(x, y, idx)
        train = y[z.load.loc[y.index].notna()]
        p["paired"] = physical(x, train, idx)
        p["draft"] = physical(z, train, idx)
        p["period"] = end
        predictions.append(p)
    p = pd.concat(predictions)
    b = d.loc[d.steady & (d.week > 13)]
    assert b.index.equals(p.index) and np.isfinite(p).all().all()
    rows = []
    for k in p.columns.drop("period"):
        ref = "paired" if k == "draft" else "NNLS"
        rows.append(dict(model=k, **stats(b.power, p[k]), **compare(b.power, p[k], p[ref], b.week)))
    pd.DataFrame(rows).to_csv(OUT / "common_power.csv", index=False)
    p["actual"] = b.power
    p["Fr"], p["Re"] = similarity(b.stw.astype(float))
    p["lag"] = z.load.loc[p.index] / x.cube.loc[p.index]
    p.to_parquet(OUT / "matched.parquet")
    groups = {
        "period": p.period,
        "Fr": pd.cut(p.Fr, [0, 0.11, 0.13, 0.15, 1], labels=False),
        "draft": pd.cut(p.lag, [0, 8, 11, 20], labels=False),
    }
    rows = []
    for key, group in groups.items():
        for k, r in p.groupby(group):
            rows.append(
                dict(
                    group=key,
                    level=k,
                    **stats(r.actual, r.NNLS),
                    adj_bias=(r.draft - r.actual).mean(),
                    fr_min=r.Fr.min(),
                    fr_max=r.Fr.max(),
                    re_min=r.Re.min(),
                    re_max=r.Re.max(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "regimes.csv", index=False)


def forward_power(d, x):
    # Разогрев две недели. Внешние прогнозы заморожены на весь блок.
    pieces = []
    for end, stop in [(2, 6), (6, 10), (10, 13), *WINDOWS]:
        idx = d.index[d.week.between(end + 1, stop)]
        y = labels(d, START + pd.Timedelta(weeks=end))
        pieces.append(physical(x, y, idx))
    return pd.concat(pieces)


def daily_frame(d, p, j, h):
    day = (d.index - pd.Timedelta(hours=h)).normalize() + DAY
    g = d.groupby(day)
    a = g[COLS].mean().join(j.logfuel)
    a["p_hat"] = p.reindex(d.index).groupby(day).mean()
    a["measured"] = g.power.mean()
    a["count"] = g.power.count()
    a["positive"] = g.power.min() > 0
    ok = (
        (g.size() >= 1380) & (a.logfuel > 0) & (p.reindex(d.index).groupby(day).count() == g.size())
    )
    a = a[ok].copy()
    a["week"] = (a.index - START).days // 7 + 1
    return a


def fuel_predictions(a, h):
    out = []
    for end, stop in WINDOWS:
        boundary = START + pd.Timedelta(weeks=end)
        train = a[a.index + pd.Timedelta(hours=h + 48) < boundary]
        b = a[a.week.between(end + 1, stop)].copy()
        assert train.index.max() + pd.Timedelta(hours=h + 48) < boundary <= b.index.min()
        for name, cols in [("weather", COLS), ("power", ["p_hat"]), ("combined", COLS + ["p_hat"])]:
            model = make_pipeline(StandardScaler(), Ridge(alpha=10))
            b[name] = model.fit(train[cols], train.logfuel).predict(b[cols])
        out.append(b)
    return pd.concat(out)


def fuel(d, x, j):
    pred = forward_power(d, x)
    rows = []
    for h in (0, 12, 24):
        a = daily_frame(d, pred, j, h)
        b = fuel_predictions(a, h)
        b.to_csv(OUT / f"linked_{h}.csv")
        for k in ("weather", "power", "combined"):
            rows.append(dict(hour=h, method=k, **metrics(b.logfuel, b[k])))
        for k, sub in [
            ("all", b[b["count"] >= 1380]),
            ("positive", b[(b["count"] >= 1380) & b.positive]),
        ]:
            rows.append(
                {"hour": h, "method": k, "n": len(sub), "corr": sub.measured.corr(sub.logfuel)}
            )
    pd.DataFrame(rows).to_csv(OUT / "linked.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_parquet(AUD / "inputs.parquet")
    x = design(d[FEATURES])["phys15"]
    j = read_noon()
    fuel(d, x, j)
    power(d, x, j)


if __name__ == "__main__":
    main()

"""Суточная работа вала и расход на движение. Прогноз по завершении суток."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .physics import (
    AUD,
    COLS,
    DAY,
    FEATURES,
    OUT,
    START,
    WINDOWS,
    daily_frame,
    design,
    forward_power,
    metrics,
    read_noon,
)
from .stability import features
from .verify_physics import interval

SMCR = 9500.0
DYNAMIC = ["sd", "peak", "square", "low", "high", "switch"]
MODELS = {
    "ridge": ["p_hat"],
    "weather": COLS + ["p_hat"],
    "variable": ["p_hat", *DYNAMIC],
    "trial": ["trial"],
    "blend": ["blend"],
    "loaded": ["loaded"],
    "blend_var": ["blend", *DYNAMIC],
}


def dynamics(p, day):
    group = p.groupby(day)
    level = (p >= SMCR * 0.4).astype(int) + (p >= SMCR * 0.7).astype(int)
    valid = (
        (p.index.to_series().diff() == pd.Timedelta(minutes=1))
        & (day == pd.Series(day, index=p.index).shift())
        & p.notna()
        & p.shift().notna()
    )
    return pd.DataFrame(
        {
            "sd": group.std(),
            "peak": group.max(),
            "square": 24 * p.pow(2).groupby(day).mean(),
            "low": (level == 0).groupby(day).mean(),
            "high": (level == 2).groupby(day).mean(),
            "switch": level.diff().ne(0).astype(float).where(valid).groupby(day).mean(),
        }
    )


def assemble(d, p, x, j, h):
    a = daily_frame(d, p, j, h)
    day = (d.index - pd.Timedelta(hours=h)).normalize() + DAY
    a = a.join(dynamics(p.reindex(d.index), day))
    a["trial"] = x.weather.groupby(day).mean()
    a["blend"] = (a.p_hat + a.trial) / 2
    a["loaded"] = (a.p_hat + x.verified.groupby(day).mean()) / 2
    return a


def infer(train, test):
    result = pd.DataFrame(index=test.index)
    y = train.logfuel
    for name, cols in MODELS.items():
        reg = make_pipeline(StandardScaler(), Ridge(alpha=10))
        result[name] = reg.fit(train[cols], y).predict(test[cols])
    for name, degree in [("prop", 1), ("linear", 1), ("quadratic", 2)]:

        def poly(a, degree=degree):
            return np.column_stack([(a.p_hat / SMCR) ** i for i in range(1, degree + 1)])

        model = LinearRegression(fit_intercept=name != "prop")
        result[name] = model.fit(poly(train), y).predict(poly(test))
    log = LinearRegression().fit(np.log(train[["p_hat"]]), np.log(y))
    result["law"] = np.exp(log.predict(np.log(test[["p_hat"]])))
    assert np.isfinite(result).all().all()
    return result.clip(lower=0)


def select(tr, h):
    candidates = ["ridge", "blend", "loaded"]
    losses = []
    for end, stop in [(10, 13), *WINDOWS]:
        b = tr[tr.week.between(end + 1, stop)]
        if b.empty:
            continue
        past = tr[tr.index + pd.Timedelta(hours=h + 48) < START + pd.Timedelta(weeks=end)]
        assert past.index.max() + pd.Timedelta(hours=h + 48) < b.index.min()
        losses.append(infer(past, b)[candidates].sub(b.logfuel, axis=0).abs())
    return pd.concat(losses).sum().idxmin()


def check(a, h, pred):
    for end, stop in WINDOWS:
        bound = START + pd.Timedelta(weeks=end)
        cutoff = a.index + pd.Timedelta(hours=h + 48) >= bound
        z = a.copy()
        z.loc[cutoff, "logfuel"] = 1e7
        z[["measured", "count", "positive"]] = 0
        z.loc[z.week > stop, sorted({c for v in MODELS.values() for c in v})] = 1e5
        pred2 = forecast(z, h, [(end, stop)])
        pd.testing.assert_frame_equal(pred.loc[pred2.index], pred2)
        past = a.loc[~cutoff, "loaded"]
        y = a.loc[~cutoff, "logfuel"]
        t = (past - past.mean()) / past.std(ddof=0)
        coef = t.dot(y - y.mean()) / (t.dot(t) + 10)
        expected = y.mean() + coef * (a.loc[pred2.index, "loaded"] - past.mean()) / past.std(ddof=0)
        np.testing.assert_allclose(expected, pred2.loaded)


def stress(d, p, j, a, h):
    rows = []
    for delay in (3, 4, 7):
        x = features(d, j, delay)
        first = pd.Timestamp("2024-06-15", tz="UTC")
        changed = j.copy()
        changed.loc[first - delay * DAY + DAY :, ["draft", "Fwd Draft", "Aft Draft", "disp"]] = 999
        old = d.loc[d.index < first + DAY]
        np.testing.assert_allclose(
            features(old, changed, delay).verified, x.verified.loc[old.index]
        )
        z = assemble(d, p, x, j, h)
        assert a.index.equals(z.index)
        pred = forecast(z, h)
        rows.append(dict(delay=delay, **metrics(a.loc[pred.index, "logfuel"], pred.loaded)))
    pd.DataFrame(rows).to_csv(OUT / "fuel_delay.csv", index=False)


def simultaneous(b, pred):
    names = pred.columns.drop(["end", "train_n", "choice", "ridge"])
    loss = pred[names].sub(b.logfuel, axis=0).abs().sub((pred.ridge - b.logfuel).abs(), axis=0)
    week = loss.assign(total=b.logfuel).groupby(b.week).sum().reindex(range(14, 54), fill_value=0)
    rng = np.random.default_rng(122316)
    starts = rng.integers(40, size=(20000, 10, 1))
    idx = ((starts + np.arange(4)) % 40).reshape(-1, 40)
    totals = week.to_numpy()[idx].sum(axis=1)
    assert np.all(totals[:, -1] > 0)
    q = 0.025 / len(names)
    lo, hi = np.quantile(100 * totals[:, :-1] / totals[:, [-1]], [q, 1 - q], axis=0)
    pd.DataFrame({"model": names, "lo": lo, "hi": hi}).to_csv(
        OUT / "fuel_adjusted.csv", index=False
    )


def forecast(a, h, windows=WINDOWS):
    parts = []
    cols = list(dict.fromkeys(c for group in MODELS.values() for c in group))
    for end, stop in windows:
        bound = START + pd.Timedelta(weeks=end)
        available = a.index + pd.Timedelta(hours=h + 48)
        tr = a.loc[available < bound, cols + ["logfuel", "week"]]
        b = a.loc[a.week.between(end + 1, stop), cols]
        assert tr.index.max() + pd.Timedelta(hours=h + 48) < bound <= b.index.min()
        pred = infer(tr, b)
        choice = select(tr, h)
        pred["choice"] = choice
        pred["selected"] = pred[choice]
        parts.append(pred.assign(end=end, train_n=len(tr)))
    return pd.concat(parts)


def diagnostic(a, d, j, m, h):
    day = (d.index - pd.Timedelta(hours=h)).normalize() + DAY
    b = a.join(j[["draft", "disp"]]).copy()
    b["zeros"] = d.power.eq(0).groupby(day).sum()
    b["negative"] = d.power.lt(0).groupby(day).sum()
    b["missing"] = 1440 - b["count"]
    dates = (m.index - pd.Timedelta(hours=h)).normalize() + DAY
    b["slow"] = m.sog.lt(1).groupby(dates).sum()
    b["turn"] = m.turn_rate.abs().gt(5).groupby(dates).sum()
    b["load"] = b.measured / SMCR
    b["specific"] = 1e6 * b.logfuel / (24 * b.measured.where(b.measured > 0))
    enough = b["count"] >= 1380
    clean = enough & b.positive
    masks = {
        "all": enough,
        "positive": clean,
        "included": b["count"] > 0,
        "no_zero": enough & b.zeros.eq(0),
        "no_negative": enough & b.negative.eq(0),
        "no_slow": enough & b.slow.eq(0),
        "no_turn": enough & b.turn.eq(0),
        "complete": b["count"].eq(1440),
        "nonpositive": enough & ~b.positive,
    }
    rows = []
    for group, mask in masks.items():
        g = b[mask]
        rows.append(
            {
                "hour": h,
                "group": group,
                "n": len(g),
                "corr": g.measured.corr(g.logfuel) if len(g) > 2 else np.nan,
            }
        )
    c = b[clean]
    factors = ["measured", "load", "stw", "draft", "disp", "wave_h_mb", "wind_head", "sst"]
    assoc = []
    for col in factors:
        sub = c[[col, "specific"]].dropna()
        assoc.append(
            {
                "hour": h,
                "factor": col,
                "n": len(sub),
                "rho": sub.rank().corr().iloc[0, 1],
                "median": sub.specific.median(),
                "q25": sub.specific.quantile(0.25),
                "q75": sub.specific.quantile(0.75),
            }
        )
    return rows, assoc, b


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    m = pd.read_parquet(AUD / "minutes.parquet", columns=["sog", "turn_rate"])
    j = read_noon()
    x = features(d, j)
    p = forward_power(d, design(d[FEATURES])["phys15"])
    scores, groups, assoc = [], [], []
    for end, stop in WINDOWS:
        bound = START + pd.Timedelta(weeks=end)
        z = d.copy()
        z.loc[bound - pd.Timedelta(hours=3) :, ["power", "fuel"]] = -1e8
        z.loc[bound - pd.Timedelta(hours=3) :, "steady"] = False
        replay = forward_power(z, design(z[FEATURES])["phys15"])
        ix = z.index[z.week.between(end + 1, stop)]
        np.testing.assert_allclose(replay.loc[ix], p.loc[ix])
    for h in (0, 12, 24):
        a = assemble(d, p, x, j, h)
        pred = forecast(a, h)
        b = a.loc[pred.index]
        ref = pd.read_csv(OUT / f"linked_{h}.csv", index_col=0, parse_dates=True)
        assert (b.index == ref.index).all() and len(b) == len(ref)
        np.testing.assert_allclose(pred.ridge, ref.power)
        np.testing.assert_allclose(pred.weather, ref.combined)
        np.testing.assert_allclose(b.logfuel, ref.logfuel)
        rows, factors, diag = diagnostic(b, d, j, m, h)
        groups.extend(rows)
        assoc.extend(factors)
        diag.join(pred.add_prefix("pred_")).to_csv(OUT / f"consumption_days_{h}.csv")
        check(a, h, pred)
        if h == 12:
            stress(d, p, j, a, h)
            simultaneous(b, pred)
        for model in pred.columns.drop(["end", "train_n", "choice"]):
            ci = interval(
                pd.DataFrame(
                    {
                        "week": b.week,
                        "logfuel": b.logfuel,
                        "power": pred[model],
                        "weather": pred.ridge,
                    }
                )
            )
            for end in [0, 13, 26, 39]:
                mask = pred.end.eq(end) if end else pred.end.gt(0)
                y = b.logfuel[mask]
                v = pred.loc[mask, model]
                met = metrics(y, v)
                np.testing.assert_allclose(
                    met["wape"], 100 * np.linalg.norm(y.values - v.values, 1) / sum(y)
                )
                scores.append(
                    dict(
                        hour=h,
                        model=model,
                        end=end,
                        **met,
                        delta=met["wape"] - metrics(y, pred.ridge[mask])["wape"],
                        lo=ci[0] if not end else np.nan,
                        hi=ci[1] if not end else np.nan,
                    )
                )
    for name, rows in [("consumption", scores), ("fuel_groups", groups), ("specific", assoc)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()

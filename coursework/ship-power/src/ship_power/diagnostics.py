import numpy as np
import pandas as pd

from .common import AUD, TARGETS


def diagnose(d):
    m = pd.read_parquet(
        AUD / "minutes.parquet", columns=["shaft_rpm", "me_rpm", "torque", "sog"]
    ).loc[d.index]
    r = m.shaft_rpm
    e = m.me_rpm
    rows = []
    for group, g in [("positive", d.power > 0), ("zero", d.power == 0), ("negative", d.power < 0)]:
        valid = g & r.notna() & e.notna()
        rows.append(
            {
                "group": group,
                "n": g.sum(),
                "valid": valid.sum(),
                "engine": e[g].median(),
                "shaft": r[g].median(),
                "zero_pair": (g & r.eq(0) & m.torque.eq(0) & (e > 65) & (m.sog >= 5)).sum(),
                "opposite": (valid & (e > 65) & (r < 0) & ((r + e).abs() <= 2)).sum(),
                "same": (valid & (e > 65) & ((r - e).abs() <= 2)).sum(),
            }
        )
    pd.DataFrame(rows).to_csv(AUD / "shaft_sign.csv", index=False)
    print(pd.DataFrame(rows))


def diagnostics(d):
    m = pd.read_parquet(
        AUD / "minutes.parquet", columns=["torque", "shaft_rpm", "me_rpm", "sog"]
    ).loc[d.index]
    p = d.power
    apparent = m.torque.astype(float) * m.shaft_rpm * (2 * np.pi / 60)
    ratio = p / apparent.replace(0, np.nan)
    masks = {
        "steady": d.steady,
        "other_positive": (p > 0) & ~d.steady,
        "zero": p == 0,
        "negative": p < 0,
        "missing": p.isna(),
    }
    assert (sum(v.astype(int) for v in masks.values()) == 1).all()
    rows = []
    for label, mask in masks.items():
        r = ratio[mask].replace([np.inf, -np.inf], np.nan).dropna()
        rows.append(
            {
                "group": label,
                "n": mask.sum(),
                "valid": len(r),
                "median": r.median(),
                "p05": r.quantile(0.05),
                "p95": r.quantile(0.95),
                "same_1pct": ((r - 1).abs() <= 0.01).sum(),
                "reverse_1pct": ((r + 1).abs() <= 0.01).sum(),
                "both_negative": (mask & (m.torque < 0) & (m.shaft_rpm < 0)).sum(),
                "zero_moving": (mask & (m.me_rpm > 65) & (m.sog >= 5) & m.shaft_rpm.eq(0)).sum(),
            }
        )
    return rows


def gates(speed, power):
    # В окне из 15 минут должно быть не менее 12 наблюдений.
    window = speed.rolling("15min", min_periods=12)
    stable = (window.max() - window.min()) <= 0.5
    past = power.dropna()
    cut = speed.index.floor("h") - pd.Timedelta(hours=3)
    pos = past.index.searchsorted(cut) - 1
    assert pos.min() >= 0 and (past.index[pos] < cut).all()
    good = (past.gt(0).rolling("60min", min_periods=30).mean().values[pos] >= 0.9) & (
        (cut - past.index[pos]) <= pd.Timedelta(hours=1)
    )
    return pd.DataFrame(
        {"all_inputs": True, "speed_only": stable, "past_sensor": good, "both": stable & good},
        index=speed.index,
    )


def inputs(d):
    x = d[["stw", "wind_head", "wind_cross"]].to_numpy(float, copy=True)
    x[:, 0] = np.log(x[:, 0])
    return x


def solve(x, y, w, alpha, z):
    w = w / w.mean()
    mu = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w))
    sd[sd < 1e-8] = 1
    a = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    q = np.column_stack([np.ones(len(z)), (z - mu) / sd])
    penalty = np.diag([0] + [alpha] * x.shape[1])

    def fit(weights, labels):
        at = a.T * weights
        return np.linalg.solve(at @ a + penalty, at @ labels)

    beta = fit(w, y)
    return q @ beta


def expert(d, valid):
    x = inputs(d)
    y = d[TARGETS].to_numpy(float)
    ix = np.flatnonzero(valid)[::5]
    dates = d.index[ix]
    logy = np.log(y[ix])
    low = np.minimum.accumulate(logy, axis=0)
    high = np.maximum.accumulate(logy, axis=0)
    speed = d.stw.to_numpy()
    res = np.full((len(d), 2), np.nan)
    for date, i in d.groupby(d.index.floor("h")).indices.items():
        if d.week.iloc[i[0]] < 6:
            continue
        cutoff = date - pd.Timedelta(hours=3)
        n = dates.searchsorted(cutoff)
        assert n and dates[n - 1] < cutoff
        # Последние 3 000 прореженных наблюдений, даже после перерыва.
        start = max(0, n - 3000)
        ref = np.arange(start, n)
        partitions = []
        for fast in [False, True]:
            use = i[(speed[i] >= 11.5) == fast]
            sub = ref[(speed[ix[ref]] >= 11.5) == fast]
            if len(use):
                partitions.append((use, sub if len(sub) >= 120 else ref))
        for test, train in partitions:
            w = np.exp2((dates[train] - dates[train[-1]]).total_seconds().to_numpy() / 86400 / 3)
            v = solve(x[ix[train]], logy[train], w, 100, x[test])
            res[test] = np.exp(np.clip(v, low[n - 1], high[n - 1]))
    return pd.DataFrame(res, index=d.index, columns=TARGETS).loc[d.week >= 6]


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    b = d[d.week > 13]
    diagnose(b)
    pd.DataFrame(diagnostics(b)).to_csv(AUD / "mechanical_balance.csv", index=False)
    r = expert(d, d.steady).loc[b.index, "power"]
    h = d[d.steady]
    cut = b.index.floor("h") - pd.Timedelta(hours=3)
    ix = h.index.searchsorted(cut) - 1
    assert ix.min() >= 59 and (h.index[ix] < cut).all()
    dv = b.stw.to_numpy(float) - h.stw.rolling(60).median().values[ix]
    weight = dv**2 / (dv**2 + 0.25)
    control = weight * r + (1 - weight) * h.power.rolling(60).mean().values[ix]
    assert np.isfinite(control).all()
    g = gates(b.stw, d.power)
    rows = []
    for name, mask in g.assign(retrospective=b.steady).items():
        ok = mask & b.power.notna()
        rows.append(
            {
                "target": "power",
                "gate": name,
                "issued": mask.sum(),
                "coverage": 100 * mask.mean(),
                "scored": ok.sum(),
                "control": np.sqrt(((control[ok] - b.power[ok]) ** 2).mean()),
            }
        )
    pd.DataFrame(rows).to_csv(AUD / "sensor_check.csv", index=False)
    b.assign(zero=b.power.eq(0), negative=b.power.lt(0)).groupby("week").agg(
        measured=("power", "count"),
        zero=("zero", "sum"),
        negative=("negative", "sum"),
    ).to_csv(AUD / "sensor_weeks.csv")

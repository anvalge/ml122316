import numpy as np
import pandas as pd

from .common import AUD, TARGETS, WINDOWS
from .weather_only import compare, split

OUT = AUD / "full"

WINDOWS_MIN = (15, 30, 60, 120, 360)
MODES = ("wind", "strict", "changes", "regimes", "huber", "joint")


def history(d, idx):
    a = d[d.steady]
    cut = idx.floor("h") - pd.Timedelta(hours=3)
    pos = a.index.searchsorted(cut) - 1
    assert pos.min() >= 0 and (a.index[pos] < cut).all()
    f = pd.DataFrame(index=idx)
    f["dv"] = (
        d.loc[idx, "stw"].to_numpy(float)
        - a.stw.rolling(60, min_periods=1).median().to_numpy()[pos]
    )
    for k in WINDOWS_MIN:
        for t in TARGETS:
            f[f"{t}_{k}"] = a[t].rolling(k, min_periods=1).mean().values[pos]
    return f


def inputs(d, extended):
    x = d[["stw", "wind_head", "wind_cross"]].to_numpy(float, copy=True)
    x[:, 0] = np.log(x[:, 0])
    if not extended:
        return x
    values = d[["stw", "wind_head", "wave_h_mb"]].to_numpy(float)
    cols = [x, d.wave_h_mb.values[:, None]]
    for lag in (1, 3):
        at = d.index - pd.Timedelta(hours=lag)
        ix = d.index.get_indexer(at, method="pad", tolerance=pd.Timedelta(minutes=15))
        diff = values - values[np.maximum(ix, 0)]
        diff[ix < 0] = 0
        cols.extend([diff, (ix < 0)[:, None]])
    return np.column_stack(cols)


def solve(x, y, w, alpha, z, robust):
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
    if robust:
        for j in range(2):
            for _ in range(6):
                r = np.abs(a @ beta[:, j] - y[:, j])
                h = w * np.minimum(1, 0.1 / np.maximum(r, 1e-12))
                new = fit(h, y[:, j])
                change = np.max(abs(new - beta[:, j]))
                beta[:, j] = new
                if change < 1e-6:
                    break
    return q @ beta


def expert(d, kind, valid):
    x = inputs(d, kind in ("changes", "joint"))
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
        partitions = [(i, ref)]
        if kind in ("regimes", "joint"):
            partitions = []
            for fast in [False, True]:
                use = i[(speed[i] >= 11.5) == fast]
                sub = ref[(speed[ix[ref]] >= 11.5) == fast]
                if len(use):
                    partitions.append((use, sub if len(sub) >= 120 else ref))
        for test, train in partitions:
            w = np.exp2((dates[train] - dates[train[-1]]).total_seconds().to_numpy() / 86400 / 3)
            v = solve(x[ix[train]], logy[train], w, 100, x[test], kind in ("huber", "joint"))
            res[test] = np.exp(np.clip(v, low[n - 1], high[n - 1]))
    return pd.DataFrame(res, index=d.index, columns=TARGETS).loc[d.week >= 6]


def masks(d):
    m = pd.read_parquet(AUD / "minutes.parquet", columns=["me_rpm_std", "n_obs", "turn_rate"]).loc[
        d.index
    ]
    return {
        "strict": (d.power >= 300)
        & (m.n_obs == 4)
        & (m.me_rpm_std <= 1)
        & (m.turn_rate.abs() <= 2)
        & d.fuel.notna(),
        "standard": d.steady,
        "loose": (d.power > 0) & (m.n_obs >= 2) & (m.me_rpm_std <= 4) & d.fuel.notna(),
    }


def metrics(y, p):
    e = p.to_numpy(float) - y.to_numpy(float)
    assert np.isfinite(e).all() and y.index.equals(p.index)
    m = {
        "n": len(e),
        "rmse": np.linalg.norm(e) / np.sqrt(len(e)),
        "mae": np.mean(abs(e)),
        "bias": e.mean(),
    }
    if (y > 0).all():
        r = e / y.to_numpy(float)
        m.update(
            mape=100 * np.mean(abs(r)),
            under10=100 * np.mean(r < -0.1),
            over10=100 * np.mean(r > 0.1),
        )
    return m


def runs(r):
    low = r < -0.1
    br = r.index.to_series().diff().ne(pd.Timedelta(minutes=1)) | ~low
    return low.groupby(br.cumsum()).sum().loc[lambda s: s > 0]


THRESHOLDS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def weight(dv, gate, threshold):
    if gate == "hard":
        return (abs(dv) >= threshold).astype(float)
    if gate == "smooth":
        return dv**2 / (dv**2 + threshold**2)
    raise ValueError(gate)


def mix(frame, target, expert, gate, k, threshold):
    w = weight(frame.dv.to_numpy(), gate, threshold)
    return w * frame[expert].to_numpy() + (1 - w) * frame[f"{target}_{k}"].to_numpy()


def tune(f, t):
    y = f[t].to_numpy(float)
    out = {}
    for name in MODES:
        for gate in ["hard", "smooth"]:
            trial = {
                (k, r): np.sqrt(np.mean((mix(f, t, name, gate, k, r) - y) ** 2))
                for k in WINDOWS_MIN
                for r in THRESHOLDS
            }
            k, r = min(trial, key=trial.get)
            out[name + "_" + gate] = (name, gate, k, r, trial[k, r])
    return out


def evaluate():
    d = pd.read_parquet(AUD / "inputs.parquet")
    b = d[d.week >= 6]
    past = history(d, b.index)
    paths = {key: pd.read_parquet(OUT / (key + ".parquet")) for key in MODES}
    assert all(f.index.equals(b.index) and np.isfinite(f.values).all() for f in paths.values())
    summaries = []
    decisions = []
    pairs = []
    weekly = []
    risk = []
    for t in TARGETS:
        f = past.join(b[["week", "steady", t]])
        for key, data in paths.items():
            f[key] = data[t]
        base = f[f.steady]
        parts = []
        for end, stop in WINDOWS:
            first, second, _ = split(base, end, stop)
            a = base[first]
            val = base[second]
            test = f[(f.week > end) & (f.week <= stop)]
            assert a.index.max() + pd.Timedelta(hours=3) < val.index.min()
            assert val.index.max() + pd.Timedelta(hours=3) < test.index.min()
            params = tune(a, t)
            err = {}
            frame = test[["week", "steady", t, "dv"]].copy()
            for key, (name, gate, k, r, _) in params.items():
                err[key] = np.sqrt(np.mean((mix(val, t, name, gate, k, r) - val[t].values) ** 2))
                frame[key] = mix(test, t, name, gate, k, r)
            winner = min(err, key=err.get)
            frame["optimized"] = frame[winner]
            frame["mean60"] = test[f"{t}_60"]
            for name in MODES:
                frame["fixed_" + name] = mix(test, t, name, "hard", 60, 0.5)
            frame["fixed_smooth"] = mix(test, t, "wind", "smooth", 60, 0.5)
            frame["average"] = frame[list(params)].mean(axis=1)
            parts.append(frame)
            for key, (name, gate, k, r, rmse) in params.items():
                decisions.append(
                    {
                        "target": t,
                        "end": end,
                        "expert": name,
                        "gate": gate,
                        "window": k,
                        "threshold": r,
                        "fit_last": a.index.max(),
                        "rank_first": val.index.min(),
                        "rank_last": val.index.max(),
                        "test_first": test.index.min(),
                        "fit_rmse": rmse,
                        "rank_rmse": err[key],
                        "selected": key == winner,
                    }
                )
        allrows = pd.concat(parts)
        assert np.isfinite(allrows.optimized).all()
        allrows.to_parquet(OUT / f"{t}_all.parquet")
        g = allrows[allrows.steady].copy()
        g.to_parquet(OUT / f"{t}_comparison.parquet")
        for name in g.columns[4:]:
            r = (g[name] - g[t]) / g[t]
            summaries.append(
                dict(
                    target=t,
                    method=name,
                    episodes60=(runs(r) >= 60).sum(),
                    **metrics(g[t], g[name]),
                )
            )
        for name in ["optimized", "average", "fixed_smooth", "regimes_smooth"]:
            for ref in ["mean60", "fixed_smooth"]:
                pairs.append(
                    dict(
                        target=t,
                        model=name,
                        reference=ref,
                        **compare(g[t], g[name], g[ref], g.week),
                    )
                )
        for week, v in g.groupby("week"):
            for key in ["optimized", "mean60", "average", "regimes_smooth"]:
                weekly.append(dict(target=t, week=week, method=key, **metrics(v[t], v[key])))
        for label, mask in [
            ("steady", allrows.steady),
            ("positive", allrows[t] > 0),
            ("measured", allrows[t].notna()),
        ]:
            u = allrows[mask]
            risk.append(dict(target=t, subset=label, **metrics(u[t], u.optimized)))
    for filename, items in [
        ("mix_scores", summaries),
        ("mix_selection", decisions),
        ("mix_pairs", pairs),
        ("mix_weeks", weekly),
        ("mix_stress", risk),
    ]:
        pd.DataFrame(items).to_csv(OUT / (filename + ".csv"), index=False)
    print(pd.DataFrame(summaries).pivot(index="method", columns="target", values="rmse").round(2))
    print(
        pd.DataFrame(decisions).query("selected")[
            ["target", "end", "expert", "gate", "window", "threshold"]
        ]
    )

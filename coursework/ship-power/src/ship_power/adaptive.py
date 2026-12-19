import numpy as np
import pandas as pd

from .common import AUD, TARGETS, WINDOWS
from .mixtures import OUT, metrics, runs
from .weather_only import compare, split

DELAY = pd.Timedelta(hours=3)


def stable_locations(v):
    """Каждый столбец содержит наблюдения одной целевой величины в хронологическом порядке."""
    n = len(v)
    order = v.argsort(axis=0)
    ordered = np.take_along_axis(v, order, axis=0)
    median = np.median(v, axis=0)
    w = 2 ** ((np.arange(n) - n + 1) / (n / 3))
    j = (w[order].cumsum(axis=0) >= w.sum() / 2).argmax(axis=0)
    weighted = ordered[j, np.arange(v.shape[1])]
    scale = np.maximum(1e-8, 1.4826 * np.median(abs(v - median), axis=0))
    loc = median
    for _ in range(8):
        h = 1 / np.maximum(1, abs(v - loc) / (1.345 * scale))
        loc = (v * h).sum(axis=0) / h.sum(axis=0)
    return {
        "median": median,
        "trim": ordered[n // 10 : n - n // 10].mean(axis=0),
        "weighted": weighted,
        "huber": loc,
    }


def kalman(values, times, q):
    est = np.empty_like(values, dtype=float)
    est[0] = values[0]
    var = 1.0
    dt = np.diff(times.to_numpy(dtype="datetime64[s]").astype("int64")) / 60
    for i, step in enumerate(dt, 1):
        prior = var + q * step
        var = prior / (1 + prior)
        est[i] = est[i - 1] + var * (values[i] - est[i - 1])
    return est


def ridge(x, y, w, z, alpha):
    norm = w / w.sum()
    mx = norm @ x
    my = norm @ y
    scale = np.sqrt(norm @ ((x - mx) ** 2))
    scale[scale < 1e-8] = 1
    a = (x - mx) / scale
    aw = a.T * (norm * len(w))
    coeff = np.linalg.solve(aw @ a + alpha * np.eye(x.shape[1]), aw @ (y - my))
    return my + ((z - mx) / scale) @ coeff


def fit(d):
    assert d.index.is_monotonic_increasing and d.index.is_unique
    h = d[d.steady]
    cut = d.index.floor("h") - DELAY
    end = h.index.searchsorted(cut)
    start = (d.week >= 4) & (end >= 180)
    idx = d.index[start]
    e = end[start]
    assert (h.index[e - 1] < cut[start]).all()
    truth = d.loc[idx, TARGETS].to_numpy(float)
    cols = ["stw", "wind_head", "wind_cross", "wave_h_mb"]
    past = h[cols + TARGETS].rolling(60).mean().values[e - 1]
    now = d.loc[idx, cols].to_numpy(float)
    x = np.column_stack([now, now - past[:, :4]])
    ratio = now[:, 0] / past[:, 0]
    base = past[:, 4:]
    dv = now[:, 0] - h.stw.rolling(60).median().values[e - 1]
    valid = np.flatnonzero(d.loc[idx, "steady"])[::5]
    dates = idx[valid]
    y = h[TARGETS].values.astype(float)
    lo = np.minimum.accumulate(y, axis=0)
    hi = np.maximum.accumulate(y, axis=0)
    result = {"mean60": base}
    for q in [0.001, 0.01]:
        result[f"kalman_{q}"] = kalman(y, h.index, q)[e - 1]
    for k in [60, 180]:
        unique, lookup = np.unique(e, return_inverse=True)
        stats = [stable_locations(y[i - k : i]) for i in unique]
        for name in stats[0]:
            result[f"{name}_{k}"] = np.array([r[name] for r in stats])[lookup]
    for name in ["delta_10", "delta_100", "physics_10", "physics_100", "powerlaw"]:
        result[name] = np.full_like(base, np.nan)
    cascade = np.full((len(idx), 2), np.nan)
    slope = np.full(len(idx), np.nan)
    for date, ii in d.loc[idx].groupby(idx.floor("h")).indices.items():
        n = dates.searchsorted(date - DELAY)
        if n < 120:
            for name in ["delta_10", "delta_100", "physics_10", "physics_100", "powerlaw"]:
                result[name][ii] = base[ii]
            cascade[ii] = base[ii]
            continue
        train = valid[max(0, n - 3000) : n]
        assert idx[train[-1]] < date - DELAY
        w = np.exp2((idx[train] - idx[train[-1]]).total_seconds().to_numpy() / 259200)
        low, high = lo[e[ii[0]] - 1], hi[e[ii[0]] - 1]
        l = np.log(now[train, 0])
        centered = l - np.average(l, weights=w)
        exponent = np.clip(
            (w * centered) @ np.log(truth[train, 0]) / max(1e-10, w @ centered**2), 0, 5
        )
        slope[ii] = exponent
        physical = base[train, 0] * ratio[train] ** exponent
        physical_test = base[ii, 0] * ratio[ii] ** exponent
        result["powerlaw"][ii, 0] = np.clip(physical_test, low[0], high[0])
        labels = np.column_stack([truth[train] - base[train], truth[train, 0] - physical])
        for alpha in [10, 100]:
            adj = ridge(x[train], labels, w, x[ii], alpha)
            result[f"delta_{alpha}"][ii] = np.clip(base[ii] + adj[:, :2], low, high)
            result[f"physics_{alpha}"][ii, 0] = np.clip(physical_test + adj[:, 2], low[0], high[0])

        # В обучении второго этапа используются прогнозы первого этапа по прошлым данным.
        def augment(j, acc=result["delta_100"], a=x, b=base):
            return np.column_stack([a[j], acc[j, 0] - b[j, 0]])

        corr = ridge(augment(train), labels[:, 1], w, augment(ii), 100)
        cascade[ii, 1] = np.clip(base[ii, 1] + corr, low[1], high[1])
    result["cascade"] = cascade
    keep = d.loc[idx, "week"].values >= 6
    frame = pd.DataFrame({"dv": dv[keep], "exponent": slope[keep]}, index=idx[keep])
    for key, v in result.items():
        for j, t in enumerate(TARGETS):
            if (j == 1 and key.startswith(("physics", "powerlaw"))) or (
                j == 0 and key == "cascade"
            ):
                continue
            frame[t + "_" + key] = v[keep, j]
    assert np.isfinite(frame.values).all()
    return frame


def bank_main(data):
    f = fit(data)
    original = pd.read_parquet(OUT / "regimes.parquet")
    assert original.index.equals(f.index)
    w = f.dv**2 / (f.dv**2 + 0.25)
    for t in TARGETS:
        f[t + "_control"] = w * original[t] + (1 - w) * f[t + "_mean60"]
    f.to_parquet(OUT / "last_bank.parquet")
    print(f.shape)


COMPONENTS = ["mean60", "median_60", "kalman_0.001", "delta_100", "control"]


def combine(f, actual):
    v = f[COMPONENTS]
    out = pd.DataFrame({"equal": v.mean(axis=1)})
    ok = actual.notna()
    errors = v[ok].sub(actual[ok], axis=0) ** 2
    cut = f.index.floor("h") - pd.Timedelta(hours=3)
    pos = errors.index.searchsorted(cut) - 1
    assert (errors.index[pos[pos >= 0]] < cut[pos >= 0]).all()
    for window in (1440, 10080):
        risk = errors.rolling(window, min_periods=60).mean().values[np.maximum(pos, 0)]
        risk[pos < 0] = np.nan
        w = 1 / (risk + 1e-6)
        w[~np.isfinite(w).all(axis=1)] = 1
        out[f"adaptive_{window}"] = (w * v.values).sum(1) / w.sum(1)
    return out


def select(f):
    methods = [c for c in f if c not in ["week", "actual"]]
    selection = []
    pieces = []
    valid = f.dropna(subset=["actual"])
    for end, stop in WINDOWS:
        fit, rank, _ = split(valid, end, stop)
        assert valid.index[fit].max() + pd.Timedelta(hours=3) < valid.index[rank].min()
        test = f[(f.week > end) & (f.week <= stop)].copy()
        assert valid.index[rank].max() + pd.Timedelta(hours=3) < test.index.min()
        scores = [
            np.sqrt(valid.loc[mask, methods].sub(valid.actual[mask], axis=0).pow(2).mean())
            for mask in [fit, rank]
        ]
        shortlist = []
        for family in sorted({k.split("_")[0] for k in methods}):
            group = [m for m in methods if m.split("_")[0] == family]
            shortlist.append(scores[0][group].idxmin())
        winner = scores[1][shortlist].idxmin()
        for m in methods:
            selection.append(
                {
                    "end": end,
                    "method": m,
                    "fit": scores[0][m],
                    "rank": scores[1][m],
                    "shortlisted": m in shortlist,
                    "selected": m == winner,
                    "fit_end": valid.index[fit].max(),
                    "rank_start": valid.index[rank].min(),
                    "rank_end": valid.index[rank].max(),
                    "test_start": test.index.min(),
                }
            )
        test["chosen"] = test[winner]
        pieces.append(test)
    return pd.concat(pieces), selection


def minute(d):
    bank = pd.read_parquet(OUT / "last_bank.parquet")
    b = d.loc[bank.index]
    scores = []
    choices = []
    pairs = []
    weekly = []
    stress = []
    for t in TARGETS:
        f = bank.filter(regex="^" + t + "_").copy()
        f.columns = f.columns.str.removeprefix(t + "_")
        labels = b[t].where(b.steady)
        f = f.join(combine(f, labels)).assign(actual=labels, week=b.week)
        p, selection = select(f)
        choices.extend(dict(target=t, **s) for s in selection)
        assert np.isfinite(p.chosen).all()
        p.to_parquet(OUT / f"last_{t}.parquet")
        true = d.loc[p.index, t]
        for label, ok in [
            ("measured", true.notna()),
            ("positive", true > 0),
            ("steady", p.actual.notna()),
        ]:
            stress.append(dict(target=t, subset=label, **metrics(true[ok], p.chosen[ok])))
        g = p.dropna(subset=["actual"]).copy()
        prev = pd.read_parquet(OUT / f"{t}_comparison.parquet")
        assert g.index.equals(prev.index) and len(g) == 193267
        np.testing.assert_allclose(g.mean60, prev.mean60)
        np.testing.assert_allclose(
            g.control,
            g.mean60
            + (pd.read_parquet(OUT / "regimes.parquet").loc[g.index, t] - g.mean60)
            * prev.dv**2
            / (prev.dv**2 + 0.25),
        )
        for key in ["optimized", "regimes_smooth"]:
            g[key] = prev[key]
        for m in g.drop(columns=["actual", "week"]):
            err = (g[m] - g.actual) / g.actual
            episodes = runs(err)
            scores.append(
                dict(
                    target=t,
                    method=m,
                    episodes60=(episodes >= 60).sum(),
                    max_duration=episodes.max(),
                    **metrics(g.actual, g[m]),
                )
            )
        for ref in ["mean60", "optimized", "regimes_smooth"]:
            pairs.append(
                dict(target=t, reference=ref, **compare(g.actual, g.chosen, g[ref], g.week))
            )
        for week, z in g.groupby("week"):
            for m in ["chosen", "mean60", "optimized", "regimes_smooth"]:
                weekly.append(dict(target=t, week=week, method=m, **metrics(z.actual, z[m])))
    for label, rows in [
        ("scores", scores),
        ("choices", choices),
        ("pairs", pairs),
        ("weekly", weekly),
        ("stress", stress),
    ]:
        pd.DataFrame(rows).to_csv(OUT / f"last_{label}.csv", index=False)
    print(pd.DataFrame(scores).pivot(index="method", columns="target", values="rmse").round(2))
    print(pd.DataFrame(choices).query("selected")[["target", "end", "method"]])
    print(pd.DataFrame(pairs).round(2))


def verify():
    d = pd.read_parquet(AUD / "inputs.parquet")
    bank = pd.read_parquet(OUT / "last_bank.parquet")
    rows = pd.read_csv(OUT / "last_choices.csv")
    stats = pd.read_csv(OUT / "last_scores.csv")
    checks = 0
    for target in TARGETS:
        allp = pd.read_parquet(OUT / f"last_{target}.parquet")
        g = allp.dropna(subset=["actual"])
        prev = pd.read_parquet(OUT / f"{target}_comparison.parquet")
        assert g.index.equals(prev.index) and g.index.equals(d.index[d.steady & (d.week > 13)])
        for row in stats[stats.target == target].itertuples():
            src = g if row.method in g else prev
            e = src[row.method] - g.actual
            np.testing.assert_allclose(
                [
                    np.linalg.norm(e) / np.sqrt(len(e)),
                    e.abs().mean(),
                    100 * (e / g.actual).abs().mean(),
                ],
                [row.rmse, row.mae, row.mape],
            )
            checks += 1
        for end, stop in WINDOWS:
            p = rows[(rows.target == target) & (rows.end == end)]
            assert p.selected.sum() == 1
            assert (
                p[p.shortlisted].sort_values("rank").iloc[0].method == p[p.selected].iloc[0].method
            )
            test = g[(g.week > end) & (g.week <= stop)]
            np.testing.assert_allclose(test.chosen, test[p[p.selected].iloc[0].method])
            for dt in test.index[[0, len(test) // 2, -1]]:
                cut = dt.floor("h") - pd.Timedelta(hours=3)
                actual = d.loc[d.steady & (d.index < cut), target].astype(float)
                np.testing.assert_allclose(actual.tail(60).mean(), test.loc[dt, "mean60"])
                history = actual[actual.index.isin(bank.index)]
                cols = [target + "_" + k for k in COMPONENTS]
                for n in [1440, 10080]:
                    y = history.tail(n)
                    mse = bank.loc[y.index, cols].sub(y, axis=0).pow(2).mean().values
                    recomputed = np.average(bank.loc[dt, cols], weights=1 / (mse + 1e-6))
                    np.testing.assert_allclose(recomputed, test.loc[dt, f"adaptive_{n}"], rtol=1e-9)
                    checks += 1
    print("Checks:", checks)

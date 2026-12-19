"""Устойчивость оценки без измерений мощности внутри расчётного периода."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .common import AUD, FEATURES, WINDOWS
from .physics import DAY, OUT, read_noon, stats
from .trials import BARE, GEOM, PSV, curve, sea_curves
from .weather_only import GAP, START, compare, design

CORE = ["cube", "air", "sea", "front"]
WAVE = ["cube", "air", "swell", "windsea", "front", "length", "meet"]
INNER = [(3, 6), (6, 9), (9, 13), (13, 17), (17, 21), (21, 26), (26, 30), (30, 34), (34, 39)]


def loading(j, idx, delay=3):
    assert delay >= 3 and j.index.is_monotonic_increasing and j.index.is_unique
    z = j[["draft", "Fwd Draft", "Aft Draft", "disp"]].copy()
    ends = (z["Fwd Draft"] + z["Aft Draft"]) / 2
    ok = (ends - z.draft).abs().le(0.5) & (z["Aft Draft"] - z["Fwd Draft"]).abs().le(5)
    mass = (z.disp / (6200 * z.draft) - 1).abs() <= 0.20
    # В пределах последних трёх дат используем только согласованные записи.
    dep = z.draft.where(ok & mass)
    recent = dep.ffill(limit=2)
    jump = (dep - dep.shift().ffill(limit=2)).abs().ge(2)
    changed = jump.rolling(3, min_periods=1).max().eq(1)
    reliable = dep.notna() & ~changed
    out = pd.DataFrame({"lag": z.draft, "filtered": recent, "reliable": reliable, "jump": jump})
    return out.reindex(idx.normalize() - delay * DAY).set_axis(idx)


def trial(v, t):
    power = []
    for tab, levels in ((PSV, GEOM[:, 0]), (BARE, GEOM[:, 0]), (sea_curves(), [6.4, 12.2])):
        power.append(curve(v, t, tab, np.array(levels))[0])
    return np.mean(power, axis=0)


def features(d, j, delay=3):
    r = d[FEATURES].astype(float)
    x = design(r)["phys15"]
    assert r.wave_t.gt(0).all()
    g = 9.81
    period = r.wave_t
    length = g * period**2 / (2 * np.pi)
    # Глубокая вода, нулевой угол принят встречным.
    encounter = (1 / period + (r.stw * 1852 / 3600) * r.wave_cos / length).abs()
    h = r.wave_h**2 * (1 + r.wave_cos)
    z = pd.DataFrame(
        {
            "swell": r.swell_h**2,
            "windsea": (r.wave_h_mb**2 - r.swell_h**2).clip(lower=0),
            "length": h * length / 217,
            "meet": h * encounter,
            "short": h / (1 + length / 217),
            "height": r.wave_h_mb,
            "direction": r.wave_h * (1 + r.wave_cos),
        }
    )
    v = np.cbrt(x.cube)
    x = x.join(z.rolling("15min").mean().mul(v, axis=0))
    x["calm_air"] = x.air - x.cube
    x["segment"] = x.index.to_series().diff().gt(DAY).cumsum()
    x["day"] = (x.index - START) / DAY
    load = loading(j, d.index, delay)
    x["light"] = load.filtered.le(8)
    x["stable"] = load.reliable.eq(True)
    x["transition"] = load.jump.eq(True)
    x["draft"] = load.lag
    x["weather"] = trial(v.to_numpy(), np.full(len(v), 12.2))
    x["journal"] = trial(v.to_numpy(), load.lag.fillna(12.2).to_numpy())
    x["verified"] = trial(v.to_numpy(), load.filtered.fillna(12.2).to_numpy())
    x["verified"] = x.verified.where(x.stable, x.weather)
    # Меньший вес кривых при удалении от испытаний и сильном волнении.
    fr = v * (1852 / 3600) / np.sqrt(217 * g)
    dist = np.maximum(12.42 - v, 0) + np.maximum(v - 15.06, 0)
    x["alpha"] = (0.5 / (1 + (dist / 4) ** 2 + (x.sea / v) / 16 + ((fr - 0.15) / 0.1) ** 2)).clip(
        0.15, 0.5
    )
    x["weather_gate"] = (0.5 / (1 + (x.sea / v) / 16)).clip(0.15, 0.5)
    x["safe_gate"] = 0.5 / (1 + (x.sea / v) / 16 + (dist / 4) ** 2)
    return x


def fit_block(d, x, end, stop, purge=False):
    boundary = START + 7 * DAY * end
    ix = d.index[d.week.between(end + 1, stop)]
    assert len(ix)
    train = d.index[d.index < boundary - GAP][::5]
    train = train[d.steady.loc[train].values]
    if purge:
        train = train[x.segment.loc[train].values < x.segment.loc[ix[0]]]
    assert train.max() + GAP < ix.min()
    a = x.loc[train]
    b = x.loc[ix]
    y = d.power.loc[train].astype(float)

    def fit(cols, mask=None):
        data = a if mask is None else a[mask]
        beta = nnls(data[cols].values, y.loc[data.index].values)[0]
        return (b[cols] @ beta).clip(lower=0)

    p = pd.DataFrame(index=ix)
    p["base"] = fit(CORE)
    p["wave"] = fit(WAVE)
    p["period"] = fit(["cube", "air", "sea", "short", "meet"])
    p["linear_height"] = fit(["cube", "air", "height", "direction"])
    p["air"] = fit(["cube", "calm_air", "sea", "front"])
    # Линейный тренд удельной мощности после вычитания вклада погоды.
    coef = nnls(a[CORE].values, y.values)[0]
    k = ((y - a[CORE[1:]] @ coef[1:]) / a.cube).groupby(d.week.loc[train]).median()
    k = k[(d.week.loc[train].value_counts().reindex(k.index) >= 100)]
    # При недостатке данных для оценки изменения оставляем исходный коэффициент.
    slope, intercept = (
        np.polyfit(k.index.to_numpy(), k.values, 1) if len(k) >= 2 else (0.0, coef[0])
    )
    projected = np.clip(
        intercept + slope * np.minimum(b.day / 7 + 0.5, end + 4), 0.8 * coef[0], 1.2 * coef[0]
    )
    p["trend"] = (p.base + b.cube * (projected - coef[0])).clip(lower=0)
    p["regime"] = p.base
    for light in [True, False]:
        use = (a.light == light) & a.stable
        if use.sum() >= 500:
            take = (b.light == light) & b.stable
            p.loc[take, "regime"] = fit(CORE, use)[take]
    for key, source in [("w", "weather"), ("j", "journal"), ("q", "verified")]:
        p[key + "_half"] = (p.base + b[source]) / 2
        p[key + "_weight"] = p.base + (b[source] - p.base) * b.alpha
        for model in ["wave", "period", "linear_height", "air", "trend"]:
            p[key + "_" + model] = (p[model] + b[source]) / 2
        p[key + "_joint"] = p.wave + (b[source] - p.wave) * b.alpha
        p[key + "_mid"] = (p[key + "_wave"] + p[key + "_joint"]) / 2
        p[key + "_storm"] = p.wave + (b[source] - p.wave) * b.weather_gate
        p[key + "_safe"] = p.wave + (b[source] - p.wave) * b.safe_gate
        p[key + "_ensemble"] = (p[key + "_joint"] + p[key + "_trend"] + p[key + "_wave"]) / 3
    p["q_regime"] = (p.regime + b.verified) / 2
    assert np.isfinite(p).all().all()
    return p, {"end": end, "slope": slope, "n": len(train), "last": train.max()}


def prequential(d, x):
    return pd.concat([fit_block(d, x, *bounds)[0] for bounds in INNER])


def calibrate(d, prior, test, end):
    t = START + 7 * DAY * end
    hist = prior[prior.index < t - GAP]
    hist = hist[d.steady.loc[hist.index]]
    assert hist.index.max() + GAP < test.index.min()
    y = d.power.loc[hist.index]
    chunks = (d.week.loc[hist.index] - 1) // 4
    rmse = hist.sub(y, axis=0).pow(2).groupby(chunks).mean().pow(0.5)
    picks = []
    for group in ["w", "j"]:
        cols = [
            k for k in hist if k.startswith("w_") or (group == "j" and k.startswith(("j_", "q_")))
        ]
        winner = rmse[cols].max().idxmin()
        test[group + "_minimax"] = test[winner]
        picks.append({"end": end, "group": group, "choice": winner, "worst": rmse[winner].max()})
        # Квантиль прошлых абсолютных ошибок для фиксированного алгоритма.
        for key in [
            group + "_" + k
            for k in ("half", "wave", "linear_height", "mid", "storm", "joint", "safe", "ensemble")
        ]:
            q = np.quantile((hist[key] - y).abs(), 0.90, method="higher")
            test[key + "_radius"] = q
    for key in ["q_mid", "q_ensemble"]:
        test[key + "_radius"] = np.quantile((hist[key] - y).abs(), 0.90, method="higher")
    return test, picks


def run(d, x, mode, prior):
    predictions = []
    meta = []
    picks = []
    for end, stop in [(13, 53)] if mode == "frozen" else WINDOWS:
        pred, row = fit_block(d, x, end, stop, mode == "purge")
        meta.append(row)
        if mode != "purge":
            pred, chosen = calibrate(d, prior, pred, end)
            picks.extend(chosen)
        predictions.append(pred)
    return pd.concat(predictions), meta, picks


def summary(d, p, mode):
    rows = []
    for end, stop in [(0, 53), *WINDOWS]:
        b = d[d.week.between(max(end, 13) + 1, stop) & d.steady]
        y = b.power.astype(float)
        for k in p:
            if k.endswith("_radius"):
                continue
            v = p.loc[y.index, k]
            ref = "j_half" if k.startswith(("j_", "q_")) or k == "regime" else "w_half"
            row = {"mode": mode, "method": k, "end": end, **stats(y, v)}
            if k + "_radius" in p:
                radius = p.loc[y.index, k + "_radius"]
                row.update(
                    {
                        "cover": 100 * ((v - y).abs() <= radius).mean(),
                        "width": (radius + np.minimum(radius, v)).mean(),
                    }
                )
            if not end:
                row.update(compare(y, v, p.loc[y.index, ref], b.week))
                row["weekly_abs_bias"] = (v - y).groupby(b.week).mean().abs().mean()
            rows.append(row)
    return rows


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    j = read_noon()
    x = features(d, j)
    prior = prequential(d, x)
    rows = []
    meta = []
    picks = []
    for mode in ["blocks", "frozen", "purge"]:
        p, info, chosen = run(d, x, mode, prior)
        assert p.index.equals(d.index[d.week > 13])
        if mode != "purge":
            old = pd.read_parquet(
                OUT / f"trials_{mode}.parquet", columns=["plain", "w_blend", "j_blend"]
            )
            np.testing.assert_allclose(p[["base", "w_half", "j_half"]], old, atol=1e-6)
        rows += summary(d, p, mode)
        meta.extend([{"mode": mode, **r} for r in info])
        picks.extend([{"mode": mode, **r} for r in chosen])
    pd.DataFrame(rows).to_csv(OUT / "stability.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / "trends.csv", index=False)
    pd.DataFrame(picks).to_csv(OUT / "choices_stability.csv", index=False)


if __name__ == "__main__":
    main()

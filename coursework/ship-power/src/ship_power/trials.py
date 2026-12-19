"""Оценка мощности по испытаниям без обновления по мощности внутри блока."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, nnls
from sklearn.ensemble import HistGradientBoostingRegressor

from .common import AUD, FEATURES, WINDOWS
from .physics import DAY, OUT, SEED, read_noon, stats
from .weather_only import GAP, START, compare, design, labels

# Аппроксимации P_D / v^3 по таблицам на с. 12–13 отчёта бассейна.
# Порядок: балласт, тяжёлый балласт, проектная и предельная осадки.
GEOM = np.array(
    [[6.4, 214.86, 8225], [6.9, 217.91, 8485], [12.2, 220.70, 11044], [14.25, 220.70, 11985]]
)
PSV = np.array(
    [
        [12, 16, 0.3830653, 0.5178934, 1.8408693],
        [12, 16, 0.4706948, 0.4121934, 1.9319432],
        [11.5, 15.5, 1.1966644, 0.172887, 2.1733674],
        [11, 15, 0.7343601, 0.3771904, 2.5614068],
    ]
)
BARE = np.array(
    [
        [12, 16, 0.4930632, 0.4233678, 1.9626679],
        [12, 16, 0.1246717, 0.5307797, 2.0514635],
        [11.5, 15.5, 1.0620848, 0.2536758, 2.3109876],
        [11, 15, 0.7846987, 0.3417347, 2.6664017],
    ]
)


# Приближённые координаты маркеров двух серий Measured value, 791 x 838 пикселей.
def sea_curves(delta=0):
    rows = []
    for xs, ys in [([277, 413, 531], [588, 504, 416]), ([218, 365, 475], [588, 502, 415])]:
        v = 11 + (np.array(xs) - 81.5) * 7 / (758.8 - 81.5)
        p = (753.6 - np.array(ys) - delta) * 17000 / (753.6 - 19.5)
        rows.append([v.min(), v.max(), *np.polyfit((v / 13) ** 2 - 1, p / v**3, 2)])
    return np.array(rows)


def curve(v, depth, table, levels):
    # За границами скорости сохраняем крайнее P_D/v³, не продолжаем полином.
    q = np.clip(depth, levels[0], levels[-1])
    i = np.searchsorted(levels, q, side="right").clip(1, len(levels) - 1)
    w = (q - levels[i - 1]) / (levels[i] - levels[i - 1])

    def at(k):
        lo, hi, a, b, c = table[k].T
        z = (np.clip(v, lo, hi) / 13) ** 2 - 1
        return (a * z * z + b * z + c) * v**3, (v >= lo) & (v <= hi)

    left, l = at(i - 1)
    right, r = at(i)
    inside = (q == depth) & (l | (w == 1)) & (r | (w == 0))
    return left * (1 - w) + right * w, inside


def friction(v, depth, temp):
    # Таблица 3 MIT, солёность 35 г/кг, линейная интерполяция.
    nu = np.interp(temp, [0, 10, 20, 25, 30, 40], [18.54, 13.60, 10.50, 9.37, 8.42, 6.95]) * 1e-7
    length = np.interp(depth, GEOM[:, 0], GEOM[:, 1])
    area = np.interp(depth, GEOM[:, 0], GEOM[:, 2])
    u = v * 1852 / 3600
    re = u * length / nu
    fr = u / np.sqrt(9.81 * length)
    if np.any(re <= 100) or not np.isfinite(re).all():
        raise ValueError("Недопустимый режим для линии трения ITTC")
    cf = 0.075 / (np.log10(re) - 2) ** 2
    scale = 0.5 * 1025 * area * u**3 / 1000
    return scale * cf, scale * fr**2


def inputs(d, j, delay=3):
    assert delay >= 3
    x = design(d[FEATURES])["phys15"]
    v = np.cbrt(x.cube.to_numpy())
    temp = d.sst.rolling("15min").mean().to_numpy()
    a = j[["draft", "disp", "Fwd Draft", "Aft Draft"]].reindex(d.index.normalize() - delay * DAY)
    a.index = d.index
    trim = a["Aft Draft"] - a["Fwd Draft"]
    # Отбрасываем несогласованные записи без заполнения из будущего.
    valid = ((a["Aft Draft"] + a["Fwd Draft"]) / 2 - a.draft).abs() <= 0.5
    trim = trim.where(valid & (trim.abs() <= 5), 0)
    disp = a.disp.where((a.disp / (a.draft * 6200) - 1).abs() <= 0.2)
    x["trim"] = x.cube * trim / 5
    x["mass"] = x.cube * (disp.fillna(60000) - 60000) / 30000
    x["depth"] = x.cube * (a.draft.fillna(10) - 10) / 5
    x["valid"] = a.draft.notna()
    for prefix, t in [("w", np.full(len(v), 12.2)), ("j", a.draft.fillna(12.2).to_numpy())]:
        x[prefix + "cf"], x[prefix + "fr"] = friction(v, t, temp)
        for k, tab, levels in [
            ("tank", PSV, GEOM[:, 0]),
            ("bare", BARE, GEOM[:, 0]),
            ("sea", sea_curves(), [6.4, 12.2]),
        ]:
            x[prefix + k], x[prefix + k + "in"] = curve(v, t, tab, np.array(levels))
    return x


def solve(a, y, week, mode):
    if mode == "mean":
        scale = np.sqrt(4 * len(y))
        a = np.vstack([a, scale * a.mean(axis=0)])
        y = np.r_[y, scale * y.mean()]
    if mode in ("week", "robust"):
        weeks, ix, count = np.unique(week, return_inverse=True, return_counts=True)
        if mode == "week":
            scale = np.sqrt(4 * len(y) / len(weeks))
            a = np.vstack(
                [a, scale * np.array([a[ix == k].mean(axis=0) for k in range(len(weeks))])]
            )
            y = np.r_[y, scale * np.bincount(ix, weights=y) / count]
        else:
            weights = np.ones(len(weeks))
            for _ in range(5):
                s = np.sqrt(weights[ix] / count[ix])
                beta = nnls(a * s[:, None], y * s)[0]
                loss = np.bincount(ix, weights=(a @ beta - y) ** 2) / count
                weights = 1 + loss / loss.mean().clip(1e-9)
            return beta
    return nnls(a, y)[0]


WEATHER = ["air", "sea", "front"]


def run_block(d, x, end, stop):
    t = START + end * 7 * DAY
    y = labels(d, t)
    idx = d.index[d.week.between(end + 1, stop)]
    assert y.index.max() + GAP < idx.min()
    out = pd.DataFrame(index=idx)

    def fit(cols, offset=None, mode="plain", load=False):
        target = y[x.valid.loc[y.index]] if load else y
        tr = x.loc[target.index]
        test = x.loc[idx]
        actual = target.to_numpy() - (tr[offset].to_numpy() if offset else 0)
        beta = solve(tr[cols].values, actual, d.week.loc[target.index].values, mode)
        return test[cols].values @ beta + (test[offset].values if offset else 0)

    for mode in ("plain", "mean", "week", "robust"):
        out[mode] = fit(["cube", *WEATHER], mode=mode)
    for prefix in ("w", "j"):
        load = prefix == "j"
        out[prefix + "_ittc"] = fit([prefix + "cf", prefix + "fr", *WEATHER], load=load)
        for name in ("tank", "bare", "sea"):
            key = prefix + name
            out[key + "_raw"] = x.loc[idx, key]
            out[key + "_weather"] = fit(WEATHER, key, load=load)
            out[key + "_scale"] = fit([key, *WEATHER], load=load)
        # Среднее двух оценок плюс поправка на изменение трения.
        key = prefix + "ref"
        out[key] = fit(WEATHER, key, load=load)
        cols = [key, *WEATHER, prefix + "cf", prefix + "fr"]
        if load:
            cols += ["depth", "mass", "trim"]
        target = y[x.valid.loc[y.index]] if load else y
        tr = x.loc[target.index]
        model = HistGradientBoostingRegressor(
            max_iter=80,
            max_leaf_nodes=12,
            min_samples_leaf=100,
            random_state=SEED,
            learning_rate=0.05,
            early_stopping=False,
        )
        model.fit(tr[cols], target - tr[key])
        out[key + "_ml"] = x.loc[idx, key] + model.predict(x.loc[idx, cols])
    for key, extra in [
        ("control", []),
        ("depth", ["depth"]),
        ("mass", ["mass"]),
        ("trim", ["trim"]),
        ("joint", ["depth", "mass", "trim"]),
    ]:
        # Знак добавки к кубической модели свободен.
        cols = ["cube", *WEATHER]
        target = y[x.valid.loc[y.index]]
        train = x.loc[target.index]
        test = x.loc[idx]

        matrix = cols + extra
        beta = lsq_linear(
            train[matrix].values,
            target.values,
            bounds=([0] * 4 + [-np.inf] * len(extra), np.inf),
            method="bvls",
        ).x
        out["j_" + key] = test[matrix].values @ beta
    for prefix in ("w", "j"):
        calm = out[[prefix + n + "_raw" for n in ("tank", "bare", "sea")]].mean(axis=1)
        out[prefix + "_blend"] = (out.plain.clip(lower=0) + calm) / 2
        inside = x.loc[idx, prefix + "tankin"] & x.loc[idx, prefix + "seain"]
        out[prefix + "_strict"] = out[prefix + "_blend"].where(inside, out.plain)
        out[prefix + "_tank_only"] = (
            out.plain.clip(lower=0) / 2 + (out[prefix + "tank_raw"] + out[prefix + "bare_raw"]) / 4
        )
        out[prefix + "_friction_blend"] = (out[prefix + "ref"].clip(lower=0) + calm) / 2
    assert np.isfinite(out).all().all()
    return out.clip(lower=0)


def bank(d, j, delay=3):
    x = inputs(d, j, delay)
    v = np.cbrt(x.cube.to_numpy())
    for k in ["w", "j"]:
        depth = 12.2 if k == "w" else (x.depth / x.cube * 5 + 10).where(x.valid, 12.2).to_numpy()
        ref = friction(v, depth, 15)[0]
        x[k + "ref"] = (x[k + "tank"] + x[k + "sea"]) / 2 + (x[k + "cf"] - ref) / 0.7
    return x


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    j = read_noon()
    x = bank(d, j)
    rows = []
    for mode, ranges in [("blocks", WINDOWS), ("frozen", [(13, 53)])]:
        all_p = pd.concat([run_block(d, x, *bounds) for bounds in ranges])
        assert all_p.index.equals(d.index[d.week > 13])
        p = all_p.loc[d.steady.loc[all_p.index]]
        if mode == "blocks":
            np.testing.assert_allclose(
                p.plain, pd.read_parquet(OUT / "matched.parquet").NNLS, atol=1e-6
            )
        for k in p:
            for end, stop in [(0, 53), *WINDOWS]:
                sub = p if not end else p[d.week.loc[p.index].between(end + 1, stop)]
                y = d.power.loc[sub.index]
                row = {"mode": mode, "method": k, "end": end, **stats(y, sub[k])}
                if not end:
                    row.update(compare(y, sub[k], sub.plain, d.week.loc[p.index]))
                    row["weekly_abs_bias"] = (
                        (sub[k] - y).groupby(d.week.loc[p.index]).mean().abs().mean()
                    )
                rows.append(row)
        all_p.to_parquet(OUT / f"trials_{mode}.parquet")
    pd.DataFrame(rows).to_csv(OUT / "trial_scores.csv", index=False)
    print("Таблица ошибок", OUT / "trial_scores.csv")


if __name__ == "__main__":
    main()

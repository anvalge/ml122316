"""Проверка поправок к систематической ошибке мощности."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor

from .common import AUD, FEATURES, WINDOWS
from .physics import DAY, OUT, SEED, delayed_draft, forward_power, read_noon, stats
from .weather_only import GAP, START, compare, design, labels


def past_error(error, times, days):
    """Интервал [t − 3 ч − days, t − 3 ч), без повторного использования поправок."""
    assert error.index.is_monotonic_increasing and error.index.is_unique
    right = error.index.searchsorted(times - GAP)
    left = error.index.searchsorted(times - GAP - days * DAY)
    sums = np.r_[0.0, np.cumsum(error.to_numpy(dtype=float))]
    return np.divide(
        sums[right] - sums[left], right - left, out=np.zeros(len(times)), where=right > left
    )


def fit(x, y, weights=None):
    a = x.loc[y.index].to_numpy()
    b = y.to_numpy()
    if weights is not None:
        w = np.sqrt(weights)
        a, b = a * w[:, None], b * w
    return nnls(a, b)[0]


def block(d, x, lag, forward, end, stop):
    t = START + pd.Timedelta(weeks=end)
    y = labels(d, t)
    test = x.loc[d.week.between(end + 1, stop)]
    assert y.index.max() + GAP < test.index.min()
    out = pd.DataFrame(index=test.index)
    out["base"] = (test @ fit(x, y)).clip(lower=0)

    hist = forward.loc[forward.index < t - GAP]
    hist = hist[d.steady.loc[hist.index]]
    err = hist - d.power.loc[hist.index]
    out["fixed28"] = out.base - past_error(err, pd.DatetimeIndex([t]), 28)[0]
    weights = np.exp2(((y.index - t) / DAY).to_numpy() / 30)
    out["weighted30"] = test @ fit(x, y, weights)
    out["split"] = out.base
    for light in (True, False):
        mask = lag <= 8 if light else lag > 8
        train = y[mask.loc[y.index]]
        idx = test.index[mask.loc[test.index]]
        if len(train) >= 500:
            out.loc[idx, "split"] = test.loc[idx] @ fit(x, train)
    # Обучаем поправку только на ошибках прогнозов из предыдущих блоков.
    sub = err.iloc[::5]
    model = HistGradientBoostingRegressor(
        max_iter=80,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        learning_rate=0.05,
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(x.loc[sub.index], sub)
    out["residual"] = out.base - model.predict(test)
    return out.clip(lower=0)


def predict(d, j):
    x = design(d[FEATURES])["phys15"]
    lag = delayed_draft(j, d.index)
    forward = forward_power(d, x)
    out = pd.concat([block(d, x, lag, forward, *bounds) for bounds in WINDOWS])
    np.testing.assert_allclose(out.base, forward.loc[out.index], atol=1e-6)
    valid = forward[d.steady.loc[forward.index]]
    err = valid - d.power.loc[valid.index]
    out["rolling7"] = (out.base - past_error(err, out.index, 7)).clip(lower=0)
    return out


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    j = read_noon()
    pred = predict(d, j)
    p = pred[d.steady.loc[pred.index]].copy()
    old = pd.read_parquet(OUT / "matched.parquet")
    assert old.index.equals(p.index)
    np.testing.assert_allclose(p.base, old.NNLS, atol=1e-6)
    p["draft"] = old.draft
    rows = []
    for key in p:
        for period in [0, 13, 26, 39]:
            part = p if period == 0 else p[old.period == period]
            y = old.actual.loc[part.index]
            row = {"method": key, "period": period, **stats(y, part[key])}
            if not period:
                row.update(compare(y, part[key], part.base, d.week.loc[part.index]))
                row["weekly_abs_bias"] = (
                    (part[key] - y).groupby(d.week.loc[part.index]).mean().abs().mean()
                )
            rows.append(row)
    result = pd.DataFrame(rows)
    original = forward_power(d, design(d[FEATURES])["phys15"])
    for end, stop in WINDOWS:
        t = START + pd.Timedelta(weeks=end)
        cut = t + pd.Timedelta(weeks=5)
        poison = d.copy()
        poison.loc[t - GAP :, ["power", "fuel"]] = -1e8
        poison.loc[t - GAP :, "steady"] = False
        poison.loc[cut:, FEATURES] = 0
        changed = j.copy()
        changed.loc[cut - 3 * DAY :, "draft"] = 999
        # До конца блока проверяем отсутствие влияния его ответов на замороженные модели.
        x = design(poison[FEATURES])["phys15"]
        f = original.copy()
        f.loc[f.index >= t - GAP] = 1e9
        test = block(poison, x, delayed_draft(changed, d.index), f, end, stop)
        idx = test.index[test.index < cut]
        pd.testing.assert_frame_equal(test.loc[idx], pred.loc[idx, test.columns])
    history = original[d.steady.loc[original.index]]
    delayed = (history - d.power.loc[history.index]).shift(freq=GAP)
    timeline = delayed.index.union(pred.index)
    correction = delayed.reindex(timeline).rolling("7D", closed="left").mean()
    expected = (pred.base - correction.loc[pred.index].fillna(0)).clip(lower=0)
    np.testing.assert_allclose(pred.rolling7, expected, atol=1e-6)
    result.to_csv(OUT / "bias_checks.csv", index=False)
    print(result[result.period == 0].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

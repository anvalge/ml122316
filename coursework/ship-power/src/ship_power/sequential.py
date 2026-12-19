import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .common import TARGETS
from .data import WEATHER


def design(d, cols):
    x = d[cols].to_numpy(float, copy=True)
    x[:, 0] = np.log(x[:, 0])
    return x


def reservoir(d, seed, memory=True):
    x = design(d, WEATHER)
    ref = x[d.week <= 4]
    z = (x - ref.mean(0)) / ref.std(0)
    rng = np.random.default_rng(seed)
    win = rng.normal(size=(x.shape[1], 20)) * 0.22
    w = rng.normal(size=(20, 20))
    w *= 0.85 / max(abs(np.linalg.eigvals(w)))
    u = z @ win
    if not memory:
        return np.column_stack([x, np.tanh(u)])
    gaps = d.index.to_series().diff().ne(pd.Timedelta(minutes=1)).values
    states = np.empty_like(u)
    state = np.zeros(20)
    for i, reset in enumerate(gaps):
        if reset:
            state = np.tanh(u[i])
        else:
            state = 0.8 * state + 0.2 * np.tanh(u[i] + state @ w)
        states[i] = state
    return np.column_stack([x, states])


def predict(d, x, kind, clock, half, alpha, *, trace=None):
    # Время прогноза и состояние сети не зависят от текущих целевых значений.
    valid = np.flatnonzero(d.steady.to_numpy())[::5]
    dates = d.index[valid]
    truth = d[TARGETS].to_numpy(float)
    y = np.log(truth[valid])
    offset = np.zeros(len(d))
    if kind.startswith("soft"):
        offset = 3 * x[:, 0]
        y[:, 0] -= offset[valid]
    xx = x[valid]
    features = np.column_stack([xx, y, np.ones(len(y))])
    state = np.zeros((features.shape[1],) * 2)
    prev = dates[0]
    start = 0
    res = np.full((len(d), 2), np.nan)
    lo = np.minimum.accumulate(truth[valid], axis=0)
    hi = np.maximum.accumulate(truth[valid], axis=0)
    blocks = (
        d.index.floor("h")
        if clock == "hour"
        else d.index.normalize() - pd.to_timedelta(d.index.day_of_week, unit="D")
    )
    for date, ii in d.groupby(blocks).indices.items():
        if d.week.iloc[ii[0]] < 6:
            continue
        cutoff = date - pd.Timedelta(hours=3)
        n = dates.searchsorted(cutoff)
        assert n and dates[n - 1] < cutoff
        if clock == "week":
            w = np.exp2((dates[:n] - date).total_seconds().to_numpy() / 86400 / half)
            w /= w.mean()
            scaler = StandardScaler().fit(xx[:n], sample_weight=w)
            z = scaler.transform(xx[:n])
            model = Ridge(alpha=alpha).fit(z, y[:n], sample_weight=w)
            v = model.predict(scaler.transform(x[ii]))
            if kind.startswith("soft"):
                slope = np.clip(model.coef_[0, 0] / scaler.scale_[0], -3, 0)
                reg = Ridge(alpha=alpha).fit(
                    z[:, 1:], y[:n, 0] - slope * xx[:n, 0], sample_weight=w
                )
                v[:, 0] = reg.predict(scaler.transform(x[ii])[:, 1:]) + slope * x[ii, 0]
        else:
            state *= np.exp2(-(date - prev).total_seconds() / 86400 / half)
            w = np.exp2((dates[start:n] - date).total_seconds().to_numpy() / 86400 / half)
            q = features[start:n]
            state += q.T @ (w[:, None] * q)
            prev = date
            start = n
            mu = state[:-1, -1] / state[-1, -1]
            cov = state[:-1, :-1] / state[-1, -1] - np.outer(mu, mu)
            gram = cov[:-2, :-2]
            lhs = gram + np.diag(gram.diagonal()) * (alpha / n)
            rhs = cov[:-2, -2:]
            beta = np.linalg.solve(lhs, rhs)
            if kind.startswith("soft"):
                beta[0, 0] = np.clip(beta[0, 0], -3, 0)
                beta[1:, 0] = np.linalg.solve(lhs[1:, 1:], rhs[1:, 0] - lhs[1:, 0] * beta[0, 0])
            v = mu[-2:] + (x[ii] - mu[:-2]) @ beta
            if trace is not None:
                trace[date] = (beta[:, 0].copy(), lo[n - 1, 0], hi[n - 1, 0])
        v[:, 0] += offset[ii]
        res[ii] = np.clip(np.exp(v), lo[n - 1], hi[n - 1])
    return res[d.week >= 6]


def stream(d, hours, half, alphas, *, delay=3, features=None, coefficients=None, slope_bounds=None):
    # Накопление взвешенных вторых моментов с константой в последнем столбце.
    x = design(d, WEATHER) if features is None else features
    p = x.shape[1]
    obs = np.column_stack([x, np.log(d[TARGETS].to_numpy(float)), np.ones(len(d))])
    moments = np.zeros((p + 3, p + 3))
    last = 0
    prev = d.index.min()
    forecasts = np.full((len(d), len(alphas), 2), np.nan)
    test = d[d.week >= 6]
    for date, idx in test.groupby(test.index.floor(f"{hours}h")).indices.items():
        stop = d.index.searchsorted(date - pd.Timedelta(hours=delay))
        if half:
            moments *= 2 ** (-(date - prev).total_seconds() / 86400 / half)
        sl = slice(last, stop, 5)
        v = obs[sl]
        w = (
            2 ** (-(date - d.index[sl]).total_seconds().to_numpy() / 86400 / half)
            if half
            else np.ones(len(v))
        )
        moments += v.T @ (v * w[:, None])
        last += 5 * len(v)
        prev = date
        assert d.index[last - 5] < date - pd.Timedelta(hours=delay)
        mu = moments[:-1, -1] / moments[-1, -1]
        cov = moments[:-1, :-1] / moments[-1, -1] - np.outer(mu, mu)
        xx = cov[:p, :p]
        penalty = np.diag(xx.diagonal()) / (last // 5)
        ii = idx + len(d) - len(test)
        for k, alpha in enumerate(alphas):
            beta = np.linalg.solve(xx + alpha * penalty, cov[:p, p:])
            if slope_bounds is not None:
                # Один ограниченный коэффициент. Остальные пересчитываем на границе.
                matrix = xx + alpha * penalty
                fixed = np.clip(beta[0], *slope_bounds)
                if np.any(fixed != beta[0]):
                    beta[0] = fixed
                    beta[1:] = np.linalg.solve(
                        matrix[1:, 1:], cov[1:p, p:] - matrix[1:, 0, None] * fixed
                    )
            if coefficients is not None:
                coefficients[date, k] = beta
            forecasts[ii, k] = np.exp((x[ii] - mu[:p]) @ beta + mu[p:])
    return forecasts[d.week >= 6]


def solve(lhs, rhs, bounds):
    beta = np.linalg.solve(lhs, rhs)
    if bounds is not None:
        slope = np.clip(beta[0, 0] + 3, *bounds) - 3
        beta[0, 0] = slope
        beta[1:, 0] = np.linalg.solve(lhs[1:, 1:], rhs[1:, 0] - lhs[1:, 0] * slope)
    return beta


def naive(d, idx, t):
    a = d[d.steady]
    cutoff = idx.floor("h") - pd.Timedelta(hours=3)
    pos = a.index.searchsorted(cutoff) - 1
    assert pos.min() >= 0 and (a.index[pos] < cutoff).all()
    y = a[t].astype(float)
    cols = {
        "last": y,
        "mean60": y.rolling(60, min_periods=1).mean(),
        "mean360": y.rolling(360, min_periods=1).mean(),
    }
    for h in [1, 6, 24]:
        cols[f"ewm{h}"] = y.ewm(times=y.index, halflife=pd.Timedelta(hours=h)).mean()
    f = pd.DataFrame({k: v.values[pos] for k, v in cols.items()}, index=idx)
    if t == "power":
        f["cube_last"] = f["last"] * (d.loc[idx, "stw"].values / a.stw.values[pos]) ** 3
    return f


def regimes(d):
    idx = d.index
    start = idx.floor("h") - pd.Timedelta(hours=3)
    end = idx.searchsorted(start)
    left = idx.searchsorted(start - pd.Timedelta(hours=24))
    ref = d.stw.rolling(60, min_periods=1).median().to_numpy()[np.maximum(end - 1, 0)]
    jump = np.abs(d.stw.to_numpy() - ref) >= 1.5
    sparse = end - left < 720
    return np.select(
        [sparse & jump, sparse, jump], ["sparse_jump", "sparse", "jump"], default="stable"
    )


def age_groups(idx):
    s = idx.to_series()
    start = s.where(s.diff() >= pd.Timedelta(hours=6)).ffill()
    age = (s - start).dt.total_seconds() / 3600
    return np.select([age < 3, age < 12, age < 24], ["0-3", "3-12", "12-24"], default="24+")


def quantiles(errors, idx, groups, test, levels, conditional):
    hours = test.floor("h")
    cut = hours - pd.Timedelta(hours=3)
    end = idx.searchsorted(cut)
    assert end.min() >= 10000 and (idx[end - 1] < cut).all()
    result = np.empty((len(test), len(levels)))
    for label in np.unique(groups):
        hist = np.flatnonzero(groups == label)
        positions = np.flatnonzero(groups[idx.get_indexer(test)] == label)
        stops, lookup = np.unique(end[positions], return_inverse=True)
        values = []
        for stop in stops:
            n = hist.searchsorted(stop)
            if conditional and n >= 600:
                sample = errors[hist[max(0, n - 10000) : n]]
            else:
                sample = errors[stop - 10000 : stop]
            ranks = np.ceil((len(sample) + 1) * levels).astype(int) - 1
            values.append(np.partition(sample, ranks)[ranks])
        if len(positions):
            result[positions] = np.array(values)[lookup]
    return result


def slopes(g):
    x = np.log(g.stw.astype(float))
    y = np.log(g.power.astype(float))
    dx = x - x.groupby(g.week).transform("mean")
    dy = y - y.groupby(g.week).transform("mean")
    sums = pd.DataFrame({"xy": dx * dy, "xx": dx * dx}).groupby(g.week).sum()
    assert sums.xx.sum() > 0
    rng = np.random.default_rng(122316)
    sample = rng.integers(len(sums), size=(3000, len(sums)))
    a, b = sums.values[sample].sum(1).T
    lo, hi = np.quantile(a[b > 0] / b[b > 0], [0.025, 0.975])
    return {
        "n": len(g),
        "weeks": len(sums),
        "pooled": np.polyfit(x, y, 1)[0],
        "within": sums.xy.sum() / sums.xx.sum(),
        "lo": lo,
        "hi": hi,
    }


def regime_labels(d, idx):
    history = d[d.steady]
    cutoff = idx.floor("h") - pd.Timedelta(hours=3)
    pos = history.index.searchsorted(cutoff) - 1
    assert pos.min() >= 0 and (history.index[pos] < cutoff).all()
    med = history[["stw", "wind_head", "wave_h_mb"]].rolling(60, min_periods=1).median().iloc[pos]
    delta = d.loc[idx, med.columns] - med.set_axis(idx)
    return {
        "speed": np.select(
            [delta.stw <= -1.5, delta.stw >= 1.5, delta.stw.abs() < 0.5],
            ["down", "up", "stable"],
            default="moderate",
        ),
        "wind": np.where(delta.wind_head.abs() >= 10, "jump", "other"),
        "waves": np.where(delta.wave_h_mb.abs() >= 1, "jump", "other"),
        "gap": pd.Series(age_groups(history.index), index=history.index).loc[idx].values,
    }


def stats(y, lo, hi, level):
    hit = (y >= lo) & (y <= hi)
    width = hi - lo
    loss = width + 2 / (1 - level) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return {
        "n": len(y),
        "coverage": 100 * hit.mean(),
        "width": width.mean(),
        "below": 100 * (y < lo).mean(),
        "above": 100 * (y > hi).mean(),
        "interval_score": loss.mean(),
    }

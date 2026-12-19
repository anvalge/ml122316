"""Вспомогательные расчёты для тестов. При обучении эти функции не используются."""

import numpy as np
import pandas as pd

from . import data

COLUMNS = data.COLUMNS

HOURLY = [
    "cur_e_mb",
    "cur_n_mb",
    "cur_e",
    "cur_n",
    "wind_e",
    "wind_n",
    "sst",
    "swell_h",
    "wave_t",
    "wave_h_mb",
    "wave_h",
    "wave_dir",
    "wind_dir_mb",
    "wind_mb",
]
# Направления (градусы): усредняются через синус и косинус.
ANGLES = ["heading", "wind_rel_dir", "wave_dir", "wind_dir_mb"]
# Накопительные счётчики не нужны для модели.
DROP = ["shaft_energy", "shaft_revs"]


def _circular_mean(s: pd.Series, rule: str) -> pd.Series:
    r = np.deg2rad(s)
    c = np.cos(r).resample(rule).mean()
    si = np.sin(r).resample(rule).mean()
    return (np.rad2deg(np.arctan2(si, c)) % 360).astype("float32")


def to_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """Средние за минуту для датчиков, интерполяция по времени для погодных полей."""
    fast = [c for c in df.columns if c not in HOURLY]
    linear = [c for c in fast if c not in ANGLES]
    m = df[linear].resample("1min").mean()
    m["me_rpm_std"] = df["me_rpm"].resample("1min").std()
    m["n_obs"] = df["power"].resample("1min").count()
    for c in ANGLES:
        if c in fast:
            m[c] = _circular_mean(df[c].dropna(), "1min")
    hourly = df[HOURLY].dropna(how="all")
    # Направления погодных полей интерполируются через компоненты.
    for c in HOURLY:
        s = hourly[c].dropna()
        s = s[~s.index.duplicated()]
        if c in ANGLES:
            r = np.deg2rad(s)
            cs = _interp(np.cos(r), m.index)
            sn = _interp(np.sin(r), m.index)
            m[c] = (np.rad2deg(np.arctan2(sn, cs)) % 360).astype("float32")
        else:
            m[c] = _interp(s, m.index).astype("float32")
    return m


def _interp(s: pd.Series, index: pd.DatetimeIndex, max_gap: str = "3h") -> pd.Series:
    """Линейная интерполяция часового ряда на минуты, без заполнения разрывов длиннее max_gap."""
    x = s.index.as_unit("ns").asi8.astype("float64")
    xi = index.as_unit("ns").asi8.astype("float64")
    y = np.interp(xi, x, s.to_numpy(dtype="float64"), left=np.nan, right=np.nan)
    # расстояние до ближайшего соседа слева и справа
    pos = np.searchsorted(x, xi)
    left = x[np.clip(pos - 1, 0, len(x) - 1)]
    right = x[np.clip(pos, 0, len(x) - 1)]
    gap = right - left
    y[(gap > pd.Timedelta(max_gap).value) & (xi != right)] = np.nan
    return pd.Series(y, index=index)


def rolling_cube(train, test):
    """Зафиксировать коэффициент на всю неделю по последней доступной неделе."""
    history = pd.concat([train, test]).sort_index()
    logk = np.log(history.power.astype(float) / history.stw.astype(float) ** 3)
    by_week = logk.groupby(history.week).mean().sort_index()
    previous = by_week.shift()
    return np.exp(test.week.map(previous)).to_numpy() * test.stw.to_numpy(float) ** 3


def history(d, week):
    # Между историей и началом недели оставляем три часа.
    first = d.loc[d.week == week].index.min()
    train = d[(d.week < week) & (d.index < first - pd.Timedelta(hours=3))]
    weeks = sorted(train.week.unique())
    return {"all": train, "recent": train[train.week.isin(weeks[-4:])]}


def enrich(d, daily):
    d = d.copy()
    for lag in (1, 2):
        prior = daily[["draft", "disp"]].reindex(d.index.normalize() - pd.Timedelta(days=lag))
        d[f"draft_{lag}"] = prior.draft.to_numpy()
        d[f"log_disp_{lag}"] = np.log(prior.disp.to_numpy())
    # Относительный ветер в системе судна, продольная проекция квадратичной нагрузки.
    d["wind_load"] = d.wind_rel**2 * np.cos(np.deg2rad(d.wind_rel_dir))
    d["wave_energy"] = d.wave_h_mb**2
    d["wave_direction"] = d.wave_h**2 * d.wave_cos
    return d


def explain(model, x):
    # Интервенционные SHAP линейного прогноза в логарифмах. Центр — обучающая выборка.
    scaler, reg = model.est_.steps[0][1], model.est_.steps[1][1]
    phi = scaler.transform(model._x(x)) * reg.coef_
    np.testing.assert_allclose(
        reg.intercept_ + phi.sum(axis=1), np.log(model.predict(x)), atol=1e-8
    )
    return phi


def provider_features(d):
    h = np.deg2rad(d.heading)
    knot = 3600 / 1852
    a = np.deg2rad(d.wind_dir_mb - d.heading)
    return d.assign(
        head_mb=d.wind_mb * np.cos(a),
        cross_mb=(d.wind_mb * np.sin(a)).abs(),
        head_s=-knot * (d.wind_e * np.sin(h) + d.wind_n * np.cos(h)),
        cross_s=knot * (d.wind_e * np.cos(h) - d.wind_n * np.sin(h)).abs(),
        flow_mb=knot * (d.cur_e_mb * np.sin(h) + d.cur_n_mb * np.cos(h)),
        flow_s=knot * (d.cur_e * np.sin(h) + d.cur_n * np.cos(h)),
    )


def paired(g, first, second, seed=122316):
    sq = g[[first, second]].sub(g.actual, axis=0).pow(2)
    weekly = sq.groupby(g.week).sum()
    n = g.groupby("week").size().to_numpy()
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=5000)
    rmse = np.sqrt((w @ weekly.to_numpy()) / (w @ n)[:, None])
    delta = rmse[:, 0] - rmse[:, 1]
    lo, hi = np.quantile(delta, [0.025, 0.975])
    v = np.sqrt(sq.mean())
    return {
        "model": first,
        "reference": second,
        "weeks": len(n),
        "wins": int((weekly[first] < weekly[second]).sum()),
        "difference": v[first] - v[second],
        "lo": lo,
        "hi": hi,
    }


def estimates(d):
    x = np.log(d.stw.astype(float))
    y = np.log(d.power.astype(float))
    stats = pd.DataFrame({"x": x, "y": y, "xx": x * x, "xy": x * y, "n": 1})
    by_week = stats.groupby([d.week, d.period]).sum().unstack(fill_value=0).to_numpy()

    def slope(a):
        sx, sy, sxx, sxy, n = np.split(a, 5, axis=-1)
        return (sxy - sx * sy / n.clip(min=1)).sum(-1) / (sxx - sx * sx / n.clip(min=1)).sum(-1)

    n = len(by_week)
    weights = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), 5000)
    boot = slope(weights @ by_week)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    drop = slope(by_week.sum(0) - by_week)
    return {
        "minutes": len(d),
        "weeks": n,
        "periods": d.period.nunique(),
        "n": slope(by_week.sum(0)),
        "low": lo,
        "high": hi,
        "drop_min": np.nanmin(drop),
        "drop_max": np.nanmax(drop),
    }


def match(d, curves):
    out = d.copy()
    out["pdt"] = np.nan
    out["curve"] = "outside"
    for key, ((bow, aft), lo, p) in curves.items():
        speeds = lo + 0.5 * np.arange(len(p))
        ok = (
            (d.bow - bow).abs().le(0.65)
            & (d.aft - aft).abs().le(0.65)
            & d.stw.between(lo, speeds[-1])
        )
        assert out.loc[ok, "pdt"].isna().all()
        out.loc[ok, "pdt"] = np.interp(d.loc[ok, "stw"], speeds, p)
        out.loc[ok, "curve"] = key
    return out


def prior(d, start):
    return d[d.index < start - pd.Timedelta(hours=3)]


def empirical_q(a, q=0.9):
    k = min(len(a), int(np.ceil((len(a) + 1) * q)))
    return np.partition(a, k - 1)[k - 1]


def num(x, digits=2):
    """Число с десятичной запятой, минус как в математике."""
    s = f"{x:.{digits}f}".replace(".", "{,}")
    return s.replace("-", r"\ensuremath{-}", 1) if s.startswith("-") else s


def ci(lo, hi, digits=2):
    return f"[{num(lo, digits)}; {num(hi, digits)}]"

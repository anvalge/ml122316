"""Отбор установившегося хода, признаки, разбиение по неделям, модели и метрики."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# В модели используются скорость хода и внешние условия.
# Частота вращения и момент исключены из признаков, поскольку их произведение определяет мощность.
FEATURES = [
    "stw",  # скорость относительно воды, уз
    "wind_head",  # встречная составляющая истинного ветра (относительный минус ход), уз
    "wind_cross",  # поперечная составляющая ветра (модуль), уз
    "wave_h_mb",  # значительная высота волн (провайдер MB), м
    "wave_h",  # значительная высота волн (провайдер S), м
    "swell_h",  # высота зыби, м
    "wave_t",  # период волн, с
    "wave_cos",  # косинус угла между направлением волн и курсом
    "current",  # попутное течение: скорость над грунтом минус скорость по воде, уз
    "sst",  # температура забортной воды, °C
]
# Состояние корпуса и винта: номер периода между длительными стоянками и дни от его начала.
HULL = ["days_since_stop", "period"]  # порядок важен: period последним (one-hot в Ridge)


def add_features(m: pd.DataFrame) -> pd.DataFrame:
    rel = np.deg2rad(m["wind_rel_dir"])
    out = m.assign(
        wind_head=m["wind_rel"] * np.cos(rel) - m["stw"],
        wind_cross=(m["wind_rel"] * np.sin(rel)).abs(),
        wave_cos=np.cos(np.deg2rad(m["wave_dir"] - m["heading"])),
        current=m["sog"] - m["stw"],
    )
    return out


def long_stops(
    m: pd.DataFrame, min_days: int, max_gap_days: int = 3, max_share: float = 0.05
) -> list[tuple]:
    """Длительные стоянки: сутки, где судно на ходу (SOG > 5 уз) меньше max_share времени."""
    # Дни с покрытием менее 80 % разделяют периоды стоянки.
    v = m["sog"]
    valid = v.notna().resample("1D").mean().ge(0.8)
    share = v.gt(5).where(v.notna()).resample("1D").mean()
    idle = valid & (share < max_share)
    runs, start = [], None
    for day, flag in idle.items():
        if flag and start is None:
            start = day
        if not flag and start is not None:
            runs.append((start, day))
            start = None
    if start is not None:
        runs.append((start, share.index[-1] + pd.Timedelta("1D")))
    # короткие выходы между стоянками (меньше max_gap_days суток) не разделяют стоянку
    merged: list[list] = []
    for a, b in runs:
        if (
            merged
            and (a - merged[-1][1]).days < max_gap_days
            and valid.loc[merged[-1][1] : a].all()
        ):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if (b - a).days >= min_days]


def add_hull_state(m: pd.DataFrame, stops: list[tuple]) -> pd.DataFrame:
    """Номер периода между длительными стоянками и число суток от начала периода."""
    period = np.zeros(len(m), dtype=int)
    start = np.full(len(m), m.index[0].as_unit("ns").value, dtype="int64")
    for _, end in stops:
        after = m.index >= end
        period[after] += 1
        start[after] = end.as_unit("ns").value
    days = (m.index.as_unit("ns").asi8 - start) / 86400e9
    return m.assign(period=period, days_since_stop=days)


def steady(m: pd.DataFrame, f: dict) -> pd.Series:
    """Маска установившегося хода."""
    return (
        (m["stw"] >= f["min_stw"])
        & (m["power"] >= f["min_power"])
        & (m["turn_rate"].abs() <= f["max_turn_rate"])
        & (m["me_rpm_std"] <= f["max_rpm_std"])
        & (m["n_obs"] >= f["min_obs"])
    )


def calm(d: pd.DataFrame, f: dict) -> pd.Series:
    """Спокойная погода: слабый истинный ветер (провайдер MB) и низкие волны."""
    return (d["wind_mb"] < f["calm_wind"]) & (d["wave_h_mb"] < f["calm_wave"])


def week_id(index: pd.DatetimeIndex) -> np.ndarray:
    iso = index.isocalendar()
    # 30.12.2024 и 31.12.2024 относятся к 1-й неделе 2025 года: сдвигаем их в 53-ю.
    w = iso["week"].to_numpy().astype(int)
    w[(iso["year"].to_numpy() > index.year.min())] = 53
    return w


# ----------------------------------------------------------------------- модели
class PowerLaw(BaseEstimator, RegressorMixin):
    """P = c * V^n. При fixed_n=None показатель подбирается МНК в логарифмах."""

    def __init__(self, fixed_n: float | None = None):
        self.fixed_n = fixed_n

    def fit(self, X, y):
        lv, lp = np.log(np.asarray(X)[:, 0]), np.log(np.asarray(y))
        if self.fixed_n is None:
            self.n_, self.logc_ = np.polyfit(lv, lp, 1)
        else:
            self.n_ = self.fixed_n
            self.logc_ = float(np.mean(lp - self.n_ * lv))
        return self

    def predict(self, X):
        return np.exp(self.logc_ + self.n_ * np.log(np.asarray(X)[:, 0]))


class LogTarget(BaseEstimator, RegressorMixin):
    """Модель на log P с признаком log V вместо V (линейная форма закона P ~ V^n)."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def _x(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, 0] = np.log(X[:, 0])
        return X

    def fit(self, X, y):
        self.est_ = clone(self.estimator).fit(self._x(X), np.log(y))
        return self

    def predict(self, X):
        return np.exp(self.est_.predict(self._x(X)))


def make_model(name: str, params: dict, seed: int):
    if name == "cube":
        return PowerLaw(fixed_n=3.0)
    if name == "power_law":
        return PowerLaw()
    if name == "ridge":
        n_num = params.get("n_numeric")
        if n_num is None:
            return LogTarget(make_pipeline(StandardScaler(), Ridge(alpha=params["alpha"])))
        # последние столбцы (номер периода) кодируются one-hot
        ct = ColumnTransformer(
            [
                ("num", StandardScaler(), list(range(n_num))),
                ("cat", OneHotEncoder(handle_unknown="ignore"), [n_num]),
            ],
            remainder="passthrough",
        )
        return LogTarget(make_pipeline(ct, Ridge(alpha=params["alpha"])))
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_features=params["max_features"],
            min_samples_leaf=params["min_samples_leaf"],
            max_depth=params["max_depth"],
            n_jobs=params.get("n_jobs", 1),
            random_state=seed,
        )
    if name == "hgb":
        return HistGradientBoostingRegressor(
            max_iter=params["max_iter"],
            learning_rate=params["learning_rate"],
            max_leaf_nodes=params["max_leaf_nodes"],
            min_samples_leaf=params["min_samples_leaf"],
            l2_regularization=params["l2_regularization"],
            early_stopping=False,
            random_state=seed,
        )
    raise ValueError(name)


# ----------------------------------------------------------------------- метрики
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mape": float(100 * np.mean(np.abs(e) / y)),
        "r2": float(1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2)),
    }

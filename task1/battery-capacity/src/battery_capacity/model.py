"""Линейные по коэффициентам модели, разбиения и метрики.

Стандартизация и полиномиальное расширение находятся внутри Pipeline и заново
настраиваются на каждом фолде CV, поэтому статистики теста в обучение не попадают.
"""

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

REGULARIZED = ("ridge", "lasso", "enet")


def make_model(kind, degree=1, alpha=1.0, l1_ratio=0.5):
    """kind: const | ols | ridge | lasso | enet. Нелинейность только в признаках."""
    if kind == "const":
        return Pipeline([("model", DummyRegressor(strategy="mean"))])
    est = {
        "ols": LinearRegression(),
        "ridge": Ridge(alpha=alpha),
        "lasso": Lasso(alpha=alpha, max_iter=200_000, tol=1e-6),
        "enet": ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=200_000, tol=1e-6),
    }[kind]
    steps = []
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree, include_bias=False)))
    steps += [("scale", StandardScaler()), ("model", est)]
    return Pipeline(steps)


def metrics(y, yhat):
    return {
        "MAE": float(mean_absolute_error(y, yhat)),
        "RMSE": float(root_mean_squared_error(y, yhat)),
        "R2": float(r2_score(y, yhat)),
    }


def temporal_split(df, train_batteries, other_battery, fraction):
    """Ранние циклы аккумуляторов обучения → train, поздние → test_late, другой → test_other."""
    n_max = df.groupby("battery")["cycle"].transform("max")
    early = df["cycle"] <= np.floor(fraction * n_max)
    in_train = df["battery"].isin(train_batteries)
    return (
        df[in_train & early].reset_index(drop=True),
        df[in_train & ~early].reset_index(drop=True),
        df[df["battery"] == other_battery].reset_index(drop=True),
    )


def block_groups(df, block):
    """Группы CV: аккумулятор и блок из `block` соседних циклов."""
    return (df["battery"] + "_" + ((df["cycle"] - 1) // block).astype(str)).to_numpy()


def cv_predict(model, X, y, groups, folds):
    return cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(n_splits=folds))


def random_cv_predict(model, X, y, folds, seed):
    """Обычная случайная K-fold CV по строкам: оценка интерполяции."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(model, X, y, cv=cv)


def cv_rmse(model, X, y, groups, folds):
    return root_mean_squared_error(y, cv_predict(model, X, y, groups, folds))


def select(kind, X, y, groups, folds, degrees, alphas, l1_ratio=0.5):
    """Перебор степени (и alpha) по блочной CV только на обучающей части.

    Возвращает лучшую пару и полную кривую ошибки (train и CV RMSE) для графиков.
    """
    curve = []
    for deg in degrees:
        for a in alphas if kind in REGULARIZED else [None]:
            m = make_model(kind, deg, a if a is not None else 1.0, l1_ratio)
            fit = m.fit(X, y)
            curve.append(
                {
                    "degree": deg,
                    "alpha": a,
                    "train_RMSE": float(root_mean_squared_error(y, fit.predict(X))),
                    "cv_RMSE": float(cv_rmse(m, X, y, groups, folds)),
                }
            )
    best = min(curve, key=lambda r: r["cv_RMSE"])
    return best, curve


def coefficients(model, names):
    """Стандартизованные коэффициенты обученного Pipeline с именами признаков."""
    if "poly" in model.named_steps:
        names = list(model.named_steps["poly"].get_feature_names_out(names))
    return dict(zip(names, map(float, model.named_steps["model"].coef_)))


def block_bootstrap_coefs(make, X, y, groups, names, n_boot, seed):
    """Бутстреп по блокам циклов: доля положительного знака и 95% интервал коэффициентов."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
        rows.append(list(coefficients(make().fit(X[idx], y[idx]), names).values()))
    arr = np.array(rows)
    keys = list(coefficients(make().fit(X, y), names).keys())
    return {
        k: {
            "median": float(np.median(arr[:, j])),
            "q2.5": float(np.quantile(arr[:, j], 0.025)),
            "q97.5": float(np.quantile(arr[:, j], 0.975)),
            "share_positive": float(np.mean(arr[:, j] > 0)),
        }
        for j, k in enumerate(keys)
    }

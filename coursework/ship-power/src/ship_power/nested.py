"""Два внутренних разбиения по времени, выбор только по суммарной внутренней RMSE."""

import json
import sys

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .common import AUD, FEATURES, TARGETS, WINDOWS
from .model import metrics

OUT = AUD / "full"
MODELS = ("ridge", "elastic", "xgb", "cat", "hgb", "mlp", "rf", "extra")


def folds(d, end):
    weeks = np.sort(d.loc[d.week <= end, "week"].unique())
    i, j = int(len(weeks) * 0.5), int(len(weeks) * 0.75)
    for k, l in [(i, j), (j, len(weeks))]:
        a = d[d.week.isin(weeks[:k])]
        b = d[d.week.isin(weeks[k:l])]
        yield a[a.index < b.index.min() - pd.Timedelta(hours=3)], b


def split(d, end, stop):
    b = d[(d.week > end) & (d.week <= stop)]
    boundary = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(weeks=end)
    a = d[d.index < boundary - pd.Timedelta(hours=3)]
    return a, b


def score(b, t, v, **labels):
    return {
        **labels,
        "target": t,
        "n": len(b),
        "weeks": b.week.nunique(),
        "bias": np.mean(v - b[t]),
        **metrics(b[t], v),
    }


optuna.logging.set_verbosity(optuna.logging.ERROR)


def fit(name, p, x, y):
    if name in ("rf", "extra"):
        cls = RandomForestRegressor if name == "rf" else ExtraTreesRegressor
        return cls(**p, random_state=122316, n_jobs=2).fit(x, np.log(y))
    if name in ["cat", "xgb", "hgb"]:
        rate = p["rate"]
        n = p["steps"]
        depth = p["depth"]
        if name == "cat":
            reg = CatBoostRegressor(
                iterations=n,
                depth=depth,
                learning_rate=rate,
                l2_leaf_reg=p["reg"],
                thread_count=2,
                random_seed=0,
                verbose=False,
                allow_writing_files=False,
            )
        elif name == "xgb":
            reg = XGBRegressor(
                n_estimators=n,
                max_depth=depth,
                learning_rate=rate,
                reg_lambda=p["reg"],
                n_jobs=2,
                random_state=0,
                tree_method="hist",
            )
        else:
            reg = HistGradientBoostingRegressor(
                max_iter=n,
                max_depth=depth,
                learning_rate=rate,
                l2_regularization=p["reg"],
                early_stopping=False,
                random_state=0,
            )
    else:
        if name == "ridge":
            reg = Ridge(alpha=p["alpha"])
        if name == "elastic":
            reg = ElasticNet(alpha=p["alpha"], l1_ratio=p["l1"], max_iter=10000, tol=0.0002)
        if name == "mlp":
            reg = TransformedTargetRegressor(
                regressor=MLPRegressor(
                    hidden_layer_sizes=(p["width"], 16),
                    activation="tanh",
                    alpha=p["alpha"],
                    max_iter=300,
                    tol=0.0002,
                    random_state=0,
                    learning_rate_init=0.003,
                    n_iter_no_change=8,
                    batch_size=256,
                ),
                transformer=StandardScaler(),
            )
        reg = make_pipeline(StandardScaler(), reg)
    return reg.fit(x, np.log(y))


def params(name, trial):
    if name in ("rf", "extra"):
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [48, 96, 144]),
            "max_depth": trial.suggest_int("max_depth", 5, 15),
            "max_features": trial.suggest_float("max_features", 0.35, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 4, 80, log=True),
            "min_samples_split": trial.suggest_int("min_samples_split", 4, 40),
            "bootstrap": trial.suggest_categorical("bootstrap", [False, True]),
        }
    if name in ["cat", "xgb", "hgb"]:
        return {
            "depth": trial.suggest_int("depth", 3, 6),
            "rate": trial.suggest_float("rate", 0.025, 0.15, log=True),
            "steps": trial.suggest_int("steps", 60, 180, step=40),
            "reg": trial.suggest_float("reg", 0.3, 15.0, log=True),
        }
    if name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1.0, 3000.0, log=True)}
    if name == "elastic":
        return {
            "alpha": trial.suggest_float("alpha", 0.0005, 0.1, log=True),
            "l1": trial.suggest_float("l1", 0.1, 0.9),
        }
    return {
        "width": trial.suggest_categorical("width", [16, 32, 64]),
        "alpha": trial.suggest_float("alpha", 0.001, 1.0, log=True),
    }


def matrix(d):
    x = d[FEATURES].to_numpy(dtype=float, copy=True)
    x[:, 0] = np.log(x[:, 0])
    return x


def run(name):
    d = pd.read_parquet(AUD / "inputs.parquet").query("steady")
    OUT.mkdir(exist_ok=True)
    scores = []
    trials = []
    preds = []
    for end, stop in WINDOWS:
        a, b = split(d, end, stop)
        pairs = [(u.iloc[::15], v) for u, v in folds(a, end)]
        assert a.index.max() + pd.Timedelta(hours=3) < b.index.min()
        assert all(
            u.index.max() + pd.Timedelta(hours=3) < v.index.min() and v.index.max() <= a.index.max()
            for u, v in pairs
        )
        for t in TARGETS:
            data = [
                (matrix(u), u[t].to_numpy(float), matrix(v), v[t].to_numpy(float)) for u, v in pairs
            ]
            cache = {}

            def objective(trial, cache=cache, data=data):
                p = params(name, trial)
                key = tuple(p.items())
                if key not in cache:
                    err = []
                    for x, y, z, w in data:
                        pred = np.exp(fit(name, p, x, y).predict(z))
                        err.append(np.sum((w - pred) ** 2))
                    cache[key] = float(np.sqrt(sum(err) / sum(len(w) for x, y, z, w in data)))
                return cache[key]

            methods = {"TPE": optuna.samplers.TPESampler(seed=316, n_startup_trials=4)}
            if name == "xgb":
                methods.update(
                    grid=optuna.samplers.GridSampler(
                        {"depth": [3, 6], "rate": [0.04, 0.12], "steps": [60, 180], "reg": [3.0]},
                        seed=316,
                    ),
                    random=optuna.samplers.RandomSampler(seed=516),
                )
            for method, sampler in methods.items():
                study = optuna.create_study(sampler=sampler)
                study.optimize(objective, n_trials=8)
                for tr in study.trials:
                    trials.append(
                        {
                            "end": end,
                            "target": t,
                            "method": method,
                            "trial": tr.number,
                            "rmse": tr.value,
                            "params": json.dumps(tr.params),
                        }
                    )
                model = fit(
                    name, study.best_params, matrix(a.iloc[::5]), a[t].iloc[::5].to_numpy(float)
                )
                v = np.exp(model.predict(matrix(b)))
                scores.append(
                    score(
                        b,
                        t,
                        v,
                        end=end,
                        model=name,
                        search=method,
                        inner=study.best_value,
                        params=json.dumps(study.best_params),
                    )
                )
                preds.append(
                    pd.DataFrame(
                        {
                            "target": t,
                            "end": end,
                            "week": b.week,
                            "actual": b[t],
                            "search": method,
                            "pred": v,
                        },
                        index=b.index,
                    )
                )
                print(name, end, t, method, round(scores[-1]["rmse"], 2), flush=True)
        pd.DataFrame(trials).to_csv(OUT / f"trials_{name}.csv", index=False)
        pd.DataFrame(scores).to_csv(OUT / f"outer_{name}.csv", index=False)
        pd.concat(preds).to_parquet(OUT / f"pred_{name}.parquet")


if __name__ == "__main__":
    run(sys.argv[1])

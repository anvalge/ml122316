"""Единая точка входа: uv run python -m glass_type.train --config configs/default.toml

Читает данные UCI Glass (с проверкой sha256), делит их на обучение и отложенный тест,
подбирает гиперпараметры только на обучающей части (GridSearchCV, для бустинга
RandomizedSearchCV), сравнивает модели повторной стратифицированной CV по macro-F1, строит
кривые переобучения и влияния гиперпараметров, один раз оценивает модели на тесте,
сохраняет metrics.json, table.md и графики в data/processed и в конце собирает
report/report.pdf только из сохранённого metrics.json.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
import tomllib
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    validation_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import CLASS_NAMES, CLASSES, FEATURES, TARGET, download_raw, load, sha256
from .model import (
    CV_SCORING,
    MODEL_ORDER,
    auc_ovr_macro,
    auc_ovr_per_class,
    cv,
    macro_roc,
    make_model,
    metrics,
    scores,
    search_space,
    split,
)
from .report import main as build_report

LIBS = ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib")
COMMAND = "uv run python -m glass_type.train --config configs/default.toml"
# Категориальная палитра (фиксированный порядок) и маркеры: класс различим не только цветом.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
LABEL = {
    "dummy": "Dummy",
    "logreg": "логист. регрессия",
    "knn": "kNN",
    "svm": "SVM (RBF)",
    "tree": "дерево",
    "forest": "случайный лес",
    "boosting": "HistGradientBoosting",
}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def git_commit():
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return "unknown"


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "libraries": {name: version(name) for name in LIBS},
    }


def plain(v):
    """Значение гиперпараметра для JSON."""
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


def space_json(space):
    out = {}
    for k, v in space.items():
        key = k.removeprefix("clf__")
        if isinstance(v, list):
            out[key] = [plain(x) for x in v]
        else:  # распределение scipy
            out[key] = f"{v.dist.name}({', '.join(str(plain(a)) for a in v.args)})"
    return out


def unprefix(params):
    return {k.removeprefix("clf__"): plain(v) for k, v in params.items()}


# --------------------------------------------------------------------------- подбор и CV


def tune(cfg, Xtr, ytr):
    """Подбор гиперпараметров только на обучающей части; основная метрика — macro-F1."""
    sp, seed = cfg["split"], cfg["seed"]
    inner = cv(sp["cv_folds"], sp["search_repeats"], seed)
    out, raw = {}, {}
    for name in MODEL_ORDER:
        base = make_model(name, seed, cfg["search"]["forest_trees"])
        space = search_space(name)
        if not space:
            out[name] = {"search": "нет", "space": {}, "best_params": {}, "best_cv_f1_macro": None}
            raw[name] = base
            continue
        if name == "boosting":
            s = RandomizedSearchCV(
                base,
                space,
                n_iter=cfg["search"]["random_n_iter"],
                scoring="f1_macro",
                cv=inner,
                random_state=seed,
                n_jobs=-1,
            )
        else:
            s = GridSearchCV(base, space, scoring="f1_macro", cv=inner, n_jobs=-1)
        t0 = time.time()
        s.fit(Xtr, ytr)
        out[name] = {
            "search": type(s).__name__,
            "space": space_json(space),
            "n_candidates": len(s.cv_results_["params"]),
            "best_params": unprefix(s.best_params_),
            "best_cv_f1_macro": float(s.best_score_),
            "seconds": round(time.time() - t0, 1),
        }
        raw[name] = s
        print(f"  {name}: {out[name]['best_params']} F1={s.best_score_:.3f}", flush=True)
    return out, raw


def tuned_model(cfg, name, params):
    m = make_model(name, cfg["seed"], cfg["search"]["forest_trees"])
    return m.set_params(**{f"clf__{k}": v for k, v in params.items()})


def cv_compare(cfg, models, Xtr, ytr):
    """Повторная стратифицированная CV: все метрики, среднее и разброс по разбиениям."""
    sp = cfg["split"]
    folds = cv(sp["cv_folds"], sp["cv_repeats"], cfg["seed"])
    out = {}
    for name, m in models.items():
        r = cross_validate(m, Xtr, ytr, cv=folds, scoring=CV_SCORING, n_jobs=-1)
        out[name] = {
            k: {
                "mean": float(np.mean(r[f"test_{k}"])),
                "std": float(np.std(r[f"test_{k}"])),
                "splits": [float(x) for x in r[f"test_{k}"]],
            }
            for k in CV_SCORING
        }
    return out


def auc_per_class_cv(cfg, model, Xtr, ytr):
    """AUC каждого класса на каждом разбиении повторной CV (неустойчивость оценки)."""
    sp = cfg["split"]
    folds = cv(sp["cv_folds"], sp["cv_repeats"], cfg["seed"])
    per = {int(c): [] for c in CLASSES}
    for tr, va in folds.split(Xtr, ytr):
        m = clone(model).fit(Xtr[tr], ytr[tr])
        for c, a in auc_ovr_per_class(ytr[va], scores(m, Xtr[va]), m.classes_).items():
            per[c].append(a)
    return per


def scaling_check(cfg, models, Xtr, ytr):
    """Деревья и лес: одинаковое качество с масштабированием и без него."""
    sp = cfg["split"]
    folds = cv(sp["cv_folds"], sp["curve_repeats"], cfg["seed"])
    out = {}
    for name in ("tree", "forest", "boosting"):
        m = models[name]
        scaled = Pipeline([("scale", StandardScaler()), *m.steps])
        a = cross_validate(m, Xtr, ytr, cv=folds, scoring="f1_macro", n_jobs=-1)["test_score"]
        b = cross_validate(scaled, Xtr, ytr, cv=folds, scoring="f1_macro", n_jobs=-1)["test_score"]
        out[name] = {
            "f1_raw": float(a.mean()),
            "f1_scaled": float(b.mean()),
            "max_abs_diff": float(np.max(np.abs(a - b))),
        }
    return out


# --------------------------------------------------------------------------- кривые


def tree_curves(cfg, Xtr, ytr):
    """Ошибка обучения и проверки (1 − macro-F1) одного дерева."""
    sp, c = cfg["split"], cfg["curves"]
    folds = cv(sp["cv_folds"], sp["curve_repeats"], cfg["seed"])
    out = {}
    for param, values, fixed in (
        ("max_depth", c["tree_depths"], {"clf__min_samples_leaf": 1}),
        ("min_samples_leaf", c["tree_min_leaf"], {"clf__max_depth": None}),
    ):
        m = make_model("tree", cfg["seed"]).set_params(**fixed)
        tr, va = validation_curve(
            m,
            Xtr,
            ytr,
            param_name=f"clf__{param}",
            param_range=values,
            cv=folds,
            scoring="f1_macro",
            n_jobs=-1,
        )
        out[param] = {
            "values": values,
            "train_err": [float(x) for x in 1 - tr.mean(1)],
            "val_err": [float(x) for x in 1 - va.mean(1)],
            "val_err_std": [float(x) for x in va.std(1)],
        }
    return out


def forest_curve(cfg, forest_params, Xtr, ytr):
    """Ошибка леса и её разброс по random_state в зависимости от числа деревьев."""
    sp, c = cfg["split"], cfg["curves"]
    folds = StratifiedKFold(sp["cv_folds"], shuffle=True, random_state=cfg["seed"])
    seeds = [cfg["seed"] + r for r in range(cfg["n_runs"])]
    err = np.zeros((len(seeds), len(c["forest_trees"])))
    tree_err = np.zeros(len(seeds))
    for i, s in enumerate(seeds):
        for j, n in enumerate(c["forest_trees"]):
            m = make_model("forest", s, n).set_params(
                **{f"clf__{k}": v for k, v in forest_params.items()}
            )
            err[i, j] = (
                1
                - cross_validate(m, Xtr, ytr, cv=folds, scoring="f1_macro", n_jobs=-1)[
                    "test_score"
                ].mean()
            )
        tree = make_model("tree", s)
        tree_err[i] = (
            1 - cross_validate(tree, Xtr, ytr, cv=folds, scoring="f1_macro")["test_score"].mean()
        )
    return {
        "n_trees": c["forest_trees"],
        "seeds": seeds,
        "err_mean": [float(x) for x in err.mean(0)],
        "err_std": [float(x) for x in err.std(0)],
        "tree_err_mean": float(tree_err.mean()),
        "tree_err_std": float(tree_err.std()),
    }


def boosting_curve(cfg, params, Xtr, ytr):
    """Проверочная ошибка бустинга по итерациям при двух learning_rate (staged_predict)."""
    sp, c = cfg["split"], cfg["curves"]
    folds = cv(sp["cv_folds"], sp["curve_repeats"], cfg["seed"])
    p = {k: v for k, v in params.items() if k not in ("learning_rate", "max_iter")}
    out = {}
    for lr in c["boosting_lr"]:
        val = np.zeros((folds.get_n_splits(), c["boosting_iter"]))
        trn = np.zeros_like(val)
        for f, (tr, va) in enumerate(folds.split(Xtr, ytr)):
            m = tuned_model(cfg, "boosting", {**p, "learning_rate": lr})
            m.set_params(clf__max_iter=c["boosting_iter"]).fit(Xtr[tr], ytr[tr])
            clf = m.named_steps["clf"]
            for k, pred in enumerate(clf.staged_predict(Xtr[va])):
                val[f, k] = 1 - f1_score(ytr[va], pred, average="macro")
            for k, pred in enumerate(clf.staged_predict(Xtr[tr])):
                trn[f, k] = 1 - f1_score(ytr[tr], pred, average="macro")
        vm = val.mean(0)
        out[str(lr)] = {
            "val_err": [float(x) for x in vm],
            "val_err_std": [float(x) for x in val.std(0)],
            "train_err": [float(x) for x in trn.mean(0)],
            "best_iter": int(np.argmin(vm) + 1),
            "best_val_err": float(vm.min()),
        }
    return out


INFLUENCE = {
    "forest": {
        "max_features": [1, 2, 3, 5, 7, 9],
        "min_samples_leaf": [1, 2, 4, 8, 16],
        "max_depth": [2, 3, 4, 6, 8, 12, None],
    },
    "boosting": {
        "learning_rate": [0.01, 0.03, 0.1, 0.3, 1.0],
        "max_leaf_nodes": [2, 4, 8, 16, 31, 63],
        "min_samples_leaf": [2, 5, 10, 20, 40],
    },
}


def influence(cfg, best, Xtr, ytr):
    """Влияние трёх гиперпараметров леса и бустинга при остальных выбранных значениях."""
    sp = cfg["split"]
    folds = cv(sp["cv_folds"], sp["curve_repeats"], cfg["seed"])
    out = {}
    for name, grid in INFLUENCE.items():
        out[name] = {}
        for param, values in grid.items():
            m = tuned_model(cfg, name, best[name]["best_params"])
            _, va = validation_curve(
                m,
                Xtr,
                ytr,
                param_name=f"clf__{param}",
                param_range=values,
                cv=folds,
                scoring="f1_macro",
                n_jobs=-1,
            )
            out[name][param] = {
                "values": [plain(v) for v in values],
                "f1_mean": [float(x) for x in va.mean(1)],
                "f1_std": [float(x) for x in va.std(1)],
            }
    return out


# --------------------------------------------------------------------------- тест


def bootstrap_auc(y, s, classes, n, seed):
    """Перцентильные 95 % интервалы AUC по классам и макро-AUC (бутстреп теста)."""
    rng = np.random.default_rng(seed)
    per = {int(c): [] for c in classes}
    macro = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        a = auc_ovr_per_class(y[idx], s[idx], classes)
        for c, v in a.items():
            per[c].append(v)
        macro.append(np.mean(list(a.values())))

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {"per_class": {c: ci(v) for c, v in per.items()}, "macro": ci(macro)}


def test_eval(cfg, models, Xtr, ytr, Xte, yte):
    """Окончательные модели обучаются на всей обучающей части; тест используется один раз."""
    res, fitted, sc = {}, {}, {}
    for name, m in models.items():
        f = clone(m).fit(Xtr, ytr)
        pred = f.predict(Xte)
        s = scores(f, Xte)
        res[name] = {
            "metrics": metrics(yte, pred, s, f.classes_),
            "confusion": confusion_matrix(yte, pred, labels=CLASSES).tolist(),
            "auc_per_class": {str(c): v for c, v in auc_ovr_per_class(yte, s, f.classes_).items()},
            "f1_per_class": dict(
                zip(
                    map(str, CLASSES),
                    map(float, f1_score(yte, pred, labels=CLASSES, average=None)),
                )
            ),
        }
        fitted[name], sc[name] = f, s
    return res, fitted, sc


# --------------------------------------------------------------------------- графики


# Рисунки сохраняются в том размере, в котором печатаются в отчёте (ширина текста 165 мм,
# высота не больше 0,8 высоты текста), а подписи пересчитываются под шрифт PAGE_FONT пт.
TEXT_W_IN = 165 / 25.4
TEXT_H_IN = 0.8 * 257 / 25.4
PAGE_FONT = 10.0
MIN_FONT = 8.0


def fit_to_page(fig, frac=1.0, max_h=None):
    """Уменьшает рисунок до печатного размера и делает подписи читаемыми на странице."""
    import warnings

    from matplotlib.collections import PathCollection
    from matplotlib.text import Text

    w, h = fig.get_size_inches()
    k = min(1.0, frac * TEXT_W_IN / w, (max_h or float("inf")) / h)
    s = PAGE_FONT / plt.rcParams["font.size"]
    ticks = []
    for ax in fig.axes:
        for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            labels = axis.get_ticklabels()
            size = labels[0].get_fontsize() if labels else plt.rcParams["font.size"]
            ticks.append((ax, name, max(size * s, MIN_FONT)))
    for t in fig.findobj(Text):
        t.set_fontsize(max(t.get_fontsize() * s, MIN_FONT))
    for ax, name, size in ticks:
        ax.tick_params(axis=name, labelsize=size)
    if k < 1.0:
        fig.set_size_inches(w * k, h * k)
        for c in fig.findobj(PathCollection):
            sizes = c.get_sizes()
            if len(sizes):
                c.set_sizes(sizes * k)
    if fig.get_layout_engine() is None or k < 1.0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fig.set_layout_engine("constrained")
            except RuntimeError:
                fig.tight_layout(w_pad=1.5, h_pad=1.0)


FIG_WIDTH = {
    "class_distribution.png": 0.9,
    "forest_trees.png": 0.85,
    "boosting_iterations.png": 0.85,
    "cv_comparison.png": 0.9,
    "roc_models.png": 0.7,
    "auc_spread.png": 0.9,
}


def save(fig, out, name):
    fit_to_page(fig, FIG_WIDTH.get(name, 1.0))
    fig.savefig(out / name)
    plt.close(fig)


def plot_eda(df, tr, te, out):
    counts = df[TARGET].value_counts().reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(CLASSES))
    ntr = df.iloc[tr][TARGET].value_counts().reindex(CLASSES)
    nte = df.iloc[te][TARGET].value_counts().reindex(CLASSES)
    ax.bar(x, ntr, color=COLORS[0], width=0.6, label="обучение", edgecolor="white")
    ax.bar(x, nte, bottom=ntr, color=COLORS[1], width=0.6, label="тест", edgecolor="white")
    for i, c in enumerate(CLASSES):
        ax.text(i, counts[c] + 1, f"{counts[c]} ({100 * counts[c] / len(df):.0f} %)", ha="center")
    ax.set_xticks(
        x,
        [f"{c}\n{CLASS_NAMES[c].replace(', ', ',\n').replace('окна ', 'окна\n')}" for c in CLASSES],
        fontsize=8,
    )
    ax.set_ylabel("число образцов")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.legend(frameon=False)
    save(fig, out, "class_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    for ax, other in zip(axes, ("Ca", "Ba")):
        for i, c in enumerate(CLASSES):
            d = df[df[TARGET] == c]
            ax.scatter(
                d["Mg"],
                d[other],
                s=28,
                marker=MARKERS[i],
                color=COLORS[i],
                edgecolor="white",
                linewidth=0.6,
                label=f"{c}: {CLASS_NAMES[c]}",
            )
        ax.set_xlabel("Mg, % масс. MgO")
        ax.set_ylabel(f"{other}, % масс. {other}O")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False
    )
    save(fig, out, "composition_scatter.png")


def plot_cv_bars(cvres, final, out):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    names = MODEL_ORDER
    mean = [cvres[n]["f1_macro"]["mean"] for n in names]
    std = [cvres[n]["f1_macro"]["std"] for n in names]
    colors = [COLORS[0] if n != final else COLORS[1] for n in names]
    ax.bar(range(len(names)), mean, yerr=std, color=colors, capsize=3, width=0.6)
    for i, (m, s) in enumerate(zip(mean, std)):
        ax.text(i, m + s + 0.02, f"{m:.2f}".replace(".", ","), ha="center", fontsize=8)
    ax.set_xticks(range(len(names)), [LABEL[n] for n in names], rotation=20, fontsize=8)
    ax.set_ylabel("macro-F1 (CV)")
    ax.set_ylim(0, 1)
    save(fig, out, "cv_comparison.png")


def plot_search(raw, out):
    s = raw["svm"]
    r = s.cv_results_
    cw = s.best_params_["clf__class_weight"]
    Cs = sorted(set(map(float, r["param_clf__C"])))
    gs = sorted(set(map(float, r["param_clf__gamma"])))
    H = np.full((len(gs), len(Cs)), np.nan)
    for p, v in zip(r["params"], r["mean_test_score"]):
        if p["clf__class_weight"] == cw:
            H[gs.index(float(p["clf__gamma"])), Cs.index(float(p["clf__C"]))] = v
    fig, axes = plt.subplots(
        1, 3, figsize=(11, 3.6), width_ratios=[1.2, 1, 1], layout="constrained"
    )
    im = axes[0].imshow(H, origin="lower", cmap="Blues", aspect="auto", vmin=0, vmax=1)
    axes[0].set_xticks(
        range(len(Cs)), [f"{np.log10(c):g}" if np.log10(c) % 1 == 0 else "" for c in Cs]
    )
    axes[0].set_yticks(
        range(len(gs)), [f"{np.log10(g):g}" if np.log10(g) % 1 == 0 else "" for g in gs]
    )
    axes[0].set_xlabel(r"$\log_{10} C$")
    axes[0].set_ylabel(r"$\log_{10} \gamma$")
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], label="macro-F1 (CV)")
    fig.get_layout_engine().set(wspace=0.12)
    b = raw["boosting"].cv_results_
    f1 = b["mean_test_score"]
    for ax, p, lab, logx in (
        (axes[1], "learning_rate", "learning_rate", True),
        (axes[2], "max_leaf_nodes", "max_leaf_nodes", False),
    ):
        ax.scatter(np.array(b[f"param_clf__{p}"], float), f1, s=22, color=COLORS[0])
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(lab)
        ax.set_ylabel("macro-F1 (CV)")
    save(fig, out, "search.png")


def plot_tree(tc, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, p in zip(axes, ("max_depth", "min_samples_leaf")):
        d = tc[p]
        ax.plot(d["values"], d["train_err"], marker="o", color=COLORS[0], label="обучение")
        ax.plot(d["values"], d["val_err"], marker="s", color=COLORS[1], label="проверка (CV)")
        ax.set_xlabel(p)
    axes[0].set_ylabel("ошибка 1 − macro-F1")
    axes[0].legend(frameon=False)
    save(fig, out, "tree_overfitting.png")


def plot_forest(fc, out):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    n, m, s = np.array(fc["n_trees"]), np.array(fc["err_mean"]), np.array(fc["err_std"])
    ax.plot(n, m, marker="o", color=COLORS[0], label="случайный лес")
    ax.fill_between(n, m - s, m + s, color=COLORS[0], alpha=0.2, linewidth=0)
    t, ts = fc["tree_err_mean"], fc["tree_err_std"]
    ax.axhline(t, color=COLORS[1], linestyle="--", label="одно дерево")
    ax.axhspan(t - ts, t + ts, color=COLORS[1], alpha=0.15, linewidth=0)
    ax.set_xscale("log")
    ax.set_xlabel("число деревьев")
    ax.set_ylabel("ошибка 1 − macro-F1 (CV)")
    ax.legend(frameon=False)
    save(fig, out, "forest_trees.png")


def plot_boosting(bc, out):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for i, (lr, d) in enumerate(bc.items()):
        it = np.arange(1, len(d["val_err"]) + 1)
        ax.plot(it, d["val_err"], color=COLORS[i], label=f"проверка, learning_rate = {lr}")
        ax.plot(it, d["train_err"], color=COLORS[i], linestyle=":", linewidth=1.5)
    ax.plot([], [], color="grey", linestyle=":", label="обучение")
    ax.set_xlabel("число итераций")
    ax.set_ylabel("ошибка 1 − macro-F1")
    ax.legend(frameon=False)
    save(fig, out, "boosting_iterations.png")


def plot_influence(inf, out):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
    for r, name in enumerate(("forest", "boosting")):
        for c, (p, d) in enumerate(inf[name].items()):
            ax = axes[r, c]
            labels = ["None" if v is None else str(v) for v in d["values"]]
            x = np.arange(len(labels))
            m, s = np.array(d["f1_mean"]), np.array(d["f1_std"])
            ax.errorbar(x, m, yerr=s, marker="o", color=COLORS[r], capsize=3)
            ax.set_xticks(x, labels)
            ax.set_xlabel(p)
            ax.set_title(LABEL[name], fontsize=9)
        axes[r, 0].set_ylabel("macro-F1 (CV)")
    fig.tight_layout()
    save(fig, out, "hyperparameters.png")


def plot_confusions(test, out):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, name in zip(axes.flat, MODEL_ORDER):
        cm = np.array(test[name]["confusion"])
        ax.imshow(cm, cmap="Blues")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                v = cm[i, j]
                col = "white" if v > cm.max() / 2 else "black"
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8, color=col)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_title(LABEL[name], fontsize=9)
        ax.grid(False)
        ax.set_xlabel("предсказанный класс", fontsize=8)
        ax.set_ylabel("истинный класс", fontsize=8)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    save(fig, out, "confusion_all.png")


def plot_final_confusion(test, final, out):
    cm = np.array(test[final]["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, axes = plt.subplots(2, 1, figsize=(7, 8), height_ratios=[1.3, 1])
    im = axes[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            col = "white" if cmn[i, j] > 0.5 else "black"
            axes[0].text(
                j, i, f"{cmn[i, j]:.2f}".replace(".", ","), ha="center", va="center", color=col
            )
    axes[0].set_xticks(range(len(CLASSES)), CLASSES)
    axes[0].set_yticks(range(len(CLASSES)), CLASSES)
    axes[0].set_xlabel("предсказанный класс")
    axes[0].set_ylabel("истинный класс")
    axes[0].grid(False)
    fig.colorbar(im, ax=axes[0], label="доля строки")
    f1 = [test[final]["f1_per_class"][str(c)] for c in CLASSES]
    axes[1].barh(range(len(CLASSES)), f1, color=COLORS[0], height=0.6)
    for i, v in enumerate(f1):
        axes[1].text(v + 0.02, i, f"{v:.2f}".replace(".", ","), va="center", fontsize=8)
    axes[1].set_yticks(range(len(CLASSES)), [f"{c}: {CLASS_NAMES[c]}" for c in CLASSES])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1.1)
    axes[1].set_xlabel("F1 на тесте")
    fig.tight_layout()
    save(fig, out, "confusion_final.png")


def plot_roc_models(sc, yte, fitted, out):
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    for i, name in enumerate(MODEL_ORDER):
        f = fitted[name]
        fpr, tpr = macro_roc(yte, sc[name], f.classes_)
        auc = auc_ovr_macro(yte, sc[name], f.classes_)
        style = "--" if name == "dummy" else "-"
        ax.plot(
            fpr,
            tpr,
            style,
            color=COLORS[i],
            label=f"{LABEL[name]}, AUC = {auc:.3f}".replace(".", ","),
        )
    ax.set_xlabel("FPR (доля ложных срабатываний)")
    ax.set_ylabel("TPR (полнота)")
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, out, "roc_models.png")


def plot_final_curves(sc, yte, f, hard, out):
    s = sc
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    fpr, tpr = macro_roc(yte, s, f.classes_)
    axes[0].plot(fpr, tpr, color="#333333", label="макроусреднение")
    for c in hard:
        j = list(f.classes_).index(c)
        i = CLASSES.index(c)
        a, b, _ = roc_curve(yte == c, s[:, j])
        axes[0].plot(a, b, color=COLORS[i], marker=MARKERS[i], markersize=4, label=f"класс {c}")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].set_aspect("equal")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    for i, c in enumerate(CLASSES):
        j = list(f.classes_).index(c)
        p, r, _ = precision_recall_curve(yte == c, s[:, j])
        ap = average_precision_score(yte == c, s[:, j])
        axes[1].plot(r, p, color=COLORS[i], label=f"класс {c}, AP = {ap:.2f}".replace(".", ","))
    axes[1].set_xlabel("полнота (recall)")
    axes[1].set_ylabel("точность (precision)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "roc_pr_final.png")


def plot_auc_spread(per, macro_splits, out):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    data = [per[c] for c in CLASSES] + [macro_splits]
    ax.boxplot(data, widths=0.5, medianprops={"color": COLORS[1]})
    ax.set_xticks(range(1, len(data) + 1), [f"класс {c}" for c in CLASSES] + ["макро"])
    ax.set_ylabel("ROC-AUC на разбиении CV")
    save(fig, out, "auc_spread.png")


def plot_importance(imp, coefs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1, 1.3])
    order = np.argsort(imp["mean"])
    axes[0].barh(
        np.array(FEATURES)[order],
        np.array(imp["mean"])[order],
        xerr=np.array(imp["std"])[order],
        color=COLORS[0],
        height=0.6,
    )
    axes[0].set_xlabel("падение macro-F1 при перестановке")
    W = np.array(coefs)
    v = np.abs(W).max()
    im = axes[1].imshow(W, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    axes[1].set_xticks(range(len(FEATURES)), FEATURES)
    axes[1].set_yticks(range(len(CLASSES)), [f"класс {c}" for c in CLASSES])
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], label="коэффициент (станд. признаки)")
    fig.tight_layout()
    save(fig, out, "interpretation.png")


# --------------------------------------------------------------------------- таблица


def table_md(m):
    lines = [
        (
            "| модель | поиск | гиперпараметры | CV macro-F1 | тест macro-F1 | тест bal. acc. "
            "| тест ROC-AUC OvR |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for name in MODEL_ORDER:
        t = m["search"][name]
        c = m["cv"][name]["f1_macro"]
        te = m["test"][name]["metrics"]
        p = ", ".join(f"{k}={v}" for k, v in t["best_params"].items()) or "—"
        lines.append(
            f"| {name} | {t['search']} | {p} | {c['mean']:.3f} ± {c['std']:.3f} | "
            f"{te['f1_macro']:.3f} | {te['balanced_accuracy']:.3f} | {te['roc_auc_ovr']:.3f} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--no-report", action="store_true", help="не собирать report.pdf")
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    raw_path = download_raw(cfg["data"])
    df = load(raw_path)
    sp = cfg["split"]
    tr, te = split(df, FEATURES, TARGET, sp["test_size"], cfg["seed"])
    X, y = df[FEATURES].to_numpy(), df[TARGET].to_numpy()
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    print(f"данные: {len(df)} образцов, обучение {len(tr)}, тест {len(te)}", flush=True)

    plot_eda(df, tr, te, out)
    print("подбор гиперпараметров", flush=True)
    search, raw = tune(cfg, Xtr, ytr)
    models = {n: tuned_model(cfg, n, search[n]["best_params"]) for n in MODEL_ORDER}
    print("сравнение моделей повторной CV", flush=True)
    cvres = cv_compare(cfg, models, Xtr, ytr)
    final = max(
        (n for n in MODEL_ORDER if n != "dummy"), key=lambda n: cvres[n]["f1_macro"]["mean"]
    )
    print(f"окончательная модель по CV macro-F1: {final}", flush=True)
    auc_cv = auc_per_class_cv(cfg, models[final], Xtr, ytr)
    print("кривые", flush=True)
    scal = scaling_check(cfg, models, Xtr, ytr)
    tc = tree_curves(cfg, Xtr, ytr)
    fc = forest_curve(cfg, search["forest"]["best_params"], Xtr, ytr)
    bc = boosting_curve(cfg, search["boosting"]["best_params"], Xtr, ytr)
    inf = influence(cfg, search, Xtr, ytr)

    if not args.no_report:
        from .extended import main as additional_experiment

        additional_experiment()
        from .nested import main as nested_cv
        from .sensitivity import main as sensitivity

        nested_cv()
        sensitivity()
        from .diagnosis import main as diagnosis

        diagnosis()

    print("оценка на тесте (один раз)", flush=True)
    test, fitted, sc = test_eval(cfg, models, Xtr, ytr, Xte, yte)
    f = fitted[final]
    boot = bootstrap_auc(yte, sc[final], f.classes_, cfg["curves"]["n_bootstrap"], cfg["seed"])
    ap_cls = {
        str(c): float(average_precision_score(yte == c, sc[final][:, j]))
        for j, c in enumerate(f.classes_)
    }
    hard = sorted(CLASSES, key=lambda c: test[final]["auc_per_class"][str(c)])[:2]
    pi = permutation_importance(
        f,
        Xte,
        yte,
        scoring="f1_macro",
        n_repeats=cfg["curves"]["n_permutation"],
        random_state=cfg["seed"],
        n_jobs=-1,
    )
    imp = {
        "mean": [float(x) for x in pi.importances_mean],
        "std": [float(x) for x in pi.importances_std],
    }
    coefs = fitted["logreg"].named_steps["clf"].coef_.tolist()
    # смешиваемые пары классов окончательной модели на тесте
    cm = np.array(test[final]["confusion"])
    pairs = [
        {"true": CLASSES[i], "pred": CLASSES[j], "n": int(cm[i, j])}
        for i in range(len(CLASSES))
        for j in range(len(CLASSES))
        if i != j and cm[i, j] > 0
    ]
    pairs.sort(key=lambda d: -d["n"])
    # CV-путаница окончательной модели (повторная CV), чтобы вывод не держался на 54 образцах
    folds = cv(sp["cv_folds"], sp["cv_repeats"], cfg["seed"])
    cm_cv = np.zeros((len(CLASSES), len(CLASSES)), int)
    for a, b in folds.split(Xtr, ytr):
        mm = clone(models[final]).fit(Xtr[a], ytr[a])
        cm_cv += confusion_matrix(ytr[b], mm.predict(Xtr[b]), labels=CLASSES)

    plot_cv_bars(cvres, final, out)
    plot_search(raw, out)
    plot_tree(tc, out)
    plot_forest(fc, out)
    plot_boosting(bc, out)
    plot_influence(inf, out)
    plot_confusions(test, out)
    plot_final_confusion(test, final, out)
    plot_roc_models(sc, yte, fitted, out)
    plot_final_curves(sc[final], yte, f, hard, out)
    plot_auc_spread(auc_cv, cvres[final]["roc_auc_ovr"]["splits"], out)
    plot_importance(imp, coefs, out)

    counts = df[TARGET].value_counts().reindex(CLASSES)
    m = {
        "command": COMMAND,
        "commit": git_commit(),
        "config": cfg,
        "data_source": cfg["data"]["source"],
        "data_url": cfg["data"]["url"],
        "data_sha256": sha256(raw_path),
        "n_samples": len(df),
        "class_counts": {str(c): int(counts[c]) for c in CLASSES},
        "split": {
            "method": "train_test_split, stratify=Type",
            "n_train": len(tr),
            "n_test": len(te),
            "train_counts": {str(c): int((ytr == c).sum()) for c in CLASSES},
            "test_counts": {str(c): int((yte == c).sum()) for c in CLASSES},
            "test_index": [int(i) for i in te],
        },
        "main_metric": "f1_macro",
        "search": search,
        "cv": cvres,
        "final_model": final,
        "scaling_check": scal,
        "tree_curves": tc,
        "forest_curve": fc,
        "boosting_curve": bc,
        "influence": inf,
        "test": test,
        "final": {
            "hard_classes": hard,
            "auc_cv_per_class": {
                str(c): {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
                for c, v in auc_cv.items()
            },
            "auc_test_ci95": {
                "per_class": {str(c): v for c, v in boot["per_class"].items()},
                "macro": boot["macro"],
            },
            "ap_per_class": ap_cls,
            "confused_pairs_test": pairs,
            "confusion_cv": cm_cv.tolist(),
            "permutation_importance": dict(
                zip(FEATURES, [{"mean": a, "std": b} for a, b in zip(imp["mean"], imp["std"])])
            ),
        },
        "logreg_coef": {str(c): dict(zip(FEATURES, row)) for c, row in zip(CLASSES, coefs)},
        "environment": environment(),
        "seconds": round(time.time() - t0, 1),
        "argv": sys.argv,
    }
    (out / "metrics.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=1, default=plain), encoding="utf-8"
    )
    table = table_md(json.loads((out / "metrics.json").read_text(encoding="utf-8")))
    (out / "table.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"готово за {m['seconds']} с", flush=True)
    if not args.no_report:
        build_report(["--metrics", str(out / "metrics.json")])


if __name__ == "__main__":
    main()

"""Единая точка входа: uv run python -m seismic_hazard.train --config configs/default.toml

Читает и проверяет данные, делит выборку, проверяет конвейер на синтетических данных,
исследует размер сети, активации, оптимизатор, скорость обучения, размер мини-батча,
weight decay и dropout, сравнивает сети с логистической регрессией и бустингом на повторной
стратифицированной проверке, оценивает финалистов на отложенном тесте (несколько
инициализаций), строит рисунки, пишет data/processed/metrics.json и собирает report.pdf.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import tomllib
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    r2_score,
    roc_curve,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)

from seismic_hazard.data import FEATURES, TARGET, download_raw, load, sha256
from seismic_hazard.model import (
    binary_metrics,
    fit_predict,
    make_preprocessor,
    n_params_formula,
    predict_net,
    train_net,
)

LIBS = ["torch", "numpy", "pandas", "scikit-learn", "matplotlib"]
BASELINES = ["dummy", "logreg", "hgb"]
NETS = ["narrow", "wide", "narrow_log", "wide_log"]
MODELS = BASELINES + NETS
LABELS = {
    "dummy": "Dummy (доля класса)",
    "logreg": "логистическая регрессия",
    "hgb": "HistGradientBoosting",
    "narrow": "MLP узкая",
    "wide": "MLP широкая",
    "narrow_log": "MLP узкая + log E",
    "wide_log": "MLP широкая + log E",
    "rule": "оценка seismic",
}
COLORS = {
    "dummy": "#9e9e9e",
    "logreg": "#1f77b4",
    "hgb": "#2ca02c",
    "narrow": "#ff7f0e",
    "wide": "#d62728",
    "narrow_log": "#9467bd",
    "wide_log": "#8c564b",
    "rule": "#000000",
}
plt.rcParams.update(
    {
        "font.size": 16,
        "axes.titlesize": 15,
        "axes.labelsize": 16,
        "legend.fontsize": 13,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


# ------------------------------------------------------------------ служебное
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


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "n_cpu": os.cpu_count(),
        "device": "cpu",
        "torch_threads_per_process": 1,
        "libraries": {name: version(name) for name in LIBS},
    }


def stats(values):
    v = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        "q025": float(np.quantile(v, 0.025)),
        "q975": float(np.quantile(v, 0.975)),
        "values": [float(x) for x in v],
    }


def short_hist(h, full=False):
    keys = ("train_loss", "val_loss", "grad_norm", "weight_norm", "grad_total")
    keys = keys if full else keys[:2]
    return {k: h[k] for k in keys}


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


def save(fig, out, name):
    fig.tight_layout()
    fit_to_page(fig)
    fig.savefig(out / name, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ параллельный запуск
def _worker(task, X, y):
    torch.set_num_threads(1)
    kind, spec, tr, ev, split_seed, init_seed, val_size, keep = task["args"]
    res = fit_predict(
        kind, spec, X.iloc[tr], y[tr], X.iloc[ev], y[ev], split_seed, init_seed, val_size, keep
    )
    return task["key"], res


def run_tasks(tasks, X, y, n_jobs):
    out = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_worker)(t, X, y) for t in tasks)
    return dict(out)


def task(key, kind, spec, tr, ev, split_seed, init_seed, val_size, keep=False):
    return {"key": key, "args": (kind, spec, tr, ev, split_seed, init_seed, val_size, keep)}


def net_spec(cfg, **over):
    spec = dict(cfg["train"])
    spec.update(over)
    return spec


def model_spec(cfg, name):
    if name in BASELINES:
        return "base", {"name": name}
    fin = cfg["finalists"]
    hidden = fin["narrow"] if name.startswith("narrow") else fin["wide"]
    return "net", net_spec(cfg, hidden=hidden, log_energy=name.endswith("_log"))


def arch(spec):
    return {
        "hidden": spec["hidden"],
        "activation": spec["activation"],
        "optimizer": spec["optimizer"],
        "lr": spec["lr"],
        "batch_size": spec["batch_size"],
        "weight_decay": spec["weight_decay"],
        "dropout": spec.get("dropout", 0.0),
        "log_energy": spec.get("log_energy", False),
    }


# ------------------------------------------------------------------ синтетическая проверка
def synthetic_check(cfg, out):
    """y = sin x + шум: сеть должна восстановить зависимость; при перемешанной цели --- нет."""
    s = cfg["synthetic"]
    rng = np.random.default_rng(cfg["seed"])
    x = rng.uniform(-s["x_max"], s["x_max"], s["n"])
    y = np.sin(x) + rng.normal(0, s["noise"], s["n"])
    y_shuf = rng.permutation(y)
    idx = np.arange(s["n"])
    i_tr, i_te = train_test_split(idx, test_size=0.25, random_state=cfg["seed"])
    i_fit, i_val = train_test_split(i_tr, test_size=0.2, random_state=cfg["seed"])
    hp = net_spec(cfg, hidden=s["hidden"], activation=s["activation"], lr=s["lr"])
    grid = np.linspace(-s["x_max"], s["x_max"], 400)
    res = {}
    for name, target in (("true", y), ("shuffled", y_shuf)):
        # стандартизация входа и цели только по обучающей части, прогноз в исходных единицах
        mx, sx = x[i_fit].mean(), x[i_fit].std()
        my, sy = target[i_fit].mean(), target[i_fit].std()

        def z(a, mx=mx, sx=sx):
            return ((a - mx) / sx).reshape(-1, 1)

        r = train_net(
            z(x[i_fit]),
            (target[i_fit] - my) / sy,
            z(x[i_val]),
            (target[i_val] - my) / sy,
            hp,
            cfg["seed"],
            task="regression",
        )
        pred_te = predict_net(r["net"], z(x[i_te])) * sy + my
        pred_grid = predict_net(r["net"], z(grid)) * sy + my
        dummy = np.full(len(i_te), target[i_fit].mean())
        res[name] = {
            "r2_test": float(r2_score(target[i_te], pred_te)),
            "r2_dummy": float(r2_score(target[i_te], dummy)),
            "rmse_test": float(np.sqrt(np.mean((target[i_te] - pred_te) ** 2))),
            "stop_epoch": r["stop_epoch"],
            "best_epoch": r["best_epoch"],
            "pred_grid": pred_grid.tolist(),
        }
        res[name]["_x"] = x[i_te]
        res[name]["_y"] = target[i_te]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, name, title in zip(axes, ("true", "shuffled"), ("исходная цель", "перемешанная цель")):
        d = res[name]
        ax.scatter(d.pop("_x"), d.pop("_y"), s=12, alpha=0.5, color="0.4", label="тест")
        ax.plot(grid, np.sin(grid), "k--", lw=1.5, label="sin x")
        ax.plot(grid, d["pred_grid"], color="#d62728", lw=2.5, label="сеть")
        ax.set_title(f"{title}: $R^2$ теста = {d['r2_test']:.3f}".replace(".", ","))
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend(loc="lower left")
    save(fig, out, "synthetic.png")
    for d in res.values():
        d.pop("pred_grid")
    return res


# ------------------------------------------------------------------ рисунки
def curve_plot(ax, hist, color, label, ls_val="-", lw=2.0):
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    ax.plot(ep, hist["val_loss"], ls_val, color=color, lw=lw, label=label)
    ax.plot(ep, hist["train_loss"], ":", color=color, lw=lw * 0.8)


def plot_capacity(cap, cfg, out):
    depths, widths = cfg["sensitivity"]["depths"], cfg["sensitivity"]["widths"]
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    for i, d in enumerate(depths):
        c = cmap(i / max(1, len(depths) - 1))
        rows = [cap[f"{d}x{w}"] for w in widths]
        p = [r["n_params"] for r in rows]
        axes[0].plot(p, [r["train_loss_last"]["mean"] for r in rows], ":o", color=c)
        axes[0].plot(p, [r["val_loss_last"]["mean"] for r in rows], "-s", color=c, label=f"{d} сл.")
        axes[1].errorbar(
            p,
            [r["pr_auc_best"]["mean"] for r in rows],
            yerr=[r["pr_auc_best"]["std"] for r in rows],
            fmt="-s",
            color=c,
            capsize=3,
            label=f"{d} сл., лучшая эпоха",
        )
        axes[1].plot(p, [r["pr_auc_last"]["mean"] for r in rows], ":o", color=c)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("число обучаемых параметров")
    axes[0].set_ylabel("BCE после последней эпохи")
    axes[0].set_title("обучение (пунктир) и проверка (сплошная)")
    axes[0].legend(title="глубина")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("число обучаемых параметров")
    axes[1].set_ylabel("PR-AUC на отложенном фолде")
    axes[1].set_title("лучшая эпоха (сплошная) и последняя (пунктир)")
    save(fig, out, "capacity.png")


def plot_capacity_curves(cap_hist, keys, out):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    cmap = plt.get_cmap("plasma")
    keys = [k for k in keys if k in cap_hist]
    for i, k in enumerate(keys):
        curve_plot(ax, cap_hist[k], cmap(i / len(keys)), k.replace("x", " сл. × ") + " нейр.")
    ax.set_yscale("log")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("BCE")
    ax.legend()
    save(fig, out, "capacity_curves.png")


def plot_factor(name, factor, values, labels, out, xlabel, logx=False):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.4, 1]})
    cmap = plt.get_cmap("viridis")
    for i, (v, lab) in enumerate(zip(values, labels)):
        curve_plot(axes[0], factor[v]["hist0"], cmap(i / max(1, len(values) - 1)), lab)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("эпоха")
    axes[0].set_ylabel("BCE")
    axes[0].set_title("фолд 1")
    axes[0].legend(fontsize=12)
    xs = np.arange(len(values)) if not logx else [max(v, 1e-6) for v in values]
    m = [factor[v]["pr_auc"]["mean"] for v in values]
    s = [factor[v]["pr_auc"]["std"] for v in values]
    axes[1].errorbar(xs, m, yerr=s, fmt="-o", capsize=4, color="#d62728")
    if logx:
        axes[1].set_xscale("log")
    else:
        axes[1].set_xticks(xs, labels)
        longest = max(len(part) for lab in labels for part in str(lab).split("\n"))
        if len(labels) * longest > 30:
            axes[1].tick_params(axis="x", rotation=40)
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("PR-AUC на отложенных фолдах")
    ax2 = axes[1].twinx()
    ax2.plot(xs, [factor[v]["stop_epoch"]["mean"] for v in values], "s--", color="0.5")
    ax2.set_ylabel("эпоха остановки", color="0.4")
    ax2.grid(False)
    save(fig, out, name)


def plot_diagnostics(diag, out):
    cases = [
        ("normal", "базовая сеть"),
        ("underfit", "недообучение: SGD, малый шаг"),
        ("diverge", "расходимость: SGD, большой шаг"),
        ("overfit", "переобучение: 4 × 256, без остановки"),
    ]
    fig, axes = plt.subplots(len(cases), 3, figsize=(14, 4.3 * len(cases)))
    for row, (key, title) in zip(axes, cases):
        h = diag[key]["history"]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        row[0].plot(ep, h["train_loss"], ":", lw=2, label="обучение")
        row[0].plot(ep, h["val_loss"], "-", lw=2, label="проверка")
        if diag[key]["best_epoch"]:
            row[0].axvline(diag[key]["best_epoch"], color="k", ls="--", lw=1)
        row[0].set_yscale("log")
        row[0].set_ylabel("BCE")
        row[1].set_title(title)
        row[0].legend(fontsize=10)
        # нулевую норму градиента (мёртвые нейроны) показываем на нижней границе 1e-8
        g = np.maximum(np.array(h["grad_norm"], dtype=float), 1e-8)
        w = np.array(h["weight_norm"], dtype=float)
        for j in range(g.shape[1]):
            lab = f"слой {j + 1}" if j < g.shape[1] - 1 else "выход"
            row[1].plot(ep, g[:, j], lw=1.5, label=lab)
            row[2].plot(ep, w[:, j], lw=1.5, label=lab)
        row[1].set_yscale("log")
        row[1].set_ylabel(r"$\|\nabla_W L\|$, ср. за эпоху")
        row[2].set_yscale("log")
        row[2].set_ylabel(r"$\|W\|_F$")
        row[2].legend(fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("эпоха")
    save(fig, out, "diagnostics.png")


def plot_learning_curves(runs, name, out):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    L = max(len(r["history"]["train_loss"]) for r in runs)

    def pad(key):
        a = np.full((len(runs), L), np.nan)
        for i, r in enumerate(runs):
            v = r["history"][key]
            a[i, : len(v)] = v
        return a

    for key, ls, lab, c in (
        ("train_loss", ":", "обучение", "#1f77b4"),
        ("val_loss", "-", "проверка", "#d62728"),
    ):
        a = pad(key)
        ep = np.arange(1, L + 1)
        for row in a:
            ax.plot(ep, row, ls, color=c, lw=0.8, alpha=0.5)
        ax.plot(ep, np.nanmean(a, 0), ls, color=c, lw=2.5, label=f"{lab}, среднее")
        ax.fill_between(ep, np.nanmin(a, 0), np.nanmax(a, 0), color=c, alpha=0.12)
    for i, r in enumerate(runs):
        ax.axvline(r["best_epoch"], color="k", ls="--", lw=1, label="ранняя остановка" * (i == 0))
    ax.set_xlabel("эпоха")
    ax.set_ylabel("BCE")
    ax.set_title(f"{LABELS[name]}, {len(runs)} инициализаций")
    ax.legend()
    save(fig, out, "learning_curves.png")


def plot_cv_box(cv, out):
    names = [n for n in MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))
    for ax, key, title in (
        (axes[0], "pr_auc", "PR-AUC"),
        (axes[1], "recall", "полнота опасного класса при пороге"),
    ):
        data = [cv[n][key]["values"] for n in names]
        bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.6)
        for patch, n in zip(bp["boxes"], names):
            patch.set_facecolor(COLORS[n])
            patch.set_alpha(0.5)
        ax.set_yticks(range(1, len(names) + 1), [LABELS[n] for n in names])
        ax.set_xlabel(title)
        if key == "recall":
            ax.axvline(cv["rule"]["recall"]["mean"], color="k", ls="--", label="оценка seismic")
            ax.legend(loc="lower right")
    axes[1].set_yticklabels([])
    save(fig, out, "cv_comparison.png")


def plot_paired(cv, sel, out):
    pairs = [
        (sel, "logreg", f"{LABELS[sel]} − лог. регрессия"),
        ("hgb", "logreg", "бустинг − лог. регрессия"),
        (sel + "_log", sel, f"{LABELS[sel]}: log E − исходная энергия"),
        ("wide", "narrow", "широкая − узкая сеть"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, key, title in ((axes[0], "pr_auc", "PR-AUC"), (axes[1], "recall", "полнота")):
        for i, (a, b, _) in enumerate(pairs):
            d = np.array(cv[a][key]["values"]) - np.array(cv[b][key]["values"])
            ax.scatter(
                d,
                np.full(len(d), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)),
                s=14,
                alpha=0.5,
            )
            lo, hi = np.quantile(d, [0.025, 0.975])
            ax.plot([lo, hi], [i, i], "k-", lw=3)
            ax.plot(d.mean(), i, "kD", ms=8)
        ax.axvline(0, color="r", lw=1)
        ax.set_yticks(range(len(pairs)), [p[2] for p in pairs] if key == "pr_auc" else [""] * 4)
        ax.set_xlabel(f"разность {title}\nна одном разбиении")
    save(fig, out, "paired_diff.png")


def plot_pr_cv(oof, y_dev, rule_point, prevalence, out, names):
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(11, 7))
    for n in names:
        curves = []
        for rep in oof[n]:
            p, r, _ = precision_recall_curve(y_dev, rep)
            # интерполированная точность: максимум точности при полноте не меньше заданной
            curves.append(np.interp(grid, r[::-1], np.maximum.accumulate(p)[::-1]))
        c = np.array(curves)
        ax.plot(grid, c.mean(0), color=COLORS[n], lw=2.5, label=LABELS[n])
        ax.fill_between(grid, c.min(0), c.max(0), color=COLORS[n], alpha=0.15)
    ax.plot(*rule_point[::-1], "k*", ms=16, label="оценка seismic (b = тревога)")
    ax.axhline(
        prevalence,
        color="0.5",
        ls="--",
        label=f"доля опасных смен {prevalence:.3f}".replace(".", ","),
    )
    ax.set_xlabel("полнота (доля пойманных опасных смен)")
    ax.set_ylabel("точность (доля опасных среди тревог)")
    ax.set_ylim(0, 0.6)
    ax.legend()
    save(fig, out, "pr_curves.png")


def plot_threshold(oof, y_dev, thr_mean, rule_counts, out, names):
    t = np.linspace(0, 0.5, 251)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    for n in names:
        missed = np.array([[((s <= x) & (y_dev == 1)).sum() for x in t] for s in oof[n]])
        false = np.array([[((s > x) & (y_dev == 0)).sum() for x in t] for s in oof[n]])
        for ax, a in ((axes[0], missed), (axes[1], false)):
            ax.plot(t, a.mean(0), color=COLORS[n], lw=2.5, label=LABELS[n])
            ax.fill_between(t, a.min(0), a.max(0), color=COLORS[n], alpha=0.15)
            ax.axvline(thr_mean[n], color=COLORS[n], ls="--", lw=1)
    axes[0].axhline(rule_counts[0], color="k", ls=":", label="оценка seismic")
    axes[1].axhline(rule_counts[1], color="k", ls=":", label="оценка seismic")
    axes[0].set_ylabel(f"пропущено опасных смен (из {int(y_dev.sum())})")
    axes[1].set_ylabel(f"ложных тревог (из {int((y_dev == 0).sum())} смен)")
    for ax in axes:
        ax.set_xlabel("порог вероятности опасного толчка")
        ax.legend()
    save(fig, out, "threshold.png")


def plot_test_curves(test, y_te, out):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))
    for n in MODELS:
        s = test[n]["runs"][0]["ev_score"]
        f, tp, _ = roc_curve(y_te, s)
        axes[0].plot(f, tp, color=COLORS[n], lw=2, label=LABELS[n])
        p, r, _ = precision_recall_curve(y_te, s)
        axes[1].plot(r, p, color=COLORS[n], lw=2, label=LABELS[n])
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set_xlabel("доля ложных тревог (FPR)")
    axes[0].set_ylabel("полнота (TPR)")
    axes[0].set_title("ROC, отложенный тест")
    axes[1].axhline(y_te.mean(), color="0.5", ls="--")
    axes[1].set_xlabel("полнота")
    axes[1].set_ylabel("точность")
    axes[1].set_title("точность — полнота, отложенный тест")
    axes[1].set_ylim(0, 0.8)
    axes[0].legend(fontsize=10)
    save(fig, out, "test_roc_pr.png")


def plot_confusion(test, names, out):
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.6))
    for ax, n in zip(axes, names):
        cm = np.array(test[n]["runs"][0]["metrics"]["confusion"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() * 0.6)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16)
        ax.set_xticks([0, 1], ["нет", "тревога"])
        ax.set_yticks([0, 1], ["спокойно", "толчок"])
        ax.set_xlabel("прогноз")
        ax.set_title(LABELS[n])
        ax.grid(False)
    axes[0].set_ylabel("факт (следующая смена)")
    save(fig, out, "confusion_test.png")


def plot_regimes(reg, names, out):
    regimes = ["W", "N"]
    rl = {"W": "добычная\nсмена (W)", "N": "подготовительная\nсмена (N)"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    width = 0.8 / len(names)
    for k, n in enumerate(names):
        for ax, key in ((axes[0], "recall"), (axes[1], "fpr")):
            m = [reg[r][n][key]["mean"] for r in regimes]
            s = [reg[r][n][key]["std"] for r in regimes]
            ax.bar(
                np.arange(2) + (k - (len(names) - 1) / 2) * width,
                m,
                width,
                yerr=s,
                capsize=3,
                color=COLORS[n],
                label=LABELS[n],
            )
    for ax, t in ((axes[0], "полнота опасного класса"), (axes[1], "доля ложных тревог")):
        ax.set_xticks(
            [0, 1], [f"{rl[r]}\nопасных:\n{reg[r]['n_pos']} из {reg[r]['n']}" for r in regimes]
        )
        ax.set_ylabel(t)
    axes[1].legend(fontsize=10)
    save(fig, out, "regimes.png")


# ------------------------------------------------------------------ эксперименты
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--no-report", action="store_true", help="не собирать report.pdf")
    args = ap.parse_args(argv)
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    seed, n_jobs = cfg["seed"], cfg["n_jobs"]
    sp = cfg["split"]
    vs = sp["val_size"]
    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    raw = download_raw(cfg["data"])
    df = load(raw)
    X, y = df[FEATURES], df[TARGET].to_numpy()
    idx = np.arange(len(y))
    dev, te = train_test_split(idx, test_size=sp["test_size"], stratify=y, random_state=seed)
    y_dev = y[dev]
    n_in = make_preprocessor().fit(X.iloc[dev]).transform(X.iloc[dev[:5]]).shape[1]
    print(f"данные: {len(y)} смен, опасных {y.sum()}; обучение {len(dev)}, тест {len(te)}")
    n_fits = {"net": 0, "base": 0}

    # 1. синтетическая проверка конвейера
    synth = synthetic_check(cfg, out)
    n_fits["net"] += 2
    print("синтетика:", {k: round(v["r2_test"], 3) for k, v in synth.items() if v})

    # 2. исследование чувствительности на обучающей части (StratifiedKFold)
    skf = StratifiedKFold(sp["sens_folds"], shuffle=True, random_state=seed)
    folds = [(dev[a], dev[b]) for a, b in skf.split(dev, y_dev)]
    S = cfg["sensitivity"]
    base = net_spec(cfg)
    tasks = []
    for d in S["depths"]:
        for w in S["widths"]:
            sp_ = net_spec(cfg, hidden=[w] * d, patience=None, max_epochs=S["capacity_epochs"])
            for k, (a, b) in enumerate(folds):
                tasks.append(
                    task(
                        ("cap", f"{d}x{w}", k), "net", sp_, a, b, seed + k, seed + k, vs, keep=True
                    )
                )
    factors = {
        "activation": [(v, net_spec(cfg, activation=v)) for v in S["activations"]],
        "lr": [(v, net_spec(cfg, lr=v)) for v in S["lrs"]],
        "batch": [(v, net_spec(cfg, batch_size=v)) for v in S["batch_sizes"]],
        "wd": [(v, net_spec(cfg, weight_decay=v)) for v in S["weight_decays"]],
        "optimizer": [(o, net_spec(cfg, optimizer=o, lr=lr)) for o, lr in S["optimizers"]],
        "dropout": [(v, net_spec(cfg, dropout=v)) for v in S["dropouts"]],
    }
    for f, items in factors.items():
        for v, sp_ in items:
            for k, (a, b) in enumerate(folds):
                tasks.append(task((f, v, k), "net", sp_, a, b, seed + k, seed + k, vs))
    fa, fb = folds[0]
    fails = {
        "normal": base,
        **{k: net_spec(cfg, patience=None, **v) for k, v in cfg["failures"].items()},
    }
    t0 = time.time()
    res = run_tasks(tasks, X, y, n_jobs)
    diag = {}
    for k, sp_ in fails.items():
        r = fit_predict("net", sp_, X.iloc[fa], y[fa], X.iloc[fb], y[fb], seed, seed, vs)
        diag[k] = {
            "history": r["history"],
            "best_epoch": r["best_epoch"],
            "stop_epoch": r["stop_epoch"],
            "diverged": r["diverged"],
            "pr_auc": r["metrics"]["pr_auc"],
            "spec": arch(sp_),
        }
    n_fits["net"] += len(tasks) + len(fails)
    print(f"чувствительность: {len(tasks)} обучений, {time.time() - t0:.0f} с")

    cap, cap_hist = {}, {}
    for d in S["depths"]:
        for w in S["widths"]:
            key = f"{d}x{w}"
            rs = [res[("cap", key, k)] for k in range(len(folds))]
            last = [
                average_precision_score(y[b], r["ev_score_last"]) for r, (_, b) in zip(rs, folds)
            ]
            cap[key] = {
                "depth": d,
                "width": w,
                "n_params": rs[0]["n_params"],
                "n_params_formula": n_params_formula(n_in, [w] * d),
                "pr_auc_best": stats([r["metrics"]["pr_auc"] for r in rs]),
                "pr_auc_last": stats(last),
                "train_loss_last": stats([r["history"]["train_loss"][-1] for r in rs]),
                "val_loss_last": stats([r["history"]["val_loss"][-1] for r in rs]),
                "val_loss_min": stats([min(r["history"]["val_loss"]) for r in rs]),
                "train_loss_best": stats([r["train_loss_best"] for r in rs]),
                "best_epoch": stats([r["best_epoch"] for r in rs]),
                "seconds": stats([r["seconds"] for r in rs]),
            }
            cap_hist[key] = short_hist(rs[0]["history"])
    sens = {}
    for f, items in factors.items():
        sens[f] = {}
        for v, sp_ in items:
            rs = [res[(f, v, k)] for k in range(len(folds))]
            sens[f][v] = {
                "pr_auc": stats([r["metrics"]["pr_auc"] for r in rs]),
                "recall": stats([r["metrics"]["recall"] for r in rs]),
                "best_val_loss": stats([r["val_loss_best"] for r in rs]),
                "stop_epoch": stats([r["stop_epoch"] for r in rs]),
                "best_epoch": stats([r["best_epoch"] for r in rs]),
                "seconds": stats([r["seconds"] for r in rs]),
                "n_params": rs[0]["n_params"],
                "diverged": int(sum(r["diverged"] for r in rs)),
                "hist0": short_hist(rs[0]["history"]),
            }
    plot_capacity(cap, cfg, out)
    plot_capacity_curves(cap_hist, ["1x8", "2x32", "4x64", "4x256"], out)
    plot_factor(
        "activation.png", sens["activation"], S["activations"], S["activations"], out, "активация"
    )
    plot_factor(
        "lr.png",
        sens["lr"],
        S["lrs"],
        [f"{v:g}" for v in S["lrs"]],
        out,
        "скорость обучения AdamW",
        logx=True,
    )
    plot_factor(
        "batch.png",
        sens["batch"],
        S["batch_sizes"],
        [str(v) if v else "весь" for v in S["batch_sizes"]],
        out,
        "размер мини-батча",
    )
    plot_factor(
        "weight_decay.png",
        sens["wd"],
        S["weight_decays"],
        [f"{v:g}" for v in S["weight_decays"]],
        out,
        "weight decay AdamW",
    )
    plot_factor(
        "optimizer.png",
        sens["optimizer"],
        [o for o, _ in S["optimizers"]],
        [f"{o}\nlr={lr:g}" for o, lr in S["optimizers"]],
        out,
        "оптимизатор",
    )
    plot_factor(
        "dropout.png",
        sens["dropout"],
        S["dropouts"],
        [f"{v:g}" for v in S["dropouts"]],
        out,
        "доля отключаемых нейронов (dropout)",
    )
    plot_diagnostics(diag, out)

    # 3. сравнение моделей: повторная стратифицированная проверка на обучающей части
    rskf = RepeatedStratifiedKFold(
        n_splits=sp["cv_folds"], n_repeats=sp["cv_repeats"], random_state=seed
    )
    splits = [(dev[a], dev[b]) for a, b in rskf.split(dev, y_dev)]
    tasks = []
    for j, (a, b) in enumerate(splits):
        for n in MODELS:
            kind, spec = model_spec(cfg, n)
            tasks.append(task(("cv", n, j), kind, spec, a, b, seed + 1000 + j, seed + j, vs))
    t0 = time.time()
    res = run_tasks(tasks, X, y, n_jobs)
    for n in MODELS:
        n_fits[model_spec(cfg, n)[0]] += len(splits)
    print(f"повторная проверка: {len(tasks)} обучений, {time.time() - t0:.0f} с")
    pos_in_dev = {g: i for i, g in enumerate(dev)}
    keys = ["pr_auc", "roc_auc", "recall", "fpr", "precision", "balanced_accuracy", "f1_macro"]
    cv, oof, oof_alarm, thr = {}, {}, {}, {}
    for n in MODELS:
        rs = [res[("cv", n, j)] for j in range(len(splits))]
        cv[n] = {k: stats([r["metrics"][k] for r in rs]) for k in keys}
        cv[n]["val_pr_auc"] = stats([r["val_metrics"]["pr_auc"] for r in rs])
        cv[n]["seconds"] = stats([r["seconds"] for r in rs])
        if model_spec(cfg, n)[0] == "net":
            cv[n]["stop_epoch"] = stats([r["stop_epoch"] for r in rs])
            cv[n]["best_epoch"] = stats([r["best_epoch"] for r in rs])
        if n == "logreg":
            cv[n]["C"] = stats([r["C"] for r in rs])
        if n == "hgb":
            cv[n]["n_iter"] = stats([r["n_iter"] for r in rs])
        thr[n] = float(np.mean([r["threshold"] for r in rs]))
        cv[n]["threshold"] = stats([r["threshold"] for r in rs])
        cv[n]["fpr_budget"] = stats([r["fpr_budget"] for r in rs])
        oof[n], oof_alarm[n] = [], []
        for rep in range(sp["cv_repeats"]):
            s, al = np.zeros(len(dev)), np.zeros(len(dev), bool)
            for f in range(sp["cv_folds"]):
                j = rep * sp["cv_folds"] + f
                pos = [pos_in_dev[g] for g in splits[j][1]]
                sc = np.array(res[("cv", n, j)]["ev_score"])
                s[pos] = sc
                al[pos] = sc > res[("cv", n, j)]["threshold"]
            oof[n].append(s)
            oof_alarm[n].append(al)
    # действующая оценка опасности seismic как правило тревоги
    rule_alarm = X.iloc[dev]["seismic"].to_numpy() != "a"
    rule_metrics = []
    for a, b in splits:
        al = X.iloc[b]["seismic"].to_numpy() != "a"
        rule_metrics.append(binary_metrics(y[b], al.astype(float), 0.5))
    cv["rule"] = {k: stats([m[k] for m in rule_metrics]) for k in keys if k not in ("pr_auc",)}
    sel = max(("narrow", "wide"), key=lambda n: cv[n]["pr_auc"]["mean"])
    paired = {}
    for a, b in (
        (sel, "logreg"),
        ("hgb", "logreg"),
        (sel + "_log", sel),
        ("wide", "narrow"),
        ("narrow", "logreg"),
        ("wide", "logreg"),
    ):
        paired[f"{a}-{b}"] = {
            k: stats(np.array(cv[a][k]["values"]) - np.array(cv[b][k]["values"]))
            for k in ("pr_auc", "recall", "fpr")
        }
    # режимы: тип смены
    shift = X.iloc[dev]["shift"].to_numpy()
    reg = {}
    for r in ("W", "N"):
        msk = shift == r
        reg[r] = {"n": int(msk.sum()), "n_pos": int(y_dev[msk].sum())}
        for n in ["logreg", "hgb", "narrow", "wide"]:
            rec = [al[msk & (y_dev == 1)].mean() for al in oof_alarm[n]]
            fpr = [al[msk & (y_dev == 0)].mean() for al in oof_alarm[n]]
            ap_ = [average_precision_score(y_dev[msk], s[msk]) for s in oof[n]]
            reg[r][n] = {"recall": stats(rec), "fpr": stats(fpr), "pr_auc": stats(ap_)}
        reg[r]["rule"] = {
            "recall": stats([rule_alarm[msk & (y_dev == 1)].mean()]),
            "fpr": stats([rule_alarm[msk & (y_dev == 0)].mean()]),
        }
    names_main = ["logreg", "hgb", "narrow", "wide"]
    plot_cv_box(cv, out)
    plot_paired(cv, sel, out)
    rule_point = (
        float(y_dev[rule_alarm].mean()),  # точность
        float(rule_alarm[y_dev == 1].mean()),  # полнота
    )
    plot_pr_cv(oof, y_dev, rule_point, float(y_dev.mean()), out, names_main)
    rule_counts = (int((~rule_alarm & (y_dev == 1)).sum()), int((rule_alarm & (y_dev == 0)).sum()))
    plot_threshold(oof, y_dev, thr, rule_counts, out, ["logreg", sel])
    plot_regimes(reg, names_main + ["rule"], out)

    # 4. отложенный тест: финалисты с несколькими инициализациями
    tasks = []
    n_inits = cfg["finalists"]["n_inits"]
    for n in MODELS:
        kind, spec = model_spec(cfg, n)
        for r in range(n_inits if kind == "net" else 1):
            tasks.append(task(("test", n, r), kind, spec, dev, te, seed, seed + r, vs))
    t0 = time.time()
    res = run_tasks(tasks, X, y, n_jobs)
    print(f"тест: {len(tasks)} обучений, {time.time() - t0:.0f} с")
    y_te = y[te]
    test = {}
    for n in MODELS:
        kind = model_spec(cfg, n)[0]
        R = n_inits if kind == "net" else 1
        n_fits[kind] += R
        rs = [res[("test", n, r)] for r in range(R)]
        test[n] = {
            "metrics": {k: stats([r["metrics"][k] for r in rs]) for k in keys},
            "val_pr_auc": stats([r["val_metrics"]["pr_auc"] for r in rs]),
            "seconds": stats([r["seconds"] for r in rs]),
            "runs": [
                {
                    "metrics": r["metrics"],
                    "threshold": r["threshold"],
                    "ev_score": r["ev_score"],
                    **(
                        {
                            "history": r["history"],
                            "val_score": r["val_score"],
                            "best_epoch": r["best_epoch"],
                            "stop_epoch": r["stop_epoch"],
                            "n_params": r["n_params"],
                        }
                        if kind == "net"
                        else {}
                    ),
                }
                for r in rs
            ],
        }
        if kind == "net":
            test[n]["stop_epoch"] = stats([r["stop_epoch"] for r in rs])
            test[n]["best_epoch"] = stats([r["best_epoch"] for r in rs])
            test[n]["n_params"] = rs[0]["n_params"]
    rule_te = X.iloc[te]["seismic"].to_numpy() != "a"
    test["rule"] = {"metrics": binary_metrics(y_te, rule_te.astype(float), 0.5)}
    # бутстреп тестовой части: выбранная сеть (инициализация 1) и логистическая регрессия
    rng = np.random.default_rng(seed)
    boot = {n: {"pr_auc": [], "recall": []} for n in (sel, "logreg", "hgb")}
    boot_diff = {"pr_auc": [], "recall": []}
    sc = {n: np.array(test[n]["runs"][0]["ev_score"]) for n in boot}
    th = {n: test[n]["runs"][0]["threshold"] for n in boot}
    for _ in range(sp["n_bootstrap"]):
        b = rng.integers(0, len(te), len(te))
        if y_te[b].sum() == 0:
            continue
        cur = {}
        for n in boot:
            ap_ = average_precision_score(y_te[b], sc[n][b])
            rec = float(((sc[n][b] > th[n]) & (y_te[b] == 1)).sum() / y_te[b].sum())
            boot[n]["pr_auc"].append(ap_)
            boot[n]["recall"].append(rec)
            cur[n] = (ap_, rec)
        boot_diff["pr_auc"].append(cur[sel][0] - cur["logreg"][0])
        boot_diff["recall"].append(cur[sel][1] - cur["logreg"][1])
    boot = {n: {k: stats(v) for k, v in d.items()} for n, d in boot.items()}
    boot_diff = {k: stats(v) for k, v in boot_diff.items()}
    for d in list(boot.values()) + [boot_diff]:
        for s_ in d.values():
            s_.pop("values")
    plot_learning_curves(test[sel]["runs"], sel, out)
    plot_test_curves(test, y_te, out)
    plot_confusion(test, ["logreg", "hgb", sel], out)

    seconds = time.time() - t_start
    for n in MODELS:  # оценки не нужны в JSON целиком, кроме выбранной сети
        for r in test[n]["runs"]:
            if n != sel:
                r.pop("ev_score")
            if "history" in r and n != sel:
                r["history"] = short_hist(r["history"])
    metrics = {
        "commit": git_commit(),
        "command": "uv run python -m seismic_hazard.train --config " + args.config,
        "config": cfg,
        "data_source": cfg["data"]["source"],
        "data_url": cfg["data"]["url"],
        "data_sha256": sha256(raw),
        "n_samples": len(y),
        "n_pos": int(y.sum()),
        "n_features_raw": len(FEATURES),
        "n_inputs": int(n_in),
        "shift_counts": {
            s: [int(((df["shift"] == s) & (y == c)).sum()) for c in (0, 1)] for s in ("W", "N")
        },
        "seismic_counts": {
            s: [int(((df["seismic"] == s) & (y == c)).sum()) for c in (0, 1)] for s in ("a", "b")
        },
        "split": {
            "method": "train_test_split(stratify=hazard), внутри обучающей части fit/val "
            "stratify, StratifiedKFold и RepeatedStratifiedKFold",
            "n_dev": len(dev),
            "n_test": len(te),
            "n_dev_pos": int(y_dev.sum()),
            "n_test_pos": int(y_te.sum()),
            "test_index": [int(i) for i in te],
        },
        "environment": environment(),
        "n_fits": n_fits,
        "seconds": seconds,
        "selected": sel,
        "synthetic": synth,
        "capacity": cap,
        "capacity_hist": cap_hist,
        "sensitivity": {f: {str(v): d for v, d in items.items()} for f, items in sens.items()},
        "diagnostics": diag,
        "cv": cv,
        "paired": paired,
        "regimes": reg,
        "rule_dev": {
            "precision": rule_point[0],
            "recall": rule_point[1],
            "fpr": float(rule_alarm[y_dev == 0].mean()),
            "missed": rule_counts[0],
            "false_alarms": rule_counts[1],
        },
        "threshold_mean": thr,
        "test": test,
        "bootstrap": {"models": boot, "diff_sel_minus_logreg": boot_diff},
        "specs": {n: arch(model_spec(cfg, n)[1]) for n in NETS},
        "n_params": {n: n_params_formula(n_in, model_spec(cfg, n)[1]["hidden"]) for n in NETS},
    }
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    write_table(metrics, out / "table.md")
    print(f"готово за {seconds:.0f} с; выбранная сеть: {sel}")
    if not args.no_report:
        from seismic_hazard import report

        from .timing import main as timed_experiment

        timed_experiment()
        report.main([])


def write_table(m, path):
    rows = [
        "| модель | PR-AUC (повт. проверка) | PR-AUC (тест) | полнота (тест) | FPR (тест) |",
        "|---|---|---|---|---|",
    ]
    for n in MODELS:
        c, t = m["cv"][n], m["test"][n]["metrics"]
        rows.append(
            f"| {LABELS[n]} | {c['pr_auc']['mean']:.3f} ± {c['pr_auc']['std']:.3f} | "
            f"{t['pr_auc']['mean']:.3f} ± {t['pr_auc']['std']:.3f} | "
            f"{t['recall']['mean']:.3f} | {t['fpr']['mean']:.3f} |"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

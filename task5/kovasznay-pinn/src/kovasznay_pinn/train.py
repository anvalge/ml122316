"""Единая точка входа: uv run python run.py (или python -m kovasznay_pinn.train).

Порядок: генерация и проверка точек (sha256) -> пробная тренировка на 10 % точек ->
обучение PINN с весами штрафа несжимаемости (0 — штраф отключён) и контрольной сети только по
граничным точкам, по n_runs инициализаций, с ранней остановкой по валидации -> однократная
оценка на тестовой сетке 32 x 32 -> графики, таблицы, metrics.json -> сборка report.pdf.
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
import tomllib
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from kovasznay_pinn import data
from kovasznay_pinn import model as M

LIBS = ["torch", "numpy", "matplotlib"]
CONTROL = "bc_only"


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


def environment(cfg):
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_threads": cfg["torch_threads"],
        "libraries": {name: version(name) for name in LIBS},
    }


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def variant_name(w_div):
    return f"pinn_w{w_div:g}"


def run_specs(cfg):
    """Все обучения: PINN при каждом весе штрафа и контрольная сеть, n_runs инициализаций."""
    seeds = [cfg["seed"] + i for i in range(cfg["n_runs"])]
    specs = []
    for w in cfg["ablation"]["div_weights"]:
        for s in seeds:
            specs.append({"name": variant_name(w), "kind": "pinn", "w_div": w, "seed": s})
    for s in seeds:
        specs.append({"name": CONTROL, "kind": "control", "w_div": 0.0, "seed": s})
    return specs


def tensors(pts, fraction=1.0):
    """Точки обучения и валидации как тензоры; fraction < 1 — пробная тренировка."""

    def head(a):
        return a[: max(1, round(len(a) * fraction))]

    ti, tb = head(pts["train_interior"]), head(pts["train_boundary"])
    vi, vb = pts["val_interior"], pts["val_boundary"]
    t = torch.tensor
    return {
        "xi": t(ti[:, :2]),
        "xb": t(tb[:, :2]),
        "ub": t(tb[:, 2:4]),
        "vxi": t(vi[:, :2]),
        "vxb": t(vb[:, :2]),
        "vub": t(vb[:, 2:4]),
        "n_interior": len(ti),
        "n_boundary": len(tb),
    }


def weights(cfg, spec):
    tr = cfg["train"]
    if spec["kind"] == "control":
        return {"mom": 0.0, "div": 0.0, "bc": tr["w_bc"]}
    return {"mom": tr["w_mom"], "div": spec["w_div"], "bc": tr["w_bc"]}


def train_one(cfg, spec, fraction=1.0, max_steps=None):
    """Обучение одной сети с ранней остановкой; возвращает лучшие веса и историю."""
    torch.set_num_threads(cfg["torch_threads"])
    torch.set_default_dtype(torch.float64)
    rss0 = peak_rss_mb()
    tr, re, box = cfg["train"], cfg["problem"]["re"], data.box_of(cfg)
    pts = data.load(cfg["data"]["raw_file"])
    T = tensors(pts, fraction)
    w = weights(cfg, spec)
    control = spec["kind"] == "control"
    xi, vxi = (None, None) if control else (T["xi"], T["vxi"])
    steps = max_steps or tr["max_steps"]

    torch.manual_seed(spec["seed"])
    net = M.PINN(cfg["model"]["hidden"], box)
    opt = torch.optim.Adam(net.parameters(), lr=tr["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=tr["lr_min"])

    def val_terms():
        terms = M.loss_terms(net, vxi, T["vxb"], T["vub"], re)
        return {k: float(v.detach()) for k, v in terms.items()}

    hist = {"step": [], "train": [], "val": [], "train_terms": [], "val_terms": [], "lr": []}
    best, best_step, best_state, bad = np.inf, 0, None, 0
    reason = "max_steps"
    cpu0, wall0 = time.process_time(), time.perf_counter()
    for step in range(steps + 1):
        opt.zero_grad()
        terms = M.loss_terms(net, xi, T["xb"], T["ub"], re)
        loss = M.total_loss(terms, w)
        if step % tr["eval_every"] == 0 or step == steps:
            vt = val_terms()
            vloss = sum(w[k] * vt[k] for k in vt if w.get(k, 0.0) > 0)
            hist["step"].append(step)
            hist["train"].append(float(loss.detach()))
            hist["val"].append(vloss)
            hist["train_terms"].append({k: float(v.detach()) for k, v in terms.items()})
            hist["val_terms"].append(vt)
            hist["lr"].append(opt.param_groups[0]["lr"])
            if vloss < best:
                best, best_step, bad = vloss, step, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
            if bad >= tr["patience"]:
                reason = "early_stopping"
                break
            if time.process_time() - cpu0 > tr["max_cpu_seconds"]:
                reason = "cpu_budget"
                break
        if step == steps:
            break
        loss.backward()
        opt.step()
        sch.step()
    net.load_state_dict(best_state)
    return {
        "spec": spec,
        "weights": w,
        "state": best_state,
        "history": hist,
        "best_step": best_step,
        "last_step": hist["step"][-1],
        "max_steps": steps,
        "stop_reason": reason,
        "best_val": best,
        "cpu_seconds": time.process_time() - cpu0,
        "wall_seconds": time.perf_counter() - wall0,
        "peak_rss_mb": peak_rss_mb(),
        "rss_before_mb": rss0,
        "n_params": M.n_params(net),
        "n_interior": 0 if control else T["n_interior"],
        "n_boundary": T["n_boundary"],
    }


def evaluate(cfg, res, pts):
    """Однократная оценка на тестовой сетке."""
    net = M.PINN(cfg["model"]["hidden"], data.box_of(cfg))
    net.load_state_dict(res["state"])
    test = pts["test"]
    pred = M.predict(net, test[:, :2], cfg["problem"]["re"])
    return M.field_metrics(pred, test[:, 2:], test[:, :2], data.box_of(cfg)), net


def exact_residual(cfg, xy):
    """Невязка точного решения через autograd: проверка уравнений и кода невязки."""
    re = cfg["problem"]["re"]
    t = torch.tensor(xy, dtype=torch.float64, requires_grad=True)
    u, v, p = data.exact(t[:, 0:1], t[:, 1:2], re, xp=torch)
    r_x, r_y, r_c = M.residuals(torch.cat([u, v, p], dim=1), t, re)
    return {
        "mom_rms": M.rms(torch.hypot(r_x, r_y).detach().numpy()),
        "div_rms": M.rms(r_c.detach().numpy()),
    }


def summarize(values):
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "runs": a.tolist(),
    }


def aggregate(runs):
    """Среднее и стандартное отклонение по инициализациям для каждого варианта."""
    out = {}
    for name in dict.fromkeys(r["spec"]["name"] for r in runs):
        rs = [r for r in runs if r["spec"]["name"] == name]
        keys = rs[0]["test"].keys()
        out[name] = {k: summarize([r["test"][k] for r in rs]) for k in keys}
        for k in ["best_step", "last_step", "cpu_seconds", "wall_seconds", "peak_rss_mb"]:
            out[name][k] = summarize([r[k] for r in rs])
        out[name]["n_params"] = rs[0]["n_params"]
        out[name]["w_div"] = rs[0]["spec"]["w_div"]
        out[name]["stop_reasons"] = [r["stop_reason"] for r in rs]
    return out


def table_md(m):
    head = (
        "| Модель | отн. L2 u | отн. L2 v | отн. L2 p | RMS div u | RMS невязки импульса | "
        "RMS ошибки ГУ | шаг остановки | CPU, с | параметров |"
    )
    lines = [head, "|---|---|---|---|---|---|---|---|---|---|"]
    for name, a in m["summary"].items():

        def f(k, a=a):
            return f"{a[k]['mean']:.4f} ± {a[k]['std']:.4f}"

        lines.append(
            f"| {name} | {f('rel_l2_u')} | {f('rel_l2_v')} | {f('rel_l2_p')} | {f('div_rms')} | "
            f"{f('mom_rms')} | {f('bc_rms')} | {a['best_step']['mean']:.0f} | "
            f"{a['cpu_seconds']['mean']:.0f} | {a['n_params']} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- графики

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.titlesize": 13,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

LABELS = {"bc_only": "контроль: только ГУ"}


def label(name):
    if name in LABELS:
        return LABELS[name]
    return "PINN, $w_{div}$ = " + name.removeprefix("pinn_w")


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
    fit_to_page(fig, max_h=TEXT_H_IN)
    fig.savefig(Path(out) / name)
    plt.close(fig)
    return name


def run_of(runs, name, seed):
    return next(r for r in runs if r["spec"]["name"] == name and r["spec"]["seed"] == seed)


def plot_architecture(cfg, n_params, out):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="k"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15))

    h = cfg["model"]["hidden"]
    box(0.1, 3.3, 1.5, 1.2, "вход\n$(x, y)$", "#e8f0fe")
    box(2.1, 3.3, 1.6, 1.2, "приведение\nк $[-1,1]^2$", "#f1f3f4")
    for i, w in enumerate(h):
        box(4.2 + i * 1.55, 3.3, 1.3, 1.2, f"Linear\n{w}, tanh", "#fef7e0")
    xo = 4.2 + len(h) * 1.55
    box(xo, 3.3, 1.6, 1.2, "Linear 3\n$u, v, p$", "#e6f4ea")
    arrow(1.6, 3.9, 2.1, 3.9)
    arrow(3.7, 3.9, 4.2, 3.9)
    for i in range(len(h)):
        arrow(5.5 + i * 1.55, 3.9, 5.75 + i * 1.55, 3.9)
    box(5.2, 1.2, 3.6, 1.3, "torch.autograd:\n$u_x, u_y, u_{xx}, \\ldots, p_x, p_y$", "#f1f3f4")
    arrow(xo + 0.8, 3.3, 8.2, 2.5)
    box(
        0.1,
        0.2,
        4.6,
        2.3,
        "$L = w_{mom} L_{mom}$\n$+\\, w_{div} L_{div}$\n$+\\, w_{bc} L_{bc}$",
        "#fce8e6",
    )
    arrow(5.2, 1.85, 4.7, 1.6)
    box(9.3, 0.2, 2.6, 2.3, "граница:\n$u, v$ точного\nрешения", "#e8f0fe")
    arrow(9.3, 1.35, 4.7, 0.9)
    ax.text(
        6.0,
        4.85,
        f"полносвязная сеть {len(h)}×{h[0]}, {n_params} параметров",
        ha="center",
        fontsize=13,
    )
    return save(fig, out, "architecture.png")


def plot_points(cfg, pts, out):
    fig, ax = plt.subplots(figsize=(8, 8))
    ti, tb = pts["train_interior"], pts["train_boundary"]
    vi, vb, te = pts["val_interior"], pts["val_boundary"], pts["test"]
    ax.scatter(ti[:, 0], ti[:, 1], s=6, c="tab:blue", label=f"коллокации, обучение ({len(ti)})")
    ax.scatter(tb[:, 0], tb[:, 1], s=18, c="tab:red", label=f"граница, обучение ({len(tb)})")
    ax.scatter(
        vi[:, 0],
        vi[:, 1],
        s=14,
        marker="^",
        c="tab:orange",
        label=f"валидация: внутри ({len(vi)}) и на границе ({len(vb)})",
    )
    ax.scatter(vb[:, 0], vb[:, 1], s=14, marker="^", c="tab:orange")
    ax.scatter(
        te[:, 0],
        te[:, 1],
        s=8,
        marker="s",
        facecolors="none",
        edgecolors="k",
        linewidths=0.6,
        label=f"тест: сетка 32×32 ({len(te)})",
    )
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    return save(fig, out, "points.png")


def plot_learning(runs, names, seed, out):
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 4.2 * len(names)), sharex=True)
    for ax, name in zip(axes, names):
        r = run_of(runs, name, seed)
        h = r["history"]
        ax.semilogy(h["step"], h["train"], label="обучение", lw=1.8)
        ax.semilogy(h["step"], h["val"], label="валидация", lw=1.8)
        ax.axvline(
            r["best_step"],
            color="k",
            ls="--",
            lw=1.2,
            label=f"лучшая валидация, шаг {r['best_step']}",
        )
        if r["stop_reason"] == "early_stopping":
            ax.axvline(
                r["last_step"],
                color="tab:red",
                ls=":",
                lw=1.5,
                label=f"ранняя остановка, шаг {r['last_step']}",
            )
        ax.set_title(label(name))
        ax.set_ylabel("функция потерь $L$")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("шаг Adam")
    fig.tight_layout()
    return save(fig, out, "learning_curves.png")


def fields_on(net, xy, re):
    return M.predict(net, xy, re)


def plot_fields(cfg, net, out):
    re, box = cfg["problem"]["re"], data.box_of(cfg)
    n = cfg["data"]["plot_grid"]
    xy = data.grid(n, box)
    gx, gy = xy[:, 0].reshape(n, n), xy[:, 1].reshape(n, n)
    u, v, p = data.exact(xy[:, 0], xy[:, 1], re)
    pr = fields_on(net, xy, re)
    sets = [("аналитическое решение", u, v, p), ("PINN", pr["u"], pr["v"], pr["p"])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    smax = max(np.hypot(s[1], s[2]).max() for s in sets)
    pv = [s[3] - s[3].mean() for s in sets]
    pmin, pmax = min(a.min() for a in pv), max(a.max() for a in pv)
    k = max(1, n // 17)
    for j, (title, uu, vv, _) in enumerate(sets):
        ax = axes[0, j]
        sp = np.hypot(uu, vv).reshape(n, n)
        im = ax.contourf(gx, gy, sp, levels=np.linspace(0, smax, 31), cmap="viridis")
        ax.quiver(
            gx[::k, ::k],
            gy[::k, ::k],
            uu.reshape(n, n)[::k, ::k],
            vv.reshape(n, n)[::k, ::k],
            color="w",
            scale=30,
            width=0.004,
        )
        ax.set_title(f"{title}:\nскорость $(u, v)$ и $|\\mathbf{{u}}|$")
        fig.colorbar(im, ax=ax, shrink=0.85)
        ax = axes[1, j]
        im = ax.contourf(
            gx, gy, pv[j].reshape(n, n), levels=np.linspace(pmin, pmax, 31), cmap="RdBu_r"
        )
        ax.set_title(f"{title}:\n$p - \\bar p$")
        fig.colorbar(im, ax=ax, shrink=0.85)
    for ax in axes.ravel():
        ax.set_aspect("equal")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
    fig.tight_layout()
    return save(fig, out, "fields.png")


def plot_divergence(cfg, runs, nets, summary, weights, seed, out):
    re, box = cfg["problem"]["re"], data.box_of(cfg)
    n = cfg["data"]["plot_grid"]
    xy = data.grid(n, box)
    gx, gy = xy[:, 0].reshape(n, n), xy[:, 1].reshape(n, n)
    tg = data.grid(cfg["data"]["test_grid"], box)
    names = [f"pinn_w{w:g}" for w in weights]
    divs = {nm: fields_on(nets[(nm, seed)], xy, re)["div"] for nm in names}
    dt = {nm: fields_on(nets[(nm, seed)], tg, re)["div"] for nm in names}
    lim = max(np.abs(d).max() for d in divs.values())
    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(2, 2)
    for j, nm in enumerate(names):
        ax = fig.add_subplot(gs[0, j])
        im = ax.contourf(
            gx, gy, divs[nm].reshape(n, n), levels=np.linspace(-lim, lim, 31), cmap="RdBu_r"
        )
        ax.set_title(f"$\\nabla\\cdot\\mathbf{{u}}$, {label(nm)}")
        ax.set_aspect("equal")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        fig.colorbar(im, ax=ax, shrink=0.85)
    ax = fig.add_subplot(gs[1, 0])
    bins = np.linspace(-lim, lim, 41)
    for nm in names:
        ax.hist(dt[nm], bins=bins, alpha=0.55, label=f"{label(nm)}: RMS = {M.rms(dt[nm]):.3g}")
    ax.set_xlabel("$\\nabla\\cdot\\mathbf{u}$ на тестовой сетке 32×32")
    ax.set_ylabel("число узлов")
    ax.legend(fontsize=10)
    ax = fig.add_subplot(gs[1, 1])
    for k, nm in enumerate(names):
        s = summary[nm]["div_rms"]
        ax.bar(k, s["mean"], yerr=s["std"], capsize=6, color=f"C{k}")
        ax.plot([k] * len(s["runs"]), s["runs"], "ko", ms=4)
    ax.set_xticks(range(len(names)), [label(nm) for nm in names], fontsize=10)
    ax.set_ylabel("RMS $\\nabla\\cdot\\mathbf{u}$ (тест)")
    ax.set_title("норма дивергенции по инициализациям")
    fig.tight_layout()
    return save(fig, out, "divergence.png")


def plot_ablation(summary, order, out):
    fig, axes = plt.subplots(2, 1, figsize=(11, 10))
    x = np.arange(len(order))
    groups = [
        (
            axes[0],
            [("rel_l2_u", "$u$"), ("rel_l2_v", "$v$"), ("rel_l2_p", "$p - \\bar p$")],
            "относительная ошибка $L_2$",
            "статистическая ошибка на тестовой сетке",
        ),
        (
            axes[1],
            [
                ("div_rms", "RMS $\\nabla\\cdot\\mathbf{u}$"),
                ("mom_rms", "RMS невязки импульса"),
                ("bc_rms", "RMS ошибки ГУ"),
            ],
            "значение",
            "физическая ошибка на тестовой сетке",
        ),
    ]
    for ax, keys, ylab, title in groups:
        wdt = 0.8 / len(keys)
        for i, (k, lab) in enumerate(keys):
            mean = [summary[nm][k]["mean"] for nm in order]
            std = [summary[nm][k]["std"] for nm in order]
            ax.bar(x + (i - 1) * wdt, mean, wdt, yerr=std, capsize=4, label=lab)
        ax.set_yscale("log")
        ax.set_xticks(x, [label(nm) for nm in order], fontsize=11)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return save(fig, out, "ablation.png")


def perimeter(n, box):
    """Точки на границе по длине дуги s (против часовой стрелки от (x0, y0))."""
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    s = np.linspace(0, 2 * (w + h), n, endpoint=False)
    pts = []
    for t in s:
        if t < w:
            pts.append((x0 + t, y0))
        elif t < w + h:
            pts.append((x1, y0 + t - w))
        elif t < 2 * w + h:
            pts.append((x1 - (t - w - h), y1))
        else:
            pts.append((x0, y1 - (t - 2 * w - h)))
    return s, np.array(pts), [w, w + h, 2 * w + h]


def plot_residuals(cfg, nets, main, control, seed, out):
    re, box = cfg["problem"]["re"], data.box_of(cfg)
    n = cfg["data"]["plot_grid"]
    xy = data.grid(n, box)
    gx, gy = xy[:, 0].reshape(n, n), xy[:, 1].reshape(n, n)
    pr = fields_on(nets[(main, seed)], xy, re)
    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(2, 2)
    maps = [
        (np.hypot(pr["r_x"], pr["r_y"]), "$|\\mathbf{r}_{mom}|$ (импульс)", "magma"),
        (np.abs(pr["div"]), "$|\\nabla\\cdot\\mathbf{u}|$ (неразрывность)", "magma"),
    ]
    for j, (val, title, cmap) in enumerate(maps):
        ax = fig.add_subplot(gs[0, j])
        im = ax.contourf(gx, gy, val.reshape(n, n), levels=30, cmap=cmap)
        ax.set_title(f"{label(main)}:\n{title}")
        ax.set_aspect("equal")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        fig.colorbar(im, ax=ax, shrink=0.85)
    ax = fig.add_subplot(gs[1, :])
    s, bp, corners = perimeter(400, box)
    u, v, _ = data.exact(bp[:, 0], bp[:, 1], re)
    for nm in [main, control]:
        q = fields_on(nets[(nm, seed)], bp, re)
        ax.semilogy(s, np.hypot(q["u"] - u, q["v"] - v), label=label(nm), lw=1.5)
    for c in corners:
        ax.axvline(c, color="gray", ls=":", lw=1)
    ax.set_xlabel("длина дуги вдоль границы $s$ (от угла $(x_{min}, y_{min})$ против часовой)")
    ax.set_ylabel("$|\\mathbf{u} - \\mathbf{u}^*|$ на границе")
    ax.set_title("ошибка граничного условия")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return save(fig, out, "residuals.png")


def plot_profiles(cfg, nets, names, seed, out):
    re, box = cfg["problem"]["re"], data.box_of(cfg)
    x0, x1, y0, y1 = box
    tg = data.grid(cfg["data"]["test_grid"], box)
    m = 200
    ys = np.linspace(y0, y1, m)
    xs = np.linspace(x0, x1, m)
    line_y = np.column_stack([np.zeros(m), ys])
    line_x = np.column_stack([xs, np.zeros(m)])
    fig, axes = plt.subplots(3, 1, figsize=(11, 13))
    eu, ev, _ = data.exact(line_y[:, 0], line_y[:, 1], re)
    _, _, ep = data.exact(line_x[:, 0], line_x[:, 1], re)
    ep_shift = data.exact(tg[:, 0], tg[:, 1], re)[2].mean()
    axes[0].plot(ys, eu, "k-", lw=3, label="аналитика")
    axes[1].plot(ys, ev, "k-", lw=3, label="аналитика")
    axes[2].plot(xs, ep - ep_shift, "k-", lw=3, label="аналитика")
    for k, nm in enumerate(names):
        net = nets[(nm, seed)]
        a = fields_on(net, line_y, re)
        b = fields_on(net, line_x, re)
        shift = fields_on(net, tg, re)["p"].mean()
        axes[0].plot(ys, a["u"], f"C{k}--", lw=1.8, label=label(nm))
        axes[1].plot(ys, a["v"], f"C{k}--", lw=1.8, label=label(nm))
        axes[2].plot(xs, b["p"] - shift, f"C{k}--", lw=1.8, label=label(nm))
    axes[0].set(xlabel="$y$ (при $x = 0$)", ylabel="$u$")
    axes[1].set(xlabel="$y$ (при $x = 0$)", ylabel="$v$")
    axes[2].set(xlabel="$x$ (при $y = 0$)", ylabel="$p - \\bar p$")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10)
    fig.tight_layout()
    return save(fig, out, "profiles.png")


def plot_pilot(pilot, out):
    h = pilot["history"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.semilogy(h["step"], h["train"], label="обучение (10 % точек)")
    ax.semilogy(h["step"], h["val"], label="валидация")
    ax.set_xlabel("шаг Adam")
    ax.set_ylabel("функция потерь $L$")
    ax.grid(alpha=0.3)
    ax.legend()
    return save(fig, out, "pilot.png")


def failure_analysis(cfg, nets, main, no_div, seed, out):
    """Два характерных неудачных примера: v без штрафа div и входная кромка x = x_min."""
    re, box = cfg["problem"]["re"], data.box_of(cfg)
    x0 = box[0]
    n = cfg["data"]["plot_grid"]
    xy = data.grid(n, box)
    gx, gy = xy[:, 0].reshape(n, n), xy[:, 1].reshape(n, n)
    u, v, _ = data.exact(xy[:, 0], xy[:, 1], re)
    a = fields_on(nets[(no_div, seed)], xy, re)
    b = fields_on(nets[(main, seed)], xy, re)
    err = np.hypot(b["u"] - u, b["v"] - v)

    tg = data.grid(cfg["data"]["test_grid"], box)
    tu, tv, _ = data.exact(tg[:, 0], tg[:, 1], re)
    tb = fields_on(nets[(main, seed)], tg, re)
    terr = np.hypot(tb["u"] - tu, tb["v"] - tv)
    strip = tg[:, 0] <= x0 + 0.25
    ta = fields_on(nets[(no_div, seed)], tg, re)
    imax = int(np.argmax(terr))
    stats = {
        "FailNoDivU": M.rel_l2(ta["u"], tu),
        "FailNoDivV": M.rel_l2(ta["v"], tv),
        "FailNoDivDiv": M.rms(ta["div"]),
        "FailStripRmse": M.rms(terr[strip]),
        "FailRestRmse": M.rms(terr[~strip]),
        "FailMaxErr": float(terr[imax]),
        "FailMaxX": float(tg[imax, 0]),
        "FailMaxY": float(tg[imax, 1]),
        "FailAmpLeft": float(np.exp(data.lam(re) * x0)),
        "FailAmpRight": float(np.exp(data.lam(re) * box[1])),
    }

    fig = plt.figure(figsize=(12, 15))
    gs = fig.add_gridspec(3, 2)
    lim = max(np.abs(v).max(), np.abs(a["v"]).max())
    for j, (val, title) in enumerate([(v, "аналитика: $v$"), (a["v"], f"{label(no_div)}: $v$")]):
        ax = fig.add_subplot(gs[0, j])
        im = ax.contourf(
            gx, gy, val.reshape(n, n), levels=np.linspace(-lim, lim, 31), cmap="RdBu_r"
        )
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        fig.colorbar(im, ax=ax, shrink=0.85)
    ax = fig.add_subplot(gs[1, 0])
    im = ax.contourf(gx, gy, err.reshape(n, n), levels=30, cmap="magma")
    ax.axvline(x0 + 0.25, color="w", ls="--", lw=1.2)
    ax.set_title(f"{label(main)}:\n$|\\mathbf{{u}} - \\mathbf{{u}}^*|$")
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    fig.colorbar(im, ax=ax, shrink=0.85)
    ax = fig.add_subplot(gs[1, 1])
    ax.contourf(gx, gy, np.hypot(u, v).reshape(n, n), levels=30, cmap="viridis")
    ax.set_title("аналитика: $|\\mathbf{u}|$")
    ax.set_aspect("equal")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax = fig.add_subplot(gs[2, :])
    xs = gx[0]
    ax.semilogy(
        xs,
        np.sqrt((err.reshape(n, n) ** 2).mean(axis=0)),
        lw=2,
        label=f"RMS по $y$ ошибки скорости, {label(main)}",
    )
    ax.semilogy(
        xs, np.exp(data.lam(re) * xs), "k--", lw=1.5, label="амплитуда возмущения $e^{\\lambda x}$"
    )
    ax.set_xlabel("$x$")
    ax.set_ylabel("значение")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return save(fig, out, "failures.png"), stats


def make_plots(cfg, pts, runs, nets, summary, pilot, main, control, out):
    seed = cfg["seed"]
    order = [f"pinn_w{w:g}" for w in cfg["ablation"]["div_weights"]] + [control]
    no_div = f"pinn_w{0.0:g}"
    figs = [
        plot_architecture(cfg, runs[0]["n_params"], out),
        plot_points(cfg, pts, out),
        plot_pilot(pilot, out),
        plot_learning(runs, [main, no_div, control], seed, out),
        plot_fields(cfg, nets[(main, seed)], out),
        plot_divergence(cfg, runs, nets, summary, cfg["ablation"]["compare_weights"], seed, out),
        plot_ablation(summary, order, out),
        plot_residuals(cfg, nets, main, control, seed, out),
        plot_profiles(cfg, nets, [main, no_div, control], seed, out),
    ]
    name, stats = failure_analysis(cfg, nets, main, no_div, seed, out)
    figs.append(name)
    return figs, stats


def replot(cfg, pts, out):
    """Графики и разбор ошибок из сохранённых результатов (без обучения)."""
    path = out / "metrics.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    nets = {}
    for r in m["runs"]:
        s = r["spec"]
        net = M.PINN(cfg["model"]["hidden"], data.box_of(cfg))
        net.load_state_dict(torch.load(out / "models" / f"{s['name']}_s{s['seed']}.pt"))
        nets[(s["name"], s["seed"])] = net
    m["figures"], m["failures"] = make_plots(
        cfg, pts, m["runs"], nets, m["summary"], m["pilot"], m["main"], m["control"], out
    )
    path.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"графики обновлены: {', '.join(m['figures'])}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--no-report", action="store_true", help="не собирать report.pdf")
    ap.add_argument(
        "--plots-only",
        action="store_true",
        help="перерисовать графики из сохранённых metrics.json и весов, без обучения",
    )
    args = ap.parse_args(argv)
    t0, c0 = time.perf_counter(), time.process_time()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["torch_threads"])
    torch.set_default_dtype(torch.float64)
    out = Path(cfg["data"]["processed_dir"])
    (out / "models").mkdir(parents=True, exist_ok=True)

    raw, sha = data.make_raw(cfg)
    pts = data.load(raw)
    sizes = {k: len(v) for k, v in pts.items()}
    print(f"данные: {raw} sha256={sha} {sizes}", flush=True)
    test_xy = pts["test"][:, :2]
    train_xy = np.vstack([pts["train_interior"][:, :2], pts["train_boundary"][:, :2]])
    dmin = float(np.min(np.linalg.norm(test_xy[:, None] - train_xy[None], axis=2)))

    if args.plots_only:
        replot(cfg, pts, out)
        return

    pc = cfg["pilot"]
    print(f"пробная тренировка: {pc['fraction']:.0%} точек, {pc['max_steps']} шагов", flush=True)
    main_spec = {
        "name": variant_name(cfg["train"]["w_div"]),
        "kind": "pinn",
        "w_div": cfg["train"]["w_div"],
        "seed": cfg["seed"],
    }
    pilot = train_one(cfg, main_spec, fraction=pc["fraction"], max_steps=pc["max_steps"])
    pilot_out = {
        k: pilot[k]
        for k in [
            "best_step",
            "last_step",
            "stop_reason",
            "best_val",
            "cpu_seconds",
            "wall_seconds",
            "n_interior",
            "n_boundary",
        ]
    }
    pilot_out["val_first"] = pilot["history"]["val"][0]
    pilot_out["history"] = pilot["history"]
    print(
        f"  валидация {pilot_out['val_first']:.3g} -> {pilot['best_val']:.3g}, "
        f"{pilot['cpu_seconds']:.1f} с CPU",
        flush=True,
    )

    specs = run_specs(cfg)
    print(f"обучение: {len(specs)} сетей последовательно", flush=True)
    runs = []
    for spec in specs:
        r = train_one(cfg, spec)
        runs.append(r)
        s = r["spec"]
        torch.save(r["state"], out / "models" / f"{s['name']}_s{s['seed']}.pt")
        print(
            f"  {s['name']} seed {s['seed']}: остановка на шаге {r['last_step']} "
            f"({r['stop_reason']}), лучший {r['best_step']}, {r['cpu_seconds']:.0f} с CPU",
            flush=True,
        )

    print("оценка на тестовой сетке (один раз)", flush=True)
    nets = {}
    for r in runs:
        r["test"], net = evaluate(cfg, r, pts)
        nets[(r["spec"]["name"], r["spec"]["seed"])] = net
    summary = aggregate(runs)
    for name, a in summary.items():
        print(
            f"  {name}: L2 u {a['rel_l2_u']['mean']:.4f}, v {a['rel_l2_v']['mean']:.4f}, "
            f"p {a['rel_l2_p']['mean']:.4f}, div {a['div_rms']['mean']:.4f}",
            flush=True,
        )

    main_name = variant_name(cfg["train"]["w_div"])
    print("графики", flush=True)
    figs, failures = make_plots(cfg, pts, runs, nets, summary, pilot, main_name, CONTROL, out)

    m = {
        "task": "Задача 5, вариант 8: PINN, течение Коваснея",
        "commit": git_commit(),
        "command": "uv run python run.py",
        "config": cfg,
        "data_file": str(raw),
        "data_sha256": sha,
        "sizes": sizes,
        "min_dist_test_train": dmin,
        "lambda": data.lam(cfg["problem"]["re"]),
        "exact_residual": exact_residual(cfg, test_xy),
        "main": main_name,
        "control": CONTROL,
        "pilot": pilot_out,
        "runs": [{k: v for k, v in r.items() if k != "state"} for r in runs],
        "summary": summary,
        "figures": figs,
        "failures": failures,
        "environment": environment(cfg),
        "seconds": time.perf_counter() - t0,
        "cpu_seconds_main": time.process_time() - c0,
        "cpu_seconds_total": sum(r["cpu_seconds"] for r in runs) + pilot["cpu_seconds"],
    }
    (out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "table.md").write_text(table_md(m), encoding="utf-8")
    print(f"результаты: {out / 'metrics.json'}, {out / 'table.md'}", flush=True)
    if not args.no_report:
        from kovasznay_pinn import report

        report.main([])


if __name__ == "__main__":
    main()

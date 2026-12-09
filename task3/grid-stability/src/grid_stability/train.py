"""Единая точка входа: uv run python -m grid_stability.train --config configs/default.toml

Читает данные UCI Electrical Grid Stability (с проверкой sha256), проводит аудит, делит
расчёты на обучение и отложенный контроль, строит PCA (центрирование и стандартизация),
FactorAnalysis, сравнивает KMeans, AgglomerativeClustering (Ward) и DBSCAN на одной
подвыборке и одних PCA-координатах, только после этого сопоставляет результат с stab и
stabf, сохраняет metrics.json, table.md и рисунки в data/processed и в конце собирает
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
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, r2_score, silhouette_score

from grid_stability import model as M
from grid_stability.data import FEATURES, LABEL, STAB, UNITS, audit, download_raw, load, sha256

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

LIBS = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib"]
SCALE_NAMES = {"center": "центрирование", "standard": "стандартизация"}
SCALE_COLORS = {"center": "tab:blue", "standard": "tab:orange"}
LATEX_UNITS = {"с": "с", "с^-1": "с$^{-1}$", "с^-2": "с$^{-2}$"}
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "figure.dpi": 100})


def git_commit():
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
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


def feat_label(f):
    return f"{f}, {LATEX_UNITS[UNITS[f]]}"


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
    "pca_spectrum.png": 0.92,
    "fa_loglik.png": 0.9,
    "cluster_selection.png": 0.9,
    "dendrogram.png": 0.92,
    "kdistance.png": 0.9,
    "clusters_plane.png": 0.6,
    "stab_plane.png": 0.8,
    "stab_plane_center.png": 0.8,
    "stab_projection.png": 0.9,
    "tsne.png": 0.8,
}


def save(fig, out, name):
    fig.tight_layout()
    fit_to_page(fig, FIG_WIDTH.get(name, 1.0))
    fig.savefig(out / name, dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- расчёты
def pca_block(cfg, kind, Xtr, Xte, stab_tr, stab_te):
    seed = cfg["seed"]
    sc = M.scaler(kind).fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    p = PCA(random_state=seed).fit(Ztr)
    boot, cos1 = M.bootstrap_spectrum(Ztr, cfg["pca"]["n_bootstrap"], seed)
    perm = M.permutation_spectrum(Ztr, cfg["pca"]["n_permutations"], seed)
    dims = list(range(1, Xtr.shape[1] + 1))
    rec = M.reconstruction_errors(Ztr, Zte, dims, seed)
    Ttr, Tte = p.transform(Ztr), p.transform(Zte)
    corr = [float(np.corrcoef(Ttr[:, j], stab_tr)[0, 1]) for j in range(len(dims))]
    corr_te = [float(np.corrcoef(Tte[:, j], stab_te)[0, 1]) for j in range(len(dims))]
    r2 = []
    for r in dims:
        lr = LinearRegression().fit(Ttr[:, :r], stab_tr)
        r2.append(float(r2_score(stab_te, lr.predict(Tte[:, :r]))))
    block = {
        "scale": sc.scale_.tolist() if sc.scale_ is not None else None,
        "mean": sc.mean_.tolist(),
        "explained_variance": p.explained_variance_.tolist(),
        "explained_variance_ratio": p.explained_variance_ratio_.tolist(),
        "components": p.components_.tolist(),
        "bootstrap_ratio_mean": boot.mean(axis=0).tolist(),
        "bootstrap_ratio_std": boot.std(axis=0).tolist(),
        "bootstrap_pc1_abs_cos": {"mean": float(cos1.mean()), "min": float(cos1.min())},
        "permutation_ratio_lo": np.quantile(perm, 0.025, axis=0).tolist(),
        "permutation_ratio_hi": np.quantile(perm, 0.975, axis=0).tolist(),
        "reconstruction": rec,
        "stab_corr_train": corr,
        "stab_corr_test": corr_te,
        "stab_r2_test": r2,
    }
    return block, sc, p


def fa_block(cfg, Ztr, Zte):
    seed = cfg["seed"]
    base_tr, base_te = M.diagonal_gaussian_loglik(Ztr, Zte)
    out = {"diagonal": {"train": base_tr, "test": base_te}, "factors": {}}
    for k in cfg["fa"]["n_factors"]:
        fa, s_tr, s_te = M.factor_analysis(Ztr, Zte, k, seed)
        pp_tr, pp_te = M.ppca_scores(Ztr, Zte, k, seed)
        load_ = fa.components_.T
        out["factors"][str(k)] = {
            "loadings": load_.tolist(),
            "noise_variance": fa.noise_variance_.tolist(),
            "communality": (load_**2).sum(axis=1).tolist(),
            "loglik_train": s_tr,
            "loglik_test": s_te,
            "ppca_loglik_train": pp_tr,
            "ppca_loglik_test": pp_te,
            "n_iter": int(fa.n_iter_),
        }
    return out


def selection(cfg, Z):
    """Силуэт, J(K) и устойчивость (ARI) для KMeans и Ward при разных числах групп."""
    seed, cc = cfg["seed"], cfg["clustering"]
    res = {"kmeans": {}, "agglomerative": {}}
    for k in cc["k_range"]:
        km = M.kmeans(k, seed, cc["kmeans_n_init"]).fit(Z)
        ag = M.agglomerative(k).fit_predict(Z)
        res["kmeans"][str(k)] = {
            **M.cluster_metrics(Z, km.labels_),
            "inertia": float(km.inertia_),
            "stability_ari": M.stability(
                Z,
                lambda i, k=k: M.kmeans(k, seed + 1 + i, cc["kmeans_n_init"]),
                km.labels_,
                cc["stability_fraction"],
                cfg["n_runs"],
                seed,
            ),
        }
        res["agglomerative"][str(k)] = {
            **M.cluster_metrics(Z, ag),
            "stability_ari": M.stability(
                Z,
                lambda i, k=k: M.agglomerative(k),
                ag,
                cc["stability_fraction"],
                cfg["n_runs"],
                seed,
            ),
        }
    for alg in ["kmeans", "agglomerative"]:
        res[alg + "_best_k"] = max(cc["k_range"], key=lambda k: res[alg][str(k)]["silhouette"])
    return res


def dbscan_scan(cfg, Z, min_samples):
    cc = cfg["clustering"]
    kd = M.k_distance(Z, min_samples)
    q0, q1 = cc["eps_quantiles"]
    grid = np.linspace(np.quantile(kd, q0), np.quantile(kd, q1), cc["n_eps"])
    scan = {"eps": grid.tolist(), "n_clusters": [], "noise_fraction": []}
    for eps in grid:
        m = M.cluster_metrics(Z, M.dbscan(eps, min_samples).fit_predict(Z))
        scan["n_clusters"].append(m["n_clusters"])
        scan["noise_fraction"].append(m["noise_fraction"])
    i = M.knee(kd)
    return {
        "min_samples": min_samples,
        "k_distance": kd.tolist(),
        "knee_index": i,
        "eps": float(kd[i]),
        "scan": scan,
    }


def composition(labels, stable):
    """Доля устойчивых систем в каждой группе (проверка после кластеризации)."""
    labels = np.asarray(labels)
    ids = sorted(set(labels.tolist()))
    return {str(c): float(stable[labels == c].mean()) for c in ids}


def best_kmeans(cfg, Z):
    seed, cc = cfg["seed"], cfg["clustering"]
    sil = {}
    for k in cc["k_range"]:
        lab = M.kmeans(k, seed, cc["kmeans_n_init"]).fit_predict(Z)
        sil[k] = float(silhouette_score(Z, lab))
    k = max(sil, key=sil.get)
    return k, sil[k]


# --------------------------------------------------------------------------- рисунки
def plot_spectrum(pca, out):
    fig, axes = plt.subplots(3, 1, figsize=(9, 13))
    for ax, kind in zip(axes[:2], M.SCALINGS):
        b = pca[kind]
        r = np.arange(1, len(b["explained_variance_ratio"]) + 1)
        ax.bar(
            r,
            b["explained_variance_ratio"],
            color=SCALE_COLORS[kind],
            alpha=0.8,
            yerr=b["bootstrap_ratio_std"],
            capsize=3,
            label="доля компоненты (± ст. откл. бутстрепа)",
        )
        ax.plot(r, np.cumsum(b["explained_variance_ratio"]), "k-o", ms=4, label="накопленная доля")
        if kind == "standard":
            ax.fill_between(
                r,
                b["permutation_ratio_lo"],
                b["permutation_ratio_hi"],
                color="gray",
                alpha=0.35,
                step="mid",
                label="перестановки столбцов, 95 %",
            )
        ax.axhline(1 / len(r), color="gray", ls=":", lw=1)
        ax.set_xticks(r)
        ax.set_xlabel("номер главной компоненты $j$")
        ax.set_ylabel("доля объяснённой дисперсии")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Спектр PCA, {SCALE_NAMES[kind]}")
        ax.legend(fontsize=10, loc="center right")
    ax = axes[2]
    for kind in M.SCALINGS:
        rec = pca[kind]["reconstruction"]
        ax.plot(
            rec["dims"],
            rec["train"],
            "--",
            color=SCALE_COLORS[kind],
            label=f"{SCALE_NAMES[kind]}, обучение",
        )
        ax.plot(
            rec["dims"],
            rec["test"],
            "-o",
            ms=4,
            color=SCALE_COLORS[kind],
            label=f"{SCALE_NAMES[kind]}, отложенные",
        )
    ax.set_xlabel("число компонент $r$")
    ax.set_ylabel("относительная ошибка восстановления")
    ax.set_xticks(rec["dims"])
    ax.set_title("Ошибка PCA.inverse_transform")
    ax.legend(fontsize=10)
    save(fig, out, "pca_spectrum.png")


def heat(ax, W, rows, title):
    lim = np.abs(W).max()
    im = ax.imshow(W, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=0, fontsize=11)
    ax.set_yticks(range(len(rows)), rows)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            ax.text(j, i, f"{W[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=8)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01)


def plot_loadings(pca, fa, out, n_pc=5):
    ks = list(fa["factors"])
    fig, axes = plt.subplots(1 + len(ks), 1, figsize=(11, 3.2 * (1 + len(ks)) + 1))
    b = pca["standard"]
    W = np.array(b["components"])[:n_pc]
    ev = b["explained_variance_ratio"]
    heat(
        axes[0],
        W,
        [f"PC{j + 1}" for j in range(n_pc)],
        "PCA (стандартизация): компоненты; доли дисперсии "
        + ", ".join(f"{100 * e:.1f}".replace(".", ",") for e in ev[:n_pc])
        + " %",
    )
    for ax, k in zip(axes[1:], ks):
        L = np.array(fa["factors"][k]["loadings"]).T
        heat(
            ax,
            L,
            [f"F{j + 1}" for j in range(L.shape[0])],
            f"FactorAnalysis, {k} фактора(ов): нагрузки $\\Lambda$ (стандартизованные признаки)",
        )
    axes[-1].set_xlabel("исходный признак")
    save(fig, out, "loadings.png")


def plot_fa(fa, out):
    ks = [int(k) for k in fa["factors"]]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for key, lab, st in [
        ("loglik", "FactorAnalysis", "-o"),
        ("ppca_loglik", "вероятностный PCA", "--s"),
    ]:
        ax.plot(
            [0] + ks,
            [fa["diagonal"]["test"]] + [fa["factors"][str(k)][key + "_test"] for k in ks],
            st,
            label=f"{lab}, отложенные",
        )
        ax.plot(
            [0] + ks,
            [fa["diagonal"]["train"]] + [fa["factors"][str(k)][key + "_train"] for k in ks],
            st,
            alpha=0.4,
            label=f"{lab}, обучение",
        )
    ax.set_xticks([0] + ks)
    ax.set_xlabel("число факторов (0 — независимые нормальные признаки)")
    ax.set_ylabel("средний log-правдоподобие на объект")
    ax.set_title("Правдоподобие моделей с латентными факторами")
    ax.legend(fontsize=10)
    save(fig, out, "fa_loglik.png")


def plot_selection(sel, k_range, out):
    fig, axes = plt.subplots(3, 1, figsize=(9, 12))
    names = {"kmeans": "KMeans", "agglomerative": "Ward"}
    for alg, st in [("kmeans", "-o"), ("agglomerative", "--s")]:
        sil = [sel[alg][str(k)]["silhouette"] for k in k_range]
        db = [sel[alg][str(k)]["davies_bouldin"] for k in k_range]
        ari = np.array([sel[alg][str(k)]["stability_ari"] for k in k_range])
        axes[0].plot(k_range, sil, st, label=f"{names[alg]}: силуэт")
        axes[0].plot(k_range, db, st, alpha=0.45, label=f"{names[alg]}: Дэвис–Болдин")
        axes[1].errorbar(
            k_range, ari.mean(axis=1), yerr=ari.std(axis=1), fmt=st, capsize=3, label=names[alg]
        )
    axes[2].plot(k_range, [sel["kmeans"][str(k)]["inertia"] for k in k_range], "-o")
    axes[0].set_ylabel("значение индекса")
    axes[0].set_title("Внутренние критерии (безразмерные)")
    axes[1].set_ylabel("ARI с решением на всей подвыборке")
    axes[1].set_title("Устойчивость к выбору 80 % объектов")
    axes[1].set_ylim(0, 1.05)
    axes[2].set_ylabel("$J(K)$, ед. станд. откл.$^2$")
    axes[2].set_title("KMeans: внутрикластерная сумма квадратов")
    for ax in axes:
        ax.set_xlabel("число групп $K$")
        ax.set_xticks(k_range)
    axes[0].legend(fontsize=10)
    axes[1].legend(fontsize=10)
    save(fig, out, "cluster_selection.png")


def plot_dendrogram(Z, n, out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    L = linkage(Z[:n], method="ward")
    dendrogram(L, ax=axes[0], no_labels=True, color_threshold=None)
    axes[0].set_xlabel(f"объекты ({n} расчётов подвыборки)")
    axes[0].set_ylabel("расстояние объединения Уорда")
    axes[0].set_title("Дерево слияний (Ward)")
    h = L[:, 2][::-1][:30]
    axes[1].plot(np.arange(1, len(h) + 1), h, "-o")
    axes[1].set_xlabel("число групп после объединения $K$ (последние 30 шагов)")
    axes[1].set_ylabel("расстояние объединения")
    axes[1].set_title("Высоты последних объединений")
    save(fig, out, "dendrogram.png")


def plot_kdistance(db, out):
    fig, axes = plt.subplots(2, 1, figsize=(9, 10))
    kd = db["k_distance"]
    axes[0].plot(np.arange(len(kd)), kd)
    axes[0].axhline(
        db["eps"], color="r", ls="--", label=f"излом: eps = {db['eps']:.2f}".replace(".", ",")
    )
    axes[0].axhspan(
        db["scan"]["eps"][0],
        db["scan"]["eps"][-1],
        color="gray",
        alpha=0.2,
        label="диапазон перебора eps",
    )
    axes[0].set_xlabel("объекты по убыванию расстояния")
    axes[0].set_ylabel(f"расстояние до {db['min_samples'] - 1}-го соседа")
    axes[0].set_title(f"График k-расстояния, min_samples = {db['min_samples']}")
    axes[0].legend(fontsize=10)
    s = db["scan"]
    ax = axes[1]
    ax.plot(s["eps"], s["noise_fraction"], "-o", ms=3, color="tab:gray", label="доля шума")
    ax.set_xlabel("eps (ед. PCA-координат)")
    ax.set_ylabel("доля точек с меткой $-1$")
    ax2 = ax.twinx()
    ax2.step(s["eps"], s["n_clusters"], where="mid", color="tab:red", label="число групп")
    ax2.set_ylabel("число групп DBSCAN", color="tab:red")
    ax.axvline(db["eps"], color="r", ls="--")
    ax.set_title("DBSCAN: шум и число групп в зависимости от eps")
    save(fig, out, "kdistance.png")


def plot_planes(T, labels, titles, out, name):
    fig, axes = plt.subplots(len(labels), 1, figsize=(8.5, 6.2 * len(labels)))
    for ax, lab, title in zip(axes, labels, titles):
        lab = np.asarray(lab)
        for c in sorted(set(lab.tolist())):
            m = lab == c
            if c == -1:
                ax.scatter(T[m, 0], T[m, 1], marker="x", c="gray", s=14, label="шум (−1)")
            else:
                ax.scatter(T[m, 0], T[m, 1], s=10, alpha=0.75, label=f"группа {c} ({m.sum()})")
        ax.set_xlabel("PC1 (стандартизованные признаки), безразм.")
        ax.set_ylabel("PC2, безразм.")
        ax.set_title(title)
        ax.legend(fontsize=9, markerscale=2, loc="upper right")
        ax.set_aspect("equal", adjustable="datalim")
    save(fig, out, name)


def plot_stab_plane(T, stab, stable, out, name, xlabel, ylabel, title):
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 13))
    norm = TwoSlopeNorm(vcenter=0, vmin=stab.min(), vmax=stab.max())
    sc = axes[0].scatter(T[:, 0], T[:, 1], c=stab, cmap="coolwarm", norm=norm, s=8)
    plt.colorbar(sc, ax=axes[0], label="stab, с$^{-1}$ (> 0 — неустойчиво)")
    axes[0].set_title(f"{title}: цвет — stab")
    for flag, col, lab in [(True, "tab:blue", "устойчивые"), (False, "tab:red", "неустойчивые")]:
        m = stable == flag
        axes[1].scatter(T[m, 0], T[m, 1], s=8, alpha=0.6, c=col, label=f"{lab} ({m.sum()})")
    axes[1].legend(markerscale=2, fontsize=10, loc="upper right")
    axes[1].set_title(f"{title}: цвет — метка stabf")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    save(fig, out, name)


def plot_variant_loadings(pca, out, n_pc=3):
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    x = np.arange(len(FEATURES))
    w = 0.8 / n_pc
    for ax, kind in zip(axes, M.SCALINGS):
        b = pca[kind]
        for j in range(n_pc):
            ev = 100 * b["explained_variance_ratio"][j]
            ax.bar(
                x + (j - 1) * w,
                b["components"][j],
                w,
                label=f"PC{j + 1}: {ev:.1f} % дисперсии".replace(".", ","),
            )
        ax.set_xticks(x, FEATURES)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("нагрузка (компонента вектора)")
        ax.set_title(f"Нагрузки ведущих компонент, {SCALE_NAMES[kind]}")
        ax.legend(fontsize=10)
    axes[-1].set_xlabel("исходный признак (tau — с, p — с$^{-2}$, g — с$^{-1}$)")
    save(fig, out, "variant_loadings.png")


def plot_stab_projection(pca, out):
    fig, axes = plt.subplots(2, 1, figsize=(9, 10))
    w = 0.38
    for i, kind in enumerate(M.SCALINGS):
        b = pca[kind]
        r = np.arange(1, len(b["stab_corr_train"]) + 1)
        axes[0].bar(
            r + (i - 0.5) * w,
            np.abs(b["stab_corr_train"]),
            w,
            color=SCALE_COLORS[kind],
            label=SCALE_NAMES[kind],
        )
        axes[1].plot(
            r, b["stab_r2_test"], "-o", ms=4, color=SCALE_COLORS[kind], label=SCALE_NAMES[kind]
        )
    axes[0].set_xticks(r)
    axes[0].set_xlabel("номер главной компоненты $j$")
    axes[0].set_ylabel("$|\\mathrm{corr}(\\mathrm{stab}, z_j)|$")
    axes[0].set_title("Связь stab с отдельными компонентами (обучение)")
    axes[1].set_xticks(r)
    axes[1].set_xlabel("число ведущих компонент $r$")
    axes[1].set_ylabel("$R^2$ линейной проекции stab, отложенные")
    axes[1].set_title("Доля дисперсии stab, объяснённая линейно первыми $r$ компонентами")
    for ax in axes:
        ax.legend(fontsize=10)
    save(fig, out, "stab_projection.png")


# --------------------------------------------------------------------------- итог
def table_md(m):
    lines = [
        "| алгоритм | групп | размеры | шум | силуэт | Дэвис–Болдин | ARI со stabf |",
        "|---|---|---|---|---|---|---|",
    ]
    for alg, d in m["clustering"]["final"].items():
        f = lambda v: "—" if v is None else f"{v:.3f}"
        lines.append(
            f"| {alg} | {d['n_clusters']} | {d['sizes']} | {d['noise_fraction']:.3f} | "
            f"{f(d['silhouette'])} | {f(d['davies_bouldin'])} | {d['ari_stabf']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--no-report", action="store_true", help="не собирать report.pdf")
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    seed = cfg["seed"]
    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    path = download_raw(cfg["data"])
    df = load(path)
    aud = audit(df)
    X = df[FEATURES].to_numpy()
    stab = df[STAB].to_numpy()
    stable = (df[LABEL] == "stable").to_numpy()

    tr, te = M.split(len(df), cfg["split"]["test_size"], seed)
    rng = np.random.default_rng(seed)
    n_pca = min(cfg["pca"]["max_rows"], len(tr))
    tr_pca = tr if n_pca == len(tr) else np.sort(rng.choice(tr, n_pca, replace=False))
    aud["stab_corr_train"] = {
        f: float(np.corrcoef(X[tr, i], stab[tr])[0, 1]) for i, f in enumerate(FEATURES)
    }

    # PCA: центрирование и стандартизация, скалер и PCA обучаются только на обучении
    pca, fitted = {}, {}
    for kind in M.SCALINGS:
        pca[kind], sc, p = pca_block(cfg, kind, X[tr_pca], X[te], stab[tr_pca], stab[te])
        fitted[kind] = (sc, p)

    # FactorAnalysis: подвыборка обучения, те же 11 стандартизованных признаков
    n_fa = min(cfg["fa"]["max_rows"], len(tr))
    tr_fa = np.sort(rng.choice(tr, n_fa, replace=False))
    sc_std, p_std = fitted["standard"]
    fa = fa_block(cfg, sc_std.transform(X[tr_fa]), sc_std.transform(X[te]))

    # Кластеризация: одна подвыборка обучения, одни PCA-координаты
    cc = cfg["clustering"]
    tr_cl = np.sort(rng.choice(tr, min(cc["n_objects"], len(tr)), replace=False))
    T_all = p_std.transform(sc_std.transform(X[tr_cl]))
    r = cc["n_components"]
    Z = T_all[:, :r]
    sel = selection(cfg, Z)
    db = dbscan_scan(cfg, Z, cc["min_samples"])
    k_km, k_ag = sel["kmeans_best_k"], sel["agglomerative_best_k"]
    km = M.kmeans(k_km, seed, cc["kmeans_n_init"]).fit(Z)
    labels = {
        "KMeans": km.labels_,
        "Agglomerative (Ward)": M.agglomerative(k_ag).fit_predict(Z),
        "DBSCAN": M.dbscan(db["eps"], db["min_samples"]).fit_predict(Z),
    }
    final = {}
    for name, lab in labels.items():
        final[name] = {
            **M.cluster_metrics(Z, lab),
            "stable_share": composition(lab, stable[tr_cl]),
            "ari_stabf": float(adjusted_rand_score(stable[tr_cl], lab)),
        }
    final["KMeans"]["k"] = k_km
    final["Agglomerative (Ward)"]["k"] = k_ag
    final["DBSCAN"]["eps"] = db["eps"]
    final["DBSCAN"]["min_samples"] = db["min_samples"]

    # Чувствительность к числу координат
    by_dim = {}
    for rr in cc["components_check"]:
        Zr = T_all[:, :rr]
        k, s = best_kmeans(cfg, Zr)
        d = dbscan_scan(cfg, Zr, 2 * rr)
        lab = M.dbscan(d["eps"], d["min_samples"]).fit_predict(Zr)
        dm = M.cluster_metrics(Zr, lab)
        by_dim[str(rr)] = {
            "kmeans_k": k,
            "kmeans_silhouette": s,
            "dbscan_min_samples": 2 * rr,
            "dbscan_eps": d["eps"],
            "dbscan_n_clusters": dm["n_clusters"],
            "dbscan_noise": dm["noise_fraction"],
            "dbscan_silhouette": dm["silhouette"],
        }

    # Чувствительность к масштабу: те же объекты, PCA после одного центрирования
    sc_c, p_c = fitted["center"]
    Zc = p_c.transform(sc_c.transform(X[tr_cl]))[:, :r]
    k_c, s_c = best_kmeans(cfg, Zc)
    lab_c2 = M.kmeans(2, seed, cc["kmeans_n_init"]).fit_predict(Zc)
    lab_s2 = M.kmeans(2, seed, cc["kmeans_n_init"]).fit_predict(Z)
    scaling = {
        "center": {"kmeans_k": k_c, "kmeans_silhouette": s_c},
        "standard": {"kmeans_k": k_km, "kmeans_silhouette": final["KMeans"]["silhouette"]},
        "ari_between_k2": float(adjusted_rand_score(lab_c2, lab_s2)),
        "centroids_k2": {
            kind: [X[tr_cl][lab == c].mean(axis=0).tolist() for c in (0, 1)]
            for kind, lab in [("center", lab_c2), ("standard", lab_s2)]
        },
        "ari_stabf_k2": {
            "center": float(adjusted_rand_score(stable[tr_cl], lab_c2)),
            "standard": float(adjusted_rand_score(stable[tr_cl], lab_s2)),
        },
    }

    # Обучение и отложенные данные: KMeans имеет predict, DBSCAN и Ward --- нет
    te_cl = np.sort(rng.choice(te, min(cc["n_objects"], len(te)), replace=False))
    Zte = p_std.transform(sc_std.transform(X[te_cl]))[:, :r]
    lab_te = km.predict(Zte)
    holdout = {
        "kmeans_train_shares": np.bincount(km.labels_, minlength=k_km).tolist(),
        "kmeans_test_shares": np.bincount(lab_te, minlength=k_km).tolist(),
        "kmeans_test_silhouette": float(silhouette_score(Zte, lab_te)),
        "kmeans_test_stable_share": composition(lab_te, stable[te_cl]),
        "n_test_objects": len(te_cl),
    }

    # Нелинейная проекция для просмотра (t-SNE), не для новых объектов
    nt = min(cfg["tsne"]["n_objects"], len(tr_cl))
    tsne_idx = tr_cl[:nt]
    Y = TSNE(
        n_components=2, perplexity=cfg["tsne"]["perplexity"], init="pca", random_state=seed
    ).fit_transform(sc_std.transform(X[tsne_idx]))

    # Рисунки
    plot_spectrum(pca, out)
    plot_loadings(pca, fa, out)
    plot_fa(fa, out)
    plot_selection(sel, cc["k_range"], out)
    plot_dendrogram(Z, cc["dendrogram_objects"], out)
    plot_kdistance(db, out)
    titles = [
        f"KMeans, K = {k_km}",
        f"AgglomerativeClustering (Ward), K = {k_ag}",
        f"DBSCAN, eps = {db['eps']:.2f}, min_samples = {db['min_samples']}".replace(".", ","),
    ]
    plot_planes(T_all, list(labels.values()), titles, out, "clusters_plane.png")
    T_tr = p_std.transform(sc_std.transform(X[tr_pca]))
    plot_stab_plane(
        T_tr,
        stab[tr_pca],
        stable[tr_pca],
        out,
        "stab_plane.png",
        "PC1 (стандартизованные признаки), безразм.",
        "PC2, безразм.",
        "Плоскость PC1–PC2",
    )
    T_c = p_c.transform(sc_c.transform(X[tr_pca]))
    plot_stab_plane(
        T_c,
        stab[tr_pca],
        stable[tr_pca],
        out,
        "stab_plane_center.png",
        "PC1 (центрирование), с",
        "PC2 (центрирование), с",
        "Плоскость PC1–PC2 без стандартизации",
    )
    plot_variant_loadings(pca, out)
    plot_stab_projection(pca, out)
    plot_stab_plane(
        Y,
        stab[tsne_idx],
        stable[tsne_idx],
        out,
        "tsne.png",
        "t-SNE 1, усл. ед.",
        "t-SNE 2, усл. ед.",
        f"t-SNE, {nt} объектов",
    )

    m = {
        "commit": git_commit(),
        "command": " ".join(["python", "-m", "grid_stability.train", *sys.argv[1:]]),
        "data_source": cfg["data"]["source"],
        "data_url": cfg["data"]["url"],
        "data_sha256": sha256(path),
        "config": cfg,
        "n_samples": len(df),
        "n_features": len(FEATURES),
        "features": FEATURES,
        "audit": aud,
        "split": {"n_train": len(tr), "n_test": len(te), "test_index": te.tolist()},
        "subsamples": {
            "pca_rows": len(tr_pca),
            "fa_rows": len(tr_fa),
            "cluster_rows": len(tr_cl),
            "cluster_index": tr_cl.tolist(),
            "tsne_rows": nt,
            "test_cluster_rows": len(te_cl),
        },
        "pca": pca,
        "fa": fa,
        "clustering": {
            "n_components": r,
            "selection": sel,
            "dbscan": db,
            "final": final,
            "by_dim": by_dim,
            "scaling": scaling,
            "holdout": holdout,
        },
        "environment": environment(),
        "seconds": time.time() - t0,
    }
    (out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "table.md").write_text(table_md(m), encoding="utf-8")
    print(f"metrics: {out / 'metrics.json'}  ({m['seconds']:.0f} с)")
    if not args.no_report:
        from grid_stability import report

        report.main([])


if __name__ == "__main__":
    main()

"""Единая точка входа: uv run python -m battery_capacity.train --config configs/default.toml

Скачивает данные NASA в data/raw (с проверкой sha256), строит признаки циклов, подбирает
степень и регуляризацию блочной CV на ранних циклах, один раз оценивает модели на поздних
циклах и на другом аккумуляторе, сохраняет метрики, сведения для воспроизведения, таблицы
и графики в data/processed. Итоговая таблица и отчёт report/report.pdf строятся только из
сохранённого metrics.json (python -m battery_capacity.report).
"""

import argparse
import json
import platform
import subprocess
import sys
import tomllib
import warnings
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats
from sklearn.exceptions import ConvergenceWarning

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import FEATURES, TARGET, add_physical, download_raw, load_all, sha256
from .model import (
    REGULARIZED,
    block_bootstrap_coefs,
    block_groups,
    coefficients,
    cv_predict,
    make_model,
    metrics,
    random_cv_predict,
    select,
    temporal_split,
)
from .report import main as build_report

# имя, признаки, тип модели, подбирать ли степень по CV
MODELS = [
    ("const", FEATURES, "const", False),
    ("ols_cycle", ["cycle"], "ols", False),
    ("ols_features", FEATURES, "ols", False),
    ("ols_physical", ["Q_cc_Ah"], "ols", False),
    ("poly_ols", FEATURES, "ols", True),
    ("poly_ridge", FEATURES, "ridge", True),
    ("poly_lasso", FEATURES, "lasso", True),
    ("poly_enet", FEATURES, "enet", True),
]
LIBS = ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib")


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


def ols_with_ci(x, y):
    """y = a + b·x: оценки, стандартные ошибки и 95% интервалы (t-распределение)."""
    X = np.column_stack([np.ones_like(x), x])
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ w
    dof = len(y) - 2
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    q = stats.t.ppf(0.975, dof)
    return {
        name: {
            "est": float(w[j]),
            "se": float(se[j]),
            "ci95": [float(w[j] - q * se[j]), float(w[j] + q * se[j])],
        }
        for j, name in enumerate(["intercept", "slope"])
    }


def hypotheses(train):
    """Проверка гипотез, сформулированных до обучения (только на обучающей части)."""
    h1 = ols_with_ci(train["Q_cc_Ah"].to_numpy(), train[TARGET].to_numpy())
    h2, h3 = {}, {}
    for b, g in train.groupby("battery"):
        fit = ols_with_ci(g["cycle"].to_numpy(float), g[TARGET].to_numpy())
        h2[b] = {"slope_Ah_per_cycle": fit["slope"]}
        h3[b] = {
            f: float(stats.spearmanr(g[f], g[TARGET]).statistic)
            for f in ("V_mean_V", "V_max_V", "t_dis_s")
        }
    return {"H1_coulomb_counting": h1, "H2_fade_with_cycle": h2, "H3_spearman": h3}


def evaluate(cfg, df):
    sp, mc = cfg["split"], cfg["model"]
    train, late, other = temporal_split(
        df, sp["train_batteries"], sp["other_battery"], sp["train_fraction"]
    )
    groups = block_groups(train, sp["cv_block"])
    y = train[TARGET].to_numpy()
    alphas = list(np.logspace(*mc["alphas_log10"][:2], int(mc["alphas_log10"][2])))
    res, curves, preds = {}, {}, {}
    for name, feats, kind, tune in MODELS:
        X = train[feats].to_numpy()
        if tune:
            best, curve = select(
                kind,
                X,
                y,
                groups,
                sp["cv_folds"],
                mc["degrees"],
                alphas,
                mc["l1_ratio"],
            )
            curves[name] = curve
            deg, alpha = best["degree"], best["alpha"]
        else:
            deg, alpha = 1, None

        def make(deg=deg, alpha=alpha, kind=kind):
            return make_model(kind, deg, alpha if alpha is not None else 1.0, mc["l1_ratio"])

        model = make().fit(X, y)
        cv = cv_predict(make(), X, y, groups, sp["cv_folds"])
        rnd = [
            metrics(y, random_cv_predict(make(), X, y, sp["cv_folds"], cfg["seed"] + r))
            for r in range(cfg["n_runs"])
        ]
        r = {
            "features": feats,
            "kind": kind,
            "degree": deg,
            "alpha": alpha,
            "train": metrics(y, model.predict(X)),
            "cv_block": metrics(y, cv),
            "cv_random_mean": {k: float(np.mean([m[k] for m in rnd])) for k in rnd[0]},
            "cv_random_std": {k: float(np.std([m[k] for m in rnd])) for k in rnd[0]},
            "test_late": metrics(late[TARGET], model.predict(late[feats].to_numpy())),
            "test_other": metrics(other[TARGET], model.predict(other[feats].to_numpy())),
        }
        if kind != "const":
            r["coef_std"] = coefficients(model, feats)
            r["intercept"] = float(model.named_steps["model"].intercept_)
        res[name] = r
        preds[name] = {
            "cv": cv,
            "late": model.predict(late[feats].to_numpy()),
            "other": model.predict(other[feats].to_numpy()),
        }
    return train, late, other, groups, res, curves, preds


def random_split_baseline(cfg, df, best):
    """«Обычная» оценка: случайное разбиение всех циклов тех же аккумуляторов (60/40)."""
    sp, mc = cfg["split"], cfg["model"]
    d = df[df["battery"].isin(sp["train_batteries"])].reset_index(drop=True)
    out = []
    for r in range(cfg["n_runs"]):
        rng = np.random.default_rng(cfg["seed"] + r)
        mask = rng.random(len(d)) < sp["train_fraction"]
        m = make_model(best["kind"], best["degree"], best["alpha"] or 1.0, mc["l1_ratio"])
        X, y = d[best["features"]].to_numpy(), d[TARGET].to_numpy()
        m.fit(X[mask], y[mask])
        out.append(metrics(y[~mask], m.predict(X[~mask])))
    return {
        k: [float(np.mean([o[k] for o in out])), float(np.std([o[k] for o in out]))] for k in out[0]
    }


def stability(cfg, train, groups):
    """Бутстреп по блокам циклов: OLS и Ridge/Lasso/Elastic Net первой степени.

    Для регуляризованных моделей alpha выбирается блочной CV на обучающей части при степени 1,
    чтобы коэффициенты относились к исходным (стандартизованным) признакам.
    """
    sp, mc = cfg["split"], cfg["model"]
    y = train[TARGET].to_numpy()
    X = train[FEATURES].to_numpy()
    alphas = list(np.logspace(*mc["alphas_log10"][:2], int(mc["alphas_log10"][2])))
    out = {}
    for kind in ("ols", *REGULARIZED):
        alpha = None
        if kind in REGULARIZED:
            alpha = select(kind, X, y, groups, sp["cv_folds"], [1], alphas, mc["l1_ratio"])[0][
                "alpha"
            ]

        def make(kind=kind, alpha=alpha):
            return make_model(kind, 1, alpha or 1.0, mc["l1_ratio"])

        out[kind] = {
            "alpha": alpha,
            "coef": block_bootstrap_coefs(
                make, X, y, groups, FEATURES, cfg["n_bootstrap"], cfg["seed"]
            ),
        }
    return out


def residual_trends(train, late, other, preds, names):
    """Спирмен остатков с прогнозом, номером цикла и T_max: систематический тренд?"""
    out = {}
    for name in names:
        out[name] = {}
        for part, d, p in (
            ("cv", train, preds[name]["cv"]),
            ("late", late, preds[name]["late"]),
            ("other", other, preds[name]["other"]),
        ):
            e = d[TARGET].to_numpy() - p
            out[name][part] = {
                "mean_residual_Ah": float(e.mean()),
                "spearman_vs_prediction": float(stats.spearmanr(p, e).statistic),
                "spearman_vs_cycle": float(stats.spearmanr(d["cycle"], e).statistic),
                "spearman_vs_T_max": float(stats.spearmanr(d["T_max_C"], e).statistic),
            }
    return out


def ridge_path(cfg, train):
    y = train[TARGET].to_numpy()
    X = train[FEATURES].to_numpy()
    alphas = np.logspace(-4, 4, 41)
    path = [
        list(coefficients(make_model("ridge", 1, a).fit(X, y), FEATURES).values()) for a in alphas
    ]
    return alphas, np.array(path)


def make_table(metrics_path, out_path):
    """Итоговая таблица из сохранённых результатов (без пересчёта)."""
    m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    lines = [
        (
            "| модель | степень | alpha | train RMSE | CV блоч. RMSE | CV случ. RMSE "
            "| поздние циклы MAE / RMSE / R² | B0018 MAE / RMSE / R² |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in m["models"].items():
        a = "—" if r["alpha"] is None else f"{r['alpha']:.1e}"
        t, o = r["test_late"], r["test_other"]
        lines.append(
            f"| {name} | {r['degree']} | {a} | {r['train']['RMSE']:.4f} "
            f"| {r['cv_block']['RMSE']:.4f} | {r['cv_random_mean']['RMSE']:.4f} "
            f"| {t['MAE']:.4f} / {t['RMSE']:.4f} / {t['R2']:.3f} "
            f"| {o['MAE']:.4f} / {o['RMSE']:.4f} / {o['R2']:.3f} |"
        )
    lines.append("")
    lines.append(f"Выбрана по блочной CV: **{m['selected_model']}**. Ошибки в А·ч.")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


TITLES = {
    "ols_cycle": "МНК по номеру цикла",
    "ols_features": "МНК по 6 признакам",
    "poly_ols": "полином, МНК",
    "poly_ridge": "полином, Ridge",
    "poly_lasso": "полином, Lasso",
    "poly_enet": "полином, Elastic Net",
}


def plots(out, df, cfg, train, late, other, res, curves, preds, alphas, path):
    """Графики для отчёта: панели располагаются друг под другом, крупный шрифт."""
    plt.rcParams.update({"font.size": 13, "legend.fontsize": 11})
    sp = cfg["split"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for b, g in df.groupby("battery"):
        ax.plot(g["cycle"], g[TARGET], ".", ms=5, label=b)
    for b, g in train.groupby("battery"):
        ax.axvline(g["cycle"].max() + 0.5, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("номер разрядного цикла")
    ax.set_ylabel("ёмкость, А·ч")
    ax.set_title(f"Слева от штриха — обучение ({sp['train_fraction']:.0%} циклов)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "capacity_vs_cycle.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(11, 9))
    axs = axs.ravel()
    c = curves["poly_ols"]
    axs[0].plot([r["degree"] for r in c], [r["train_RMSE"] for r in c], "o-", label="train")
    axs[0].plot([r["degree"] for r in c], [r["cv_RMSE"] for r in c], "s-", label="CV")
    axs[0].set_xlabel("степень полинома")
    axs[0].set_xticks([r["degree"] for r in c])
    axs[0].set_title(TITLES["poly_ols"])
    for ax, name in zip(axs[1:], ("poly_ridge", "poly_lasso", "poly_enet")):
        deg = res[name]["degree"]
        c = [r for r in curves[name] if r["degree"] == deg]
        ax.semilogx([r["alpha"] for r in c], [r["train_RMSE"] for r in c], lw=2, label="train")
        ax.semilogx([r["alpha"] for r in c], [r["cv_RMSE"] for r in c], lw=2, label="CV")
        ax.axvline(res[name]["alpha"], color="gray", ls="--", lw=1)
        ax.set_xlabel("alpha")
        ax.set_title(f"{TITLES[name]}, степень {deg}")
    for ax in axs:
        ax.set_ylabel("RMSE, А·ч")
        ax.set_yscale("log")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "error_vs_complexity.png", dpi=150)
    plt.close(fig)

    names = ["ols_cycle", res["selected"]]
    parts = [
        ("CV, ранние циклы", train, "cv"),
        ("поздние циклы", late, "late"),
        ("другой аккумулятор B0018", other, "other"),
    ]
    fig, axs = plt.subplots(3, 2, figsize=(10, 15), layout="constrained")
    for row, (lab, d, key) in enumerate(parts):
        for col, name in enumerate(names):
            ax = axs[row, col]
            sc = ax.scatter(d[TARGET], preds[name][key], s=12, c=d["cycle"], cmap="viridis")
            lo, hi = 1.1, 2.1
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_xlabel("измеренная ёмкость, А·ч")
            ax.set_ylabel("прогноз, А·ч")
            ax.set_title(f"{TITLES[name]}\n{lab}")
    fig.colorbar(sc, ax=axs, location="bottom", shrink=0.6, label="номер цикла")
    fig.savefig(out / "measured_vs_predicted.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(3, 2, figsize=(10, 15), layout="constrained")
    part = np.repeat(["CV", "поздние", "B0018"], [len(train), len(late), len(other)])
    cyc = np.concatenate([train["cycle"], late["cycle"], other["cycle"]])
    tmax = np.concatenate([train["T_max_C"], late["T_max_C"], other["T_max_C"]])
    for col, name in enumerate(names):
        allp = np.concatenate([preds[name]["cv"], preds[name]["late"], preds[name]["other"]])
        e = np.concatenate(
            [
                train[TARGET] - preds[name]["cv"],
                late[TARGET] - preds[name]["late"],
                other[TARGET] - preds[name]["other"],
            ]
        )
        for row, (x, xl) in enumerate(
            zip((allp, cyc, tmax), ("прогноз, А·ч", "номер цикла", "T_max, °C"))
        ):
            ax = axs[row, col]
            for p in ("CV", "поздние", "B0018"):
                ax.scatter(x[part == p], e[part == p], s=10, label=p)
            ax.axhline(0, color="k", lw=1)
            ax.set_xlabel(xl)
            ax.set_ylabel("остаток, А·ч")
            ax.set_title(TITLES[name])
        axs[0, col].legend()
    fig.savefig(out / "residuals.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(10, 15), gridspec_kw={"height_ratios": [1.3, 1]})
    corr = train[FEATURES + ["cycle", TARGET]].corr().to_numpy()
    lab = FEATURES + ["cycle", TARGET]
    im = axs[0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    axs[0].set_xticks(range(len(lab)), lab, rotation=45, ha="right")
    axs[0].set_yticks(range(len(lab)), lab)
    for i in range(len(lab)):
        for j in range(len(lab)):
            axs[0].text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=11)
    fig.colorbar(im, ax=axs[0], shrink=0.8)
    axs[0].set_title("Корреляции Пирсона (обучающая часть)")
    for j, f in enumerate(FEATURES):
        axs[1].semilogx(alphas, path[:, j], lw=2, label=f)
    axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_xlabel("alpha")
    axs[1].set_ylabel("стандартизованный коэффициент")
    axs[1].set_title("Путь коэффициентов Ridge (степень 1)")
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(out / "correlations_ridge_path.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.toml")
    ap.add_argument("--no-report", action="store_true", help="не собирать report/report.pdf")
    args = ap.parse_args(argv)
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(cfg["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    paths = download_raw(cfg["data"])
    df = add_physical(load_all(paths))
    df.to_csv(out / "features.csv", index=False)

    # Lasso/Elastic Net при alpha у нижнего края сетки сходятся медленно; предупреждения о
    # недостигнутом допуске не меняют сравнение (ошибка CV записывается в metrics.json).
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    train, late, other, groups, res, curves, preds = evaluate(cfg, df)
    candidates = {k: v for k, v in res.items() if k != "const"}
    selected = min(candidates, key=lambda k: candidates[k]["cv_block"]["RMSE"])
    # лучшая модель на признаках цикла (без физического признака Q = I·t)
    feat_models = {k: v for k, v in candidates.items() if v["features"] == FEATURES}
    selected_feat = min(feat_models, key=lambda k: feat_models[k]["cv_block"]["RMSE"])
    alphas, path = ridge_path(cfg, train)
    res_plot = dict(res, selected=selected_feat)
    plots(out, df, cfg, train, late, other, res_plot, curves, preds, alphas, path)

    record = {
        "command": " ".join(["uv run python -m battery_capacity.train"] + sys.argv[1:]),
        "commit": git_commit(),
        "config": cfg,
        "data_sha256": {b: sha256(p) for b, p in paths.items()},
        "environment": environment(),
        "split": {
            "train": {
                b: [int(g["cycle"].min()), int(g["cycle"].max())]
                for b, g in train.groupby("battery")
            },
            "test_late": {
                b: [int(g["cycle"].min()), int(g["cycle"].max())]
                for b, g in late.groupby("battery")
            },
            "test_other": {
                b: [int(g["cycle"].min()), int(g["cycle"].max())]
                for b, g in other.groupby("battery")
            },
            "n": {
                "train": len(train),
                "test_late": len(late),
                "test_other": len(other),
            },
        },
        "hypotheses": hypotheses(train),
        "models": res,
        "selected_model": selected,
        "selected_feature_model": selected_feat,
        "random_split_interpolation": {
            selected_feat: random_split_baseline(cfg, df, res[selected_feat]),
            "ols_cycle": random_split_baseline(cfg, df, res["ols_cycle"]),
        },
        "coef_stability_bootstrap": stability(cfg, train, groups),
        "residual_trends": residual_trends(train, late, other, preds, ["ols_cycle", selected_feat]),
        "cv_curves": curves,
    }
    (out / "metrics.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    make_table(out / "metrics.json", out / "table.md")
    print((out / "table.md").read_text(encoding="utf-8"))
    if not args.no_report:
        build_report(["--metrics", str(out / "metrics.json")])


if __name__ == "__main__":
    main()

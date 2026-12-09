"""Сборка отчёта: uv run python -m battery_capacity.report

Читает только сохранённый data/processed/metrics.json, пишет числа и таблицы для LaTeX
в report/generated/ и собирает report/report.pdf командой latexmk (XeLaTeX).
Чисел, набранных вручную, в report.tex нет: все они приходят из generated/values.tex
и generated/*.tex.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

NAMES = {
    "const": "среднее (базовая)",
    "ols_cycle": "МНК по номеру цикла (базовая)",
    "ols_features": "МНК по 6 признакам",
    "ols_physical": "физическая, $Q=I t$",
    "poly_ols": "полином, МНК",
    "poly_ridge": "полином, Ridge",
    "poly_lasso": "полином, Lasso",
    "poly_enet": "полином, Elastic Net",
}
FEATURE_TEX = {
    "t_dis_s": r"$t_\text{разр}$",
    "V_mean_V": r"$\bar V$",
    "I_mean_A": r"$\bar I$",
    "T_max_C": r"$T_\text{max}$",
    "V_min_V": r"$V_\text{min}$",
    "V_max_V": r"$V_\text{max}$",
}


def num(x, digits=4):
    """Число с десятичной запятой (ГОСТ), минус как в математике."""
    s = f"{x:.{digits}f}".replace(".", "{,}")
    return s.replace("-", r"\ensuremath{-}", 1) if s.startswith("-") else s


def sci(x):
    """alpha в виде 10^{k} или m·10^{k}."""
    m, e = f"{x:.1e}".split("e")
    e = int(e)
    return f"$10^{{{e}}}$" if m == "1.0" else f"${m.replace('.', '{,}')}\\cdot 10^{{{e}}}$"


def pct(x):
    return f"{100 * x:.0f}\\,\\%"


def tt(name):
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def ci(c, digits=4):
    return f"[{num(c[0], digits)}; {num(c[1], digits)}]"


SUFFIX = {"B0005": "Five", "B0006": "Six", "B0007": "Seven", "B0018": "Eighteen"}


def values(m):
    """Макросы \\v<Имя> для чисел в тексте."""
    h = m["hypotheses"]
    md = m["models"]
    sel = m["selected_model"]
    curve = {r["degree"]: r for r in m["cv_curves"]["poly_ols"]}
    rnd = m["random_split_interpolation"]
    env = m["environment"]
    v = {
        "Commit": m["commit"],
        "Seed": str(m["config"]["seed"]),
        "NRuns": str(m["config"]["n_runs"]),
        "NBoot": str(m["config"]["n_bootstrap"]),
        "Folds": str(m["config"]["split"]["cv_folds"]),
        "Block": str(m["config"]["split"]["cv_block"]),
        "TrainPct": f"{100 * m['config']['split']['train_fraction']:.0f}",
        "NTrain": str(m["split"]["n"]["train"]),
        "NLate": str(m["split"]["n"]["test_late"]),
        "NOther": str(m["split"]["n"]["test_other"]),
        "TrainLast": str(m["split"]["train"]["B0005"][1]),
        "LateFirst": str(m["split"]["test_late"]["B0005"][0]),
        "LateLast": str(m["split"]["test_late"]["B0005"][1]),
        "OtherLast": str(m["split"]["test_other"]["B0018"][1]),
        "Selected": tt(sel),
        "SelectedDeg": str(md[sel]["degree"]),
        "HOneSlope": num(h["H1_coulomb_counting"]["slope"]["est"]),
        "HOneSlopeCI": ci(h["H1_coulomb_counting"]["slope"]["ci95"]),
        "HOneIcpt": num(h["H1_coulomb_counting"]["intercept"]["est"]),
        "HOneIcptCI": ci(h["H1_coulomb_counting"]["intercept"]["ci95"]),
        "PhysLateRMSE": num(md["ols_physical"]["test_late"]["RMSE"]),
        "CycleRandRTwo": num(rnd["ols_cycle"]["R2"][0], 2),
        "CycleLateRTwo": num(md["ols_cycle"]["test_late"]["R2"], 2),
        "CycleOtherRTwo": num(md["ols_cycle"]["test_other"]["R2"], 2),
        "SelRandRMSE": num(rnd[sel]["RMSE"][0]),
        "SelCV": num(md[sel]["cv_block"]["RMSE"]),
        "SelLateRMSE": num(md[sel]["test_late"]["RMSE"]),
        "SelOtherRMSE": num(md[sel]["test_other"]["RMSE"]),
        "LinCV": num(md["ols_features"]["cv_block"]["RMSE"]),
        "LinLateRMSE": num(md["ols_features"]["test_late"]["RMSE"]),
        "LateRatio": num(md[sel]["test_late"]["RMSE"] / rnd[sel]["RMSE"][0], 1),
        "DegOneCV": num(curve[1]["cv_RMSE"]),
        "DegTwoCV": num(curve[2]["cv_RMSE"]),
        "DegThreeCV": num(curve[3]["cv_RMSE"]),
        "Python": env["python"],
        "Machine": env["machine"].replace("_", r"\_"),
    }
    for b, d in h["H2_fade_with_cycle"].items():
        v["HTwo" + SUFFIX[b]] = num(d["slope_Ah_per_cycle"]["est"])
    for b, d in h["H3_spearman"].items():
        v["HThreeMean" + SUFFIX[b]] = num(d["V_mean_V"], 2)
        v["HThreeMax" + SUFFIX[b]] = num(d["V_max_V"], 2)
    for lib, ver in env["libraries"].items():
        v["Lib" + lib.replace("-", "").capitalize()] = ver
    for b, s in m["data_sha256"].items():
        v["Sha" + SUFFIX[b]] = r"\texttt{" + s + "}"
    return "\n".join(f"\\newcommand{{\\v{k}}}{{{val}}}" for k, val in v.items()) + "\n"


def tab_models(m):
    rows = []
    for name, r in m["models"].items():
        deg = "---" if name in ("const",) else str(r["degree"])
        a = "---" if r["alpha"] is None else sci(r["alpha"])
        t, o = r["train"], r["test_late"]
        ot = r["test_other"]
        rows.append(
            " & ".join(
                [
                    NAMES[name],
                    deg,
                    a,
                    num(t["RMSE"]),
                    num(r["cv_block"]["RMSE"]),
                    num(r["cv_random_mean"]["RMSE"]),
                    f"{num(o['RMSE'])} / {num(o['R2'], 3)}",
                    f"{num(ot['RMSE'])} / {num(ot['R2'], 3)}",
                ]
            )
            + r" \\"
        )
    return "\n".join(rows) + "\n"


def tab_mae(m):
    rows = []
    for name, r in m["models"].items():
        cells = [NAMES[name]]
        for part in ("train", "cv_block", "test_late", "test_other"):
            cells.append(f"{num(r[part]['MAE'])} / {num(r[part]['R2'], 3)}")
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows) + "\n"


def tab_residuals(m):
    parts = {"cv": "CV", "late": "поздние циклы", "other": "B0018"}
    rows = []
    for name, d in m["residual_trends"].items():
        for p, lab in parts.items():
            r = d[p]
            rows.append(
                " & ".join(
                    [
                        tt(name),
                        lab,
                        num(r["mean_residual_Ah"]),
                        num(r["spearman_vs_prediction"], 2),
                        num(r["spearman_vs_cycle"], 2),
                        num(r["spearman_vs_T_max"], 2),
                    ]
                )
                + r" \\"
            )
    return "\n".join(rows) + "\n"


def tab_bootstrap(m):
    b = m["coef_stability_bootstrap"]
    kinds = ("ols", "ridge", "lasso", "enet")
    head = ["признак"]
    for k in kinds:
        lab = {"ols": "МНК", "ridge": "Ridge", "lasso": "Lasso", "enet": "Elastic Net"}[k]
        head.append(lab if b[k]["alpha"] is None else f"{lab}, $\\alpha$ = {sci(b[k]['alpha'])}")
    rows = [" & ".join(head) + r" \\ \hline"]
    for f, ftex in FEATURE_TEX.items():
        cells = [ftex]
        for k in kinds:
            c = b[k]["coef"][f]
            cells.append(
                f"{num(c['median'])} \\newline {ci([c['q2.5'], c['q97.5']])} \\newline "
                f"{pct(c['share_positive'])}"
            )
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_interp(m):
    sel = m["selected_feature_model"]
    rows = []
    for name in ("ols_cycle", sel):
        r = m["models"][name]
        rnd = m["random_split_interpolation"][name]
        items = [
            (
                "случайное разбиение 60/40",
                f"{num(rnd['RMSE'][0])} $\\pm$ {num(rnd['RMSE'][1])}",
                num(rnd["R2"][0], 3),
            ),
            (
                "случайная CV на ранних циклах",
                num(r["cv_random_mean"]["RMSE"]),
                num(r["cv_random_mean"]["R2"], 3),
            ),
            (
                "блочная CV на ранних циклах",
                num(r["cv_block"]["RMSE"]),
                num(r["cv_block"]["R2"], 3),
            ),
            (
                "поздние циклы (экстраполяция)",
                num(r["test_late"]["RMSE"]),
                num(r["test_late"]["R2"], 3),
            ),
            (
                "другой аккумулятор B0018",
                num(r["test_other"]["RMSE"]),
                num(r["test_other"]["R2"], 3),
            ),
        ]
        for lab, e, r2 in items:
            rows.append(f"{NAMES[name]} & {lab} & {e} & {r2} \\\\")
        rows.append(r"\hline")
    return "\n".join(rows) + "\n"


def write_generated(metrics_path, gen_dir):
    m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    gen = Path(gen_dir)
    gen.mkdir(parents=True, exist_ok=True)
    files = {
        "values.tex": values(m),
        "tab_models.tex": tab_models(m),
        "tab_mae.tex": tab_mae(m),
        "tab_residuals.tex": tab_residuals(m),
        "tab_bootstrap.tex": tab_bootstrap(m),
        "tab_interp.tex": tab_interp(m),
    }
    for name, text in files.items():
        (gen / name).write_text(text, encoding="utf-8")
    return files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="data/processed/metrics.json")
    ap.add_argument("--tex", default="report/report.tex")
    args = ap.parse_args(argv)
    tex = Path(args.tex)
    write_generated(args.metrics, tex.parent / "generated")
    build = tex.parent / "build"
    subprocess.run(
        [
            "latexmk",
            "-cd",
            "-xelatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-quiet",
            "-outdir=build",
            str(tex),
        ],
        check=True,
    )
    shutil.copy(build / (tex.stem + ".pdf"), tex.parent / "report.pdf")
    print(tex.parent / "report.pdf")


if __name__ == "__main__":
    main()

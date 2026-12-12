"""Сборка отчёта: uv run python -m glass_type.report

Читает только сохранённый data/processed/metrics.json, пишет числа и таблицы для LaTeX
в report/generated/ и собирает report/report.pdf командой latexmk (XeLaTeX).
Чисел, набранных вручную, в report.tex нет: все они приходят из generated/*.tex.
"""

import argparse
import itertools
import json
import shutil
import subprocess
from pathlib import Path

ORDER = ["dummy", "logreg", "knn", "svm", "tree", "forest", "boosting"]
NAMES = {
    "dummy": "Dummy (самый частый класс)",
    "logreg": "логистическая регрессия",
    "knn": "kNN",
    "svm": "SVM, ядро RBF",
    "tree": "дерево решений",
    "forest": "случайный лес",
    "boosting": "HistGradientBoosting",
}
SHORT = {"boosting": r"HistGradient\-Boosting"}
CLASSES = ["1", "2", "3", "5", "6", "7"]
CLASS_NAMES = {
    "1": "окна зданий, флоат",
    "2": "окна зданий, не флоат",
    "3": "окна автомобилей, флоат",
    "5": "тара",
    "6": "посуда",
    "7": "фары",
}
METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "roc_auc_ovr"]


def num(x, digits=3):
    """Число с десятичной запятой (ГОСТ), минус как в математике."""
    s = f"{x:.{digits}f}".replace(".", "{,}")
    return s.replace("-", r"\ensuremath{-}", 1) if s.startswith("-") else s


def pm(d, digits=3):
    return f"{num(d['mean'], digits)} $\\pm$ {num(d['std'], digits)}"


def tt(name):
    return r"\texttt{" + str(name).replace("_", r"\_") + "}"


def pval(v):
    """Значение гиперпараметра для таблицы."""
    if v is None:
        return "None"
    if isinstance(v, float):
        s = f"{v:.3g}"
        if "e" in s:
            s = f"{v:.0f}" if v >= 1 else f"{v:.1e}"
        return s.replace(".", "{,}")
    if isinstance(v, str):
        return tt(v)
    return str(v)


def pnum(v):
    """Значение гиперпараметра в тексте ячейки: десятичная запятая, None словами."""
    if v is None:
        return "нет"
    if isinstance(v, str):
        return tt(v)
    return pval(v)


def chosen(k, v):
    if k == "max_depth" and v is None:
        return "без ограничения"
    if k == "max_features" and v == 0.5:
        return "половина признаков"
    return pnum(v)


def params(p):
    """Выбранные значения: по одному параметру в строке ячейки."""
    return r" \newline ".join(f"{tt(k)} = {chosen(k, v)}" for k, v in p.items()) or "---"


def words(vals):
    """Перечень значений через запятую."""
    return ", ".join(pnum(v) for v in vals)


def is_log_grid(v):
    nums = [x for x in v if isinstance(x, float)]
    if len(nums) < 5 or len(nums) != len(v):
        return False
    r = [b / a for a, b in itertools.pairwise(nums)]
    return max(r) / min(r) < 1.001


def space_item(k, v):
    if isinstance(v, str):  # распределение scipy: «loguniform(a, b)» или «randint(a, b)»
        dist, args = v.split("(", 1)
        a, b = (float(x) for x in args.rstrip(")").split(","))
        if dist == "randint":
            return f"{tt(k)}: целое от {int(a)} до {int(b) - 1}"
        return f"{tt(k)}: лог-равномерно от {pval(a)} до {pval(b)}"
    if k == "max_features" and v == ["sqrt", 0.5, 1.0]:
        return f"{tt(k)}: {tt('sqrt')}, половина или все признаки"
    if k == "class_weight":
        return f"{tt(k)}: нет или {tt('balanced')}"
    if is_log_grid(v):
        return (
            f"{tt(k)}: {len(v)} значений от {pval(v[0])} до {pval(v[-1])}, равномерно по логарифму"
        )
    if k == "max_depth":
        return f"{tt(k)}: " + words([x for x in v if x is not None]) + " или без ограничения"
    return f"{tt(k)}: {words(v)}"


def space(s):
    """Пространство поиска: по одному параметру в строке ячейки."""
    return r" \newline ".join(space_item(k, v) for k, v in s.items()) or "---"


def values(m):
    """Макросы \\v<Имя> для чисел в тексте."""
    fin = m["final_model"]
    cv, te = m["cv"], m["test"]
    sp = m["config"]["split"]
    fc, bc = m["forest_curve"], m["boosting_curve"]
    lrs = list(bc)
    sc = m["scaling_check"]
    ci = m["final"]["auc_test_ci95"]
    hard = m["final"]["hard_classes"]
    best_cv = sorted((n for n in ORDER if n != "dummy"), key=lambda n: -cv[n]["f1_macro"]["mean"])
    best_test = max((n for n in ORDER if n != "dummy"), key=lambda n: te[n]["metrics"]["f1_macro"])
    tcd = m["tree_curves"]["max_depth"]
    imin = min(range(len(tcd["val_err"])), key=lambda i: tcd["val_err"][i])
    auc_cv = m["final"]["auc_cv_per_class"]
    cmcv = m["final"]["confusion_cv"]
    env = m["environment"]
    v = {
        "Commit": m["commit"],
        "Seed": str(m["config"]["seed"]),
        "NRuns": str(m["config"]["n_runs"]),
        "NSamples": str(m["n_samples"]),
        "NTrain": str(m["split"]["n_train"]),
        "NTest": str(m["split"]["n_test"]),
        "TestPct": f"{100 * sp['test_size']:.0f}",
        "Folds": str(sp["cv_folds"]),
        "Repeats": str(sp["cv_repeats"]),
        "NSplits": str(sp["cv_folds"] * sp["cv_repeats"]),
        "SearchRepeats": str(sp["search_repeats"]),
        "CurveRepeats": str(sp["curve_repeats"]),
        "NIter": str(m["config"]["search"]["random_n_iter"]),
        "ForestTrees": str(m["config"]["search"]["forest_trees"]),
        "NBoot": str(m["config"]["curves"]["n_bootstrap"]),
        "NPerm": str(m["config"]["curves"]["n_permutation"]),
        "MinClass": str(min(m["class_counts"].values())),
        "MaxClass": str(max(m["class_counts"].values())),
        "Final": NAMES[fin],
        "FinalCV": pm(cv[fin]["f1_macro"]),
        "FinalTestFOne": num(te[fin]["metrics"]["f1_macro"]),
        "FinalTestBal": num(te[fin]["metrics"]["balanced_accuracy"]),
        "FinalTestAcc": num(te[fin]["metrics"]["accuracy"]),
        "FinalTestAUC": num(te[fin]["metrics"]["roc_auc_ovr"]),
        "FinalAUCLo": num(ci["macro"][0]),
        "FinalAUCHi": num(ci["macro"][1]),
        "FinalCVAUC": pm(cv[fin]["roc_auc_ovr"]),
        "SecondCV": NAMES[best_cv[1]],
        "SecondCVF": pm(cv[best_cv[1]]["f1_macro"]),
        "BestTest": NAMES[best_test],
        "BestTestF": num(te[best_test]["metrics"]["f1_macro"]),
        "DummyCV": pm(cv["dummy"]["f1_macro"]),
        "DummyAcc": num(cv["dummy"]["accuracy"]["mean"]),
        "TreeBestDepth": str(tcd["values"][imin]),
        "TreeTrainErrDeep": num(tcd["train_err"][-1]),
        "TreeValErrDeep": num(tcd["val_err"][-1]),
        "TreeValErrMin": num(tcd["val_err"][imin]),
        "ForestErrOne": num(fc["err_mean"][0]),
        "ForestErrLast": num(fc["err_mean"][-1]),
        "ForestStdOne": num(fc["err_std"][0]),
        "ForestStdLast": num(fc["err_std"][-1]),
        "ForestTreesLast": str(fc["n_trees"][-1]),
        "TreeErr": num(fc["tree_err_mean"]),
        "TreeErrStd": num(fc["tree_err_std"]),
        "LrA": num(float(lrs[0]), 2),
        "LrB": num(float(lrs[1]), 2),
        "LrABest": str(bc[lrs[0]]["best_iter"]),
        "LrBBest": str(bc[lrs[1]]["best_iter"]),
        "LrAErr": num(bc[lrs[0]]["best_val_err"]),
        "LrBErr": num(bc[lrs[1]]["best_val_err"]),
        "BoostIter": str(len(bc[lrs[0]]["val_err"])),
        "TreeScaleDiff": num(sc["tree"]["max_abs_diff"]),
        "ForestScaleDiff": num(sc["forest"]["max_abs_diff"]),
        "BoostScaleDiff": num(sc["boosting"]["max_abs_diff"]),
        "HardA": str(hard[0]),
        "HardB": str(hard[1]),
        "HardAName": CLASS_NAMES[str(hard[0])],
        "HardBName": CLASS_NAMES[str(hard[1])],
        "CVOneTotal": str(sum(cmcv[0])),
        "CVOneAsTwo": str(cmcv[0][1]),
        "CVOneAsThree": str(cmcv[0][2]),
        "CVTwoTotal": str(sum(cmcv[1])),
        "CVTwoAsOne": str(cmcv[1][0]),
        "CVTwoAsThree": str(cmcv[1][2]),
        "CVThreeTotal": str(sum(cmcv[2])),
        "CVThreeAsOne": str(cmcv[2][0]),
        "CVThreeAsTwo": str(cmcv[2][1]),
        "AUCTwoStd": num(auc_cv["2"]["std"]),
        "AUCThreeStd": num(auc_cv["3"]["std"]),
        "AUCSixStd": num(auc_cv["6"]["std"]),
        "MacroAUCMin": num(min(cv[fin]["roc_auc_ovr"]["splits"])),
        "MacroAUCMax": num(max(cv[fin]["roc_auc_ovr"]["splits"])),
        "Sha": r"\nolinkurl{" + m["data_sha256"] + "}",
        "Python": env["python"],
        "Machine": env["machine"].replace("_", r"\_"),
        "Seconds": f"{m['seconds']:.0f}",
    }
    for lib, ver in env["libraries"].items():
        v["Lib" + lib.replace("-", "").capitalize()] = ver
    return "\n".join(f"\\newcommand{{\\v{k}}}{{{val}}}" for k, val in v.items()) + "\n"


def tab_counts(m):
    n = m["n_samples"]
    rows = []
    for c in CLASSES:
        k = m["class_counts"][c]
        rows.append(
            f"{c} & {CLASS_NAMES[c]} & {k} & {num(100 * k / n, 1)} & "
            f"{m['split']['train_counts'][c]} & {m['split']['test_counts'][c]} \\\\ \\hline"
        )
    return "\n".join(rows) + "\n"


def tab_search(m):
    rows = []
    for name in ORDER[1:]:
        s = m["search"][name]
        rows.append(
            f"{SHORT.get(name, NAMES[name])} & {s['search'].replace('Search', r'\-Search')} "
            f"({s['n_candidates']}) & {space(s['space'])} & "
            f"{params(s['best_params'])} & {num(s['best_cv_f1_macro'])} \\\\ \\hline"
        )
    return "\n".join(rows) + "\n"


def label(m, name):
    return r"\textbf{" + NAMES[name] + "}" if name == m["final_model"] else NAMES[name]


def tab_cv(m):
    rows = []
    for name in ORDER:
        c = m["cv"][name]
        rows.append(" & ".join([label(m, name)] + [pm(c[k]) for k in METRICS]) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_test(m):
    rows = []
    for name in ORDER:
        t = m["test"][name]["metrics"]
        rows.append(" & ".join([label(m, name)] + [num(t[k]) for k in METRICS]) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_scaling(m):
    rows = []
    for name, d in m["scaling_check"].items():
        rows.append(
            f"{NAMES[name]} & {num(d['f1_raw'])} & {num(d['f1_scaled'])} & "
            f"{num(d['max_abs_diff'])} \\\\ \\hline"
        )
    return "\n".join(rows) + "\n"


def tab_classes(m):
    fin = m["final_model"]
    t = m["test"][fin]
    f = m["final"]
    rows = []
    for c in CLASSES:
        lo, hi = f["auc_test_ci95"]["per_class"][c]
        cells = [
            f"{c}: {CLASS_NAMES[c]}",
            str(m["split"]["test_counts"][c]),
            num(t["f1_per_class"][c], 2),
            num(t["auc_per_class"][c]),
            f"[{num(lo, 2)}; {num(hi, 2)}]",
            pm(f["auc_cv_per_class"][c]),
            num(f["ap_per_class"][c], 2),
        ]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_confusion_cv(m):
    rows = []
    for c, row in zip(CLASSES, m["final"]["confusion_cv"]):
        rows.append(" & ".join([c, *map(str, row)]) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_importance(m):
    items = sorted(m["final"]["permutation_importance"].items(), key=lambda kv: -kv[1]["mean"])
    return "\n".join(f"{k} & {pm(d)} \\\\ \\hline" for k, d in items) + "\n"


def write_generated(metrics_path, gen_dir):
    m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    gen = Path(gen_dir)
    gen.mkdir(parents=True, exist_ok=True)
    files = {
        "values.tex": values(m),
        "tab_counts.tex": tab_counts(m),
        "tab_search.tex": tab_search(m),
        "tab_cv.tex": tab_cv(m),
        "tab_test.tex": tab_test(m),
        "tab_scaling.tex": tab_scaling(m),
        "tab_classes.tex": tab_classes(m),
        "tab_confusion_cv.tex": tab_confusion_cv(m),
        "tab_importance.tex": tab_importance(m),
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
    from glass_type.supplement import generate

    generate()
    from glass_type.validation_report import generate as validation_report

    validation_report()
    from glass_type.diagnosis_report import generate as diagnosis_report

    diagnosis_report()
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

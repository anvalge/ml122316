"""Сборка отчёта: uv run python -m kovasznay_pinn.report

Читает только сохранённый data/processed/metrics.json и рисунки из data/processed/, пишет
числа и таблицы для LaTeX в report/generated/, копирует рисунки в report/figures/ и собирает
report/report.pdf командой latexmk (XeLaTeX). Папка report/ после этого самодостаточна:
её можно загрузить в Overleaf (компилятор XeLaTeX) без остальной части проекта.
"""

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

VARIANTS = {  # имя варианта в metrics.json -> суффикс макросов
    "pinn_w1": "Main",
    "pinn_w0": "NoDiv",
    "pinn_w0.1": "WSmall",
    "pinn_w10": "WBig",
    "bc_only": "Ctrl",
}
NAMES = {
    "pinn_w1": r"PINN, $w_{div} = 1$ (основная)",
    "pinn_w0": r"PINN, $w_{div} = 0$ (без штрафа)",
    "pinn_w0.1": r"PINN, $w_{div} = 0{,}1$",
    "pinn_w10": r"PINN, $w_{div} = 10$",
    "bc_only": "контроль: только граница",
}
ORDER = ["bc_only", "pinn_w0", "pinn_w0.1", "pinn_w1", "pinn_w10"]
METRICS = ["rel_l2_u", "rel_l2_v", "rel_l2_p", "div_rms", "mom_rms", "bc_rms"]
STOP = {
    "max_steps": "предел шагов",
    "early_stopping": "ранняя остановка",
    "cpu_budget": "предел CPU",
}


def num(x, digits=3):
    """Число с десятичной запятой (ГОСТ), минус как в математике."""
    s = f"{x:.{digits}f}".replace(".", "{,}")
    return s.replace("-", r"\ensuremath{-}", 1) if s.startswith("-") else s


def sci(x, digits=2):
    """Число в виде a·10^b для малых величин."""
    if x == 0:
        return "0"
    m, e = f"{x:.{digits - 1}e}".split("e")
    e = int(e)
    if -2 <= e <= 2:
        return num(x, max(0, digits - 1 - e))
    return f"\\ensuremath{{{m.replace('.', '{,}')}\\cdot 10^{{{e}}}}}"


def pm(d, digits=3):
    return f"{num(d['mean'], digits)} \\ensuremath{{\\pm}} {num(d['std'], digits)}"


def values(m):
    """Макросы \\v<Имя> для чисел в тексте."""
    cfg = m["config"]
    pr, dc, tr, pc = cfg["problem"], cfg["data"], cfg["train"], cfg["pilot"]
    s = m["summary"]
    env = m["environment"]
    pilot = m["pilot"]
    v = {
        "Commit": m["commit"],
        "Sha": r"\nolinkurl{" + m["data_sha256"] + "}",
        "Re": f"{pr['re']:g}",
        "Nu": num(1 / pr["re"], 2),
        "Lambda": num(m["lambda"], 4),
        "Xmin": num(pr["x_min"], 1),
        "Xmax": num(pr["x_max"], 1),
        "Ymin": num(pr["y_min"], 1),
        "Ymax": num(pr["y_max"], 1),
        "NInterior": str(dc["n_interior"]),
        "NBoundary": str(dc["n_boundary"]),
        "NColloc": str(dc["n_interior"] + dc["n_boundary"]),
        "NValI": str(dc["n_val_interior"]),
        "NValB": str(dc["n_val_boundary"]),
        "TestGrid": str(dc["test_grid"]),
        "NTest": str(dc["test_grid"] ** 2),
        "PlotGrid": str(dc["plot_grid"]),
        "Seed": str(cfg["seed"]),
        "NRuns": str(cfg["n_runs"]),
        "SeedLast": str(cfg["seed"] + cfg["n_runs"] - 1),
        "NNets": str(len(m["runs"])),
        "Threads": str(cfg["torch_threads"]),
        "MaxSteps": str(tr["max_steps"]),
        "Lr": sci(tr["lr"], 1),
        "LrMin": sci(tr["lr_min"], 1),
        "EvalEvery": str(tr["eval_every"]),
        "Patience": str(tr["patience"]),
        "PatienceSteps": str(tr["patience"] * tr["eval_every"]),
        "MaxCPUh": f"{tr['max_cpu_seconds'] / 3600:g}",
        "Hidden": "×".join(map(str, [len(cfg["model"]["hidden"]), cfg["model"]["hidden"][0]])),
        "Width": str(cfg["model"]["hidden"][0]),
        "Depth": str(len(cfg["model"]["hidden"])),
        "NParams": str(s["pinn_w1"]["n_params"]),
        "ParamKB": num(s["pinn_w1"]["n_params"] * 8 / 1024, 1),
        "PilotPct": f"{100 * pc['fraction']:.0f}",
        "PilotSteps": str(pc["max_steps"]),
        "PilotNI": str(pilot["n_interior"]),
        "PilotNB": str(pilot["n_boundary"]),
        "PilotValFirst": num(pilot["val_first"], 2),
        "PilotValBest": num(pilot["best_val"], 3),
        "PilotCPU": num(pilot["cpu_seconds"], 1),
        "ExactMom": sci(m["exact_residual"]["mom_rms"]),
        "ExactDiv": sci(m["exact_residual"]["div_rms"]),
        "DminTestTrain": sci(m["min_dist_test_train"]),
        "Python": env["python"],
        "Machine": env["machine"].replace("_", r"\_"),
        "CPUCount": str(env["cpu_count"]),
        "Minutes": f"{m['seconds'] / 60:.0f}",
        "CPUTotalMin": f"{m['cpu_seconds_total'] / 60:.0f}",
        "PeakRSS": f"{max(r['peak_rss_mb'] for r in m['runs']):.0f}",
        "DivRatio": f"{s['pinn_w0']['div_rms']['mean'] / s['pinn_w1']['div_rms']['mean']:.0f}",
        "AmpRatio": f"{math.exp(-m['lambda'] * (pr['x_max'] - pr['x_min'])):.0f}",
        "CompareA": num(cfg["ablation"]["compare_weights"][0], 0),
        "CompareB": num(cfg["ablation"]["compare_weights"][1], 0),
    }
    for lib, ver in env["libraries"].items():
        v["Lib" + lib.capitalize()] = ver
    for name, suf in VARIANTS.items():
        a = s[name]
        for k, mac in [
            ("rel_l2_u", "U"),
            ("rel_l2_v", "V"),
            ("rel_l2_p", "P"),
            ("div_rms", "Div"),
            ("mom_rms", "Mom"),
            ("bc_rms", "Bc"),
            ("rmse_vel", "Vel"),
            ("max_vel_err", "MaxVel"),
        ]:
            v[mac + suf] = num(a[k]["mean"], 3)
            v[mac + suf + "Pm"] = pm(a[k])
        v["Step" + suf] = f"{a['best_step']['mean']:.0f}"
        v["CPU" + suf] = f"{a['cpu_seconds']['mean']:.0f}"
    for k, val in m.get("failures", {}).items():
        v[k] = num(val, 3) if isinstance(val, float) else str(val)
    return "\n".join(f"\\newcommand{{\\v{k}}}{{{val}}}" for k, val in v.items()) + "\n"


def tab_sizes(m):
    dc = m["config"]["data"]
    rows = [
        ("обучение: коллокации внутри", dc["n_interior"], "невязки (1)--(3)"),
        ("обучение: граница", dc["n_boundary"], "$u, v$ точного решения"),
        ("валидация: внутри", dc["n_val_interior"], "невязки, ранняя остановка"),
        ("валидация: граница", dc["n_val_boundary"], "$u, v$, ранняя остановка"),
        (
            f"тест: сетка {dc['test_grid']}×{dc['test_grid']}",
            dc["test_grid"] ** 2,
            "все метрики, один раз",
        ),
    ]
    return "\n".join(f"{a} & {b} & {c} \\\\ \\hline" for a, b, c in rows) + "\n"


def tab_results(m):
    rows = []
    for name in ORDER:
        a = m["summary"][name]
        cells = [NAMES[name]] + [pm(a[k]) for k in METRICS]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_cost(m):
    rows = []
    for name in ORDER:
        a = m["summary"][name]
        stops = sorted(set(a["stop_reasons"]))
        rows.append(
            f"{NAMES[name]} & {a['n_params']} & "
            f"{a['best_step']['mean']:.0f} ({min(a['best_step']['runs']):.0f}--"
            f"{max(a['best_step']['runs']):.0f}) & {', '.join(STOP[x] for x in stops)} & "
            f"{num(a['cpu_seconds']['mean'], 0)} $\\pm$ {num(a['cpu_seconds']['std'], 0)} "
            r"\\ \hline"
        )
    return "\n".join(rows) + "\n"


def write_generated(metrics_path, gen_dir):
    m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    gen = Path(gen_dir)
    gen.mkdir(parents=True, exist_ok=True)
    files = {
        "values.tex": values(m),
        "tab_sizes.tex": tab_sizes(m),
        "tab_results.tex": tab_results(m),
        "tab_cost.tex": tab_cost(m),
    }
    for name, text in files.items():
        (gen / name).write_text(text, encoding="utf-8")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="data/processed/metrics.json")
    ap.add_argument("--tex", default="report/report.tex")
    args = ap.parse_args(argv)
    tex = Path(args.tex)
    m = write_generated(args.metrics, tex.parent / "generated")
    figs = tex.parent / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for name in m["figures"]:
        shutil.copy(Path(args.metrics).parent / name, figs / name)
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
    shutil.copy(tex.parent / "build" / (tex.stem + ".pdf"), tex.parent / "report.pdf")
    print(tex.parent / "report.pdf")


if __name__ == "__main__":
    main()

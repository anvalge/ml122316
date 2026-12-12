"""Сборка отчёта: uv run python -m seismic_hazard.report

Читает только сохранённый data/processed/metrics.json, пишет числа и таблицы для LaTeX в
report/generated/, копирует рисунки в report/figures/ и собирает report/report.pdf командой
latexmk (XeLaTeX). Папка report/ после этого самодостаточна (её можно открыть в Overleaf).
Чисел, набранных вручную, в report.tex нет: все они приходят из generated/*.tex.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

MODELS = ["dummy", "logreg", "hgb", "narrow", "wide", "narrow_log", "wide_log"]
NETS = ["narrow", "wide", "narrow_log", "wide_log"]
NAMES = {
    "dummy": "Dummy (доля класса)",
    "logreg": "логистическая регрессия",
    "hgb": "HistGradientBoosting",
    "narrow": "MLP узкая",
    "wide": "MLP широкая",
    "narrow_log": "MLP узкая + $\\log E$",
    "wide_log": "MLP широкая + $\\log E$",
    "rule": "оценка seismic",
}
MACRO = {
    "dummy": "Dummy",
    "logreg": "Lr",
    "hgb": "Hgb",
    "narrow": "Narrow",
    "wide": "Wide",
    "narrow_log": "NarrowLog",
    "wide_log": "WideLog",
}
METRICS = {
    "pr_auc": "Pr",
    "roc_auc": "Roc",
    "recall": "Rec",
    "fpr": "Fpr",
    "precision": "Prec",
    "balanced_accuracy": "Bal",
    "f1_macro": "Fone",
}
OPT = {"sgd": "SGD", "adam": "Adam", "adamw": "AdamW"}
FIGURES = [
    "synthetic.png",
    "capacity.png",
    "capacity_curves.png",
    "activation.png",
    "optimizer.png",
    "lr.png",
    "batch.png",
    "weight_decay.png",
    "dropout.png",
    "diagnostics.png",
    "cv_comparison.png",
    "paired_diff.png",
    "pr_curves.png",
    "threshold.png",
    "regimes.png",
    "learning_curves.png",
    "test_roc_pr.png",
    "confusion_test.png",
]


def num(x, digits=3):
    """Число с десятичной запятой (ГОСТ), минус как в математике."""
    s = f"{x:.{digits}f}".replace(".", "{,}")
    return s.replace("-", r"\ensuremath{-}", 1) if s.startswith("-") else s


def pm(d, digits=3):
    return f"{num(d['mean'], digits)} $\\pm$ {num(d['std'], digits)}"


def ci(d, digits=3):
    return f"[{num(d['q025'], digits)}; {num(d['q975'], digits)}]"


def sci(x):
    """1e-4 -> 10^{-4}, 3e-4 -> 3\\cdot10^{-4}."""
    if x == 0:
        return "0"
    m, e = f"{x:.0e}".split("e")
    e = int(e)
    if e == 0:
        return m
    if e == 1:
        return str(int(x))
    return f"10^{{{e}}}" if m == "1" else f"{m}\\cdot10^{{{e}}}"


def msci(x):
    return f"${sci(x)}$"


def tt(name):
    return r"\texttt{" + str(name).replace("_", r"\_") + "}"


def hidden(h):
    return (
        " × ".join(str(x) for x in h)
        if len(set(h)) > 1
        else (f"{len(h)} × {h[0]}" if len(h) > 1 else f"1 × {h[0]}")
    )


def values(m):
    """Макросы \\v<Имя> для чисел в тексте."""
    cfg = m["config"]
    sp, tr, fin = cfg["split"], cfg["train"], cfg["finalists"]
    cv, te = m["cv"], m["test"]
    sel = m["selected"]
    other = "wide" if sel == "narrow" else "narrow"
    env = m["environment"]
    v = {
        "Commit": m["commit"],
        "Seed": str(cfg["seed"]),
        "NSamples": str(m["n_samples"]),
        "NPos": str(m["n_pos"]),
        "NNeg": str(m["n_samples"] - m["n_pos"]),
        "PosPct": num(100 * m["n_pos"] / m["n_samples"], 1),
        "NDev": str(m["split"]["n_dev"]),
        "NTest": str(m["split"]["n_test"]),
        "NDevPos": str(m["split"]["n_dev_pos"]),
        "NTestPos": str(m["split"]["n_test_pos"]),
        "NInputs": str(m["n_inputs"]),
        "NFeatRaw": str(m["n_features_raw"]),
        "TestPct": f"{100 * sp['test_size']:.0f}",
        "ValPct": f"{100 * sp['val_size']:.0f}",
        "SensFolds": str(sp["sens_folds"]),
        "CVFolds": str(sp["cv_folds"]),
        "CVRepeats": str(sp["cv_repeats"]),
        "NSplits": str(sp["cv_folds"] * sp["cv_repeats"]),
        "NBoot": str(sp["n_bootstrap"]),
        "NInits": str(fin["n_inits"]),
        "MaxEpochs": str(tr["max_epochs"]),
        "Patience": str(tr["patience"]),
        "CapEpochs": str(cfg["sensitivity"]["capacity_epochs"]),
        "BaseHidden": hidden(tr["hidden"]),
        "BaseLr": sci(tr["lr"]),
        "BaseBatch": str(tr["batch_size"]),
        "BaseWd": sci(tr["weight_decay"]),
        "BaseOpt": OPT[tr["optimizer"]],
        "NarrowArch": hidden(fin["narrow"]),
        "WideArch": hidden(fin["wide"]),
        "NarrowParams": str(m["n_params"]["narrow"]),
        "WideParams": str(m["n_params"]["wide"]),
        "Sel": NAMES[sel],
        "SelArch": hidden(fin[sel]),
        "SelParams": str(m["n_params"][sel]),
        "Other": NAMES[other],
        "Python": env["python"],
        "Cpu": env["cpu"].replace("_", r"\_").replace("(R)", "").replace("(TM)", ""),
        "NCpu": str(env["n_cpu"]),
        "Machine": env["machine"].replace("_", r"\_"),
        "NFitsNet": str(m["n_fits"]["net"]),
        "NFitsBase": str(m["n_fits"]["base"]),
        "Seconds": f"{m['seconds']:.0f}",
        "Minutes": f"{m['seconds'] / 60:.0f}",
        "Sha": r"\nolinkurl{" + m["data_sha256"] + "}",
        "ShiftWPos": str(m["shift_counts"]["W"][1]),
        "ShiftWNeg": str(m["shift_counts"]["W"][0]),
        "ShiftNPos": str(m["shift_counts"]["N"][1]),
        "ShiftNNeg": str(m["shift_counts"]["N"][0]),
        "SeisAPos": str(m["seismic_counts"]["a"][1]),
        "SeisANeg": str(m["seismic_counts"]["a"][0]),
        "SeisBPos": str(m["seismic_counts"]["b"][1]),
        "SeisBNeg": str(m["seismic_counts"]["b"][0]),
    }
    for lib, ver in env["libraries"].items():
        v["Lib" + lib.replace("-", "").capitalize()] = ver
    # повторная проверка и тест по моделям
    for n, mn in MACRO.items():
        for k, mk in METRICS.items():
            v[f"CV{mk}{mn}"] = pm(cv[n][k])
            v[f"CV{mk}{mn}CI"] = ci(cv[n][k])
            v[f"CV{mk}{mn}Mean"] = num(cv[n][k]["mean"])
            v[f"Te{mk}{mn}"] = (
                pm(te[n]["metrics"][k]) if n in NETS else num(te[n]["metrics"][k]["mean"])
            )
            v[f"Te{mk}{mn}Mean"] = num(te[n]["metrics"][k]["mean"])
    for k, mk in METRICS.items():
        v[f"CV{mk}Sel"] = v[f"CV{mk}{MACRO[sel]}"]
        v[f"CV{mk}SelCI"] = v[f"CV{mk}{MACRO[sel]}CI"]
        v[f"CV{mk}SelMean"] = v[f"CV{mk}{MACRO[sel]}Mean"]
        v[f"CV{mk}SelLog"] = v[f"CV{mk}{MACRO[sel + '_log']}"]
        v[f"Te{mk}Sel"] = v[f"Te{mk}{MACRO[sel]}"]
        v[f"Te{mk}SelLog"] = v[f"Te{mk}{MACRO[sel + '_log']}"]
    for k, mk in METRICS.items():
        if k in cv["rule"]:
            v[f"CV{mk}Rule"] = pm(cv["rule"][k])
            v[f"Te{mk}Rule"] = num(te["rule"]["metrics"][k])
    v["CVHgbIter"] = f"{cv['hgb']['n_iter']['mean']:.0f}"
    v["CVLrC"] = num(cv["logreg"]["C"]["mean"], 2)
    v["FprBudget"] = num(cv["logreg"]["fpr_budget"]["mean"])
    v["StopSel"] = f"{cv[sel]['stop_epoch']['mean']:.0f}"
    v["BestSel"] = f"{cv[sel]['best_epoch']['mean']:.0f}"
    v["TeStopSel"] = f"{te[sel]['stop_epoch']['mean']:.0f}"
    v["TeBestSel"] = f"{te[sel]['best_epoch']['mean']:.0f}"
    v["TeBestSelMin"] = f"{min(te[sel]['best_epoch']['values']):.0f}"
    v["TeBestSelMax"] = f"{max(te[sel]['best_epoch']['values']):.0f}"
    # действующая оценка seismic на обучающей части
    r = m["rule_dev"]
    v.update(
        RuleRecDev=num(r["recall"]),
        RulePrecDev=num(r["precision"]),
        RuleFprDev=num(r["fpr"]),
        RuleMissedDev=str(r["missed"]),
        RuleFalseDev=str(r["false_alarms"]),
    )
    rt = te["rule"]["metrics"]
    v.update(RuleTeMissed=str(rt["missed"]), RuleTeFalse=str(rt["false_alarms"]))
    for n in ("logreg", "hgb", sel):
        mn = "Sel" if n == sel else MACRO[n]
        run = te[n]["runs"][0]["metrics"]
        v[f"TeMissed{mn}"] = str(run["missed"])
        v[f"TeFalse{mn}"] = str(run["false_alarms"])
        v[f"TeAlarms{mn}"] = str(run["alarms"])
    # парные разности
    pairs = [
        (f"{sel}-logreg", "SelLr"),
        ("hgb-logreg", "HgbLr"),
        (f"{sel}_log-{sel}", "LogSel"),
        ("wide-narrow", "WideNarrow"),
        ("narrow-logreg", "NarrowLr"),
        ("wide-logreg", "WideLr"),
    ]
    for key, mk in pairs:
        d = m["paired"][key]
        for k, kk in (("pr_auc", "Pr"), ("recall", "Rec"), ("fpr", "Fpr")):
            v[f"D{kk}{mk}"] = num(d[k]["mean"])
            v[f"D{kk}{mk}CI"] = ci(d[k])
            pos = sum(x > 0 for x in d[k]["values"])
            v[f"D{kk}{mk}Pos"] = str(pos)
    # бутстреп теста
    b = m["bootstrap"]
    for n, mn in ((sel, "Sel"), ("logreg", "Lr"), ("hgb", "Hgb")):
        v[f"BootPr{mn}"] = ci(b["models"][n]["pr_auc"])
        v[f"BootRec{mn}"] = ci(b["models"][n]["recall"])
    v["BootDPr"] = num(b["diff_sel_minus_logreg"]["pr_auc"]["mean"])
    v["BootDPrCI"] = ci(b["diff_sel_minus_logreg"]["pr_auc"])
    v["BootDRec"] = num(b["diff_sel_minus_logreg"]["recall"]["mean"])
    v["BootDRecCI"] = ci(b["diff_sel_minus_logreg"]["recall"])
    # синтетика
    s = m["synthetic"]
    v.update(
        SynRtwo=num(s["true"]["r2_test"]),
        SynRmse=num(s["true"]["rmse_test"]),
        SynShufRtwo=num(s["shuffled"]["r2_test"]),
        SynShufDummy=num(s["shuffled"]["r2_dummy"]),
        SynNoise=num(cfg["synthetic"]["noise"], 2),
        SynN=str(cfg["synthetic"]["n"]),
        SynArch=hidden(cfg["synthetic"]["hidden"]),
        SynShufBest=str(s["shuffled"]["best_epoch"]),
    )
    # ёмкость сети
    cap = m["capacity"]
    best = max(cap, key=lambda k: cap[k]["pr_auc_best"]["mean"])
    keys = sorted(cap, key=lambda k: cap[k]["n_params"])
    onset = next(
        (k for k in keys if cap[k]["val_loss_last"]["mean"] > 1.1 * cap[k]["val_loss_min"]["mean"]),
        keys[-1],
    )
    small, large = keys[0], keys[-1]
    v.update(
        CapBest=f"{cap[best]['depth']} × {cap[best]['width']}",
        CapBestParams=str(cap[best]["n_params"]),
        CapBestPr=pm(cap[best]["pr_auc_best"]),
        CapOnset=f"{cap[onset]['depth']} × {cap[onset]['width']}",
        CapOnsetParams=str(cap[onset]["n_params"]),
        CapSmall=f"{cap[small]['depth']} × {cap[small]['width']}",
        CapSmallParams=str(cap[small]["n_params"]),
        CapLarge=f"{cap[large]['depth']} × {cap[large]['width']}",
        CapLargeParams=str(cap[large]["n_params"]),
        CapSmallTrain=num(cap[small]["train_loss_last"]["mean"]),
        CapSmallVal=num(cap[small]["val_loss_last"]["mean"]),
        CapLargeTrain=num(cap[large]["train_loss_last"]["mean"]),
        CapLargeVal=num(cap[large]["val_loss_last"]["mean"]),
        CapLargeValMin=num(cap[large]["val_loss_min"]["mean"]),
        CapLargeBestEp=f"{cap[large]['best_epoch']['mean']:.0f}",
        CapLargePrBest=num(cap[large]["pr_auc_best"]["mean"]),
        CapLargePrLast=num(cap[large]["pr_auc_last"]["mean"]),
        CapSmallPrBest=num(cap[small]["pr_auc_best"]["mean"]),
    )
    # чувствительность
    sens = m["sensitivity"]
    for f, mk in (
        ("activation", "Act"),
        ("lr", "Lrate"),
        ("batch", "Batch"),
        ("wd", "Wd"),
        ("optimizer", "Opt"),
        ("dropout", "Drop"),
    ):
        d = sens[f]
        bk = max(d, key=lambda k: d[k]["pr_auc"]["mean"])
        v[f"S{mk}Best"] = fval(f, bk, cfg)
        v[f"S{mk}BestPr"] = pm(d[bk]["pr_auc"])
        for k, dd in d.items():
            tag = "".join(ch for ch in k if ch.isalnum()).replace("0", "Z").replace("1", "O")
            tag = tag.replace("2", "T").replace("3", "H").replace("5", "F").replace("6", "S")
            tag = tag.replace("4", "R").replace("8", "E")
            v[f"S{mk}{tag}"] = pm(dd["pr_auc"])
            v[f"S{mk}{tag}Stop"] = f"{dd['stop_epoch']['mean']:.0f}"
    # диагностика
    dg = m["diagnostics"]
    v.update(
        DiagDivFirst=num(dg["diverge"]["history"]["train_loss"][0], 0),
        DiagDivLast=num(dg["diverge"]["history"]["val_loss"][-1]),
        DiagUnderLast=num(dg["underfit"]["history"]["val_loss"][-1]),
        DiagUnderFirst=num(dg["underfit"]["history"]["val_loss"][0]),
        DiagNormalBest=num(
            dg["normal"]["best_val_loss"]
            if "best_val_loss" in dg["normal"]
            else min(dg["normal"]["history"]["val_loss"])
        ),
        DiagOverBest=str(dg["overfit"]["best_epoch"]),
        DiagDivPr=num(dg["diverge"]["pr_auc"]),
        DiagUnderPr=num(dg["underfit"]["pr_auc"]),
        DiagOverPr=num(dg["overfit"]["pr_auc"]),
        DiagNormalPr=num(dg["normal"]["pr_auc"]),
    )
    # режимы
    for rg in ("W", "N"):
        R = m["regimes"][rg]
        v[f"Reg{rg}N"] = str(R["n"])
        v[f"Reg{rg}Pos"] = str(R["n_pos"])
        for n, mn in (("logreg", "Lr"), (sel, "Sel"), ("hgb", "Hgb"), ("rule", "Rule")):
            v[f"Reg{rg}Rec{mn}"] = num(R[n]["recall"]["mean"])
            v[f"Reg{rg}Fpr{mn}"] = num(R[n]["fpr"]["mean"])
    return "\n".join(f"\\newcommand{{\\v{k}}}{{{val}}}" for k, val in v.items()) + "\n"


def row(cells):
    return " & ".join(cells) + r" \\ \hline"


def tab_summary(m):
    rows = []
    for n in MODELS:
        t, c = m["test"][n], m["cv"][n]
        if n in NETS:
            s = m["specs"][n]
            cells = [
                NAMES[n],
                f"{hidden(s['hidden'])}, ReLU",
                str(m["n_params"][n]),
                OPT[s["optimizer"]],
                msci(s["lr"]),
                str(s["batch_size"]),
                msci(s["weight_decay"]),
                f"{t['stop_epoch']['mean']:.0f} ({t['best_epoch']['mean']:.0f})",
                num(t["seconds"]["mean"], 1),
            ]
        else:
            if n == "logreg":
                note = f"$C$ по CV ({num(c['C']['mean'], 2)})"
            elif n == "hgb":
                note = f"{c['n_iter']['mean']:.0f} деревьев"
            else:
                note = "константа"
            cells = [
                NAMES[n],
                note,
                "---",
                "---",
                "---",
                "---",
                "---",
                "---",
                num(t["seconds"]["mean"], 1),
            ]
        cells += [
            pm(c["pr_auc"]),
            pm(t["metrics"]["pr_auc"]) if n in NETS else num(t["metrics"]["pr_auc"]["mean"]),
            num(t["metrics"]["recall"]["mean"]),
            num(t["metrics"]["fpr"]["mean"]),
        ]
        rows.append(row(cells))
    return "\n".join(rows) + "\n"


def tab_cv(m):
    rows = []
    for n in [*MODELS, "rule"]:
        c = m["cv"][n]
        cells = [NAMES[n]] + [pm(c[k]) if k in c else "---" for k in METRICS]
        rows.append(row(cells))
    return "\n".join(rows) + "\n"


def tab_test(m):
    rows = []
    for n in [*MODELS, "rule"]:
        t = m["test"][n]["metrics"]
        if n == "rule":
            cells = [NAMES[n]] + [
                num(t[k]) if k != "pr_auc" and k != "roc_auc" else "---" for k in METRICS
            ]
        elif n in NETS:
            cells = [NAMES[n]] + [pm(t[k]) for k in METRICS]
        else:
            cells = [NAMES[n]] + [num(t[k]["mean"]) for k in METRICS]
        rows.append(row(cells))
    return "\n".join(rows) + "\n"


def tab_capacity(m):
    rows = []
    for k, c in sorted(m["capacity"].items(), key=lambda kv: (kv[1]["depth"], kv[1]["width"])):
        rows.append(
            row(
                [
                    str(c["depth"]),
                    str(c["width"]),
                    str(c["n_params"]),
                    num(c["train_loss_last"]["mean"]),
                    num(c["val_loss_min"]["mean"]),
                    num(c["val_loss_last"]["mean"]),
                    f"{c['best_epoch']['mean']:.0f}",
                    pm(c["pr_auc_best"]),
                    num(c["pr_auc_last"]["mean"]),
                ]
            )
        )
    return "\n".join(rows) + "\n"


FACTOR_NAMES = {
    "activation": "активация",
    "optimizer": "оптимизатор",
    "lr": "скорость обучения",
    "batch": "размер мини-батча",
    "wd": "weight decay",
    "dropout": "dropout",
}


def fval(f, k, cfg):
    if f == "optimizer":
        lr = {o: lr for o, lr in cfg["sensitivity"]["optimizers"]}[k]
        return f"{OPT[k]}, $\\eta = {sci(lr)}$"
    if f == "batch":
        return "весь набор" if k == "0" else k
    if f in ("lr", "wd"):
        return msci(float(k))
    if f == "dropout":
        return num(float(k), 1)
    return k


def tab_sens(m):
    rows = []
    for f, d in m["sensitivity"].items():
        first = True
        for k, dd in d.items():
            rows.append(
                row(
                    [
                        FACTOR_NAMES[f] if first else "",
                        fval(f, k, m["config"]),
                        pm(dd["pr_auc"]),
                        pm(dd["recall"]),
                        num(dd["best_val_loss"]["mean"]),
                        f"{dd['stop_epoch']['mean']:.0f}",
                        num(dd["seconds"]["mean"], 1),
                    ]
                )
            )
            first = False
    return "\n".join(rows) + "\n"


def tab_paired(m):
    sel = m["selected"]
    pairs = [
        (f"{sel}-logreg", f"{NAMES[sel]} $-$ лог. регрессия"),
        ("narrow-logreg", "MLP узкая $-$ лог. регрессия"),
        ("wide-logreg", "MLP широкая $-$ лог. регрессия"),
        ("hgb-logreg", "бустинг $-$ лог. регрессия"),
        ("wide-narrow", "широкая $-$ узкая"),
        (f"{sel}_log-{sel}", f"{NAMES[sel]}: $\\log E$ $-$ $E$"),
    ]
    rows = []
    n = len(next(iter(m["paired"].values()))["pr_auc"]["values"])
    for key, lab in pairs:
        d = m["paired"][key]
        rows.append(
            row(
                [
                    lab,
                    f"{num(d['pr_auc']['mean'])} {ci(d['pr_auc'])}",
                    f"{sum(x > 0 for x in d['pr_auc']['values'])}/{n}",
                    f"{num(d['recall']['mean'])} {ci(d['recall'])}",
                    f"{num(d['fpr']['mean'])} {ci(d['fpr'])}",
                ]
            )
        )
    return "\n".join(rows) + "\n"


def tab_regime(m):
    sel = m["selected"]
    rows = []
    for rg, lab in (("W", "добычная (W)"), ("N", "подготовительная (N)")):
        R = m["regimes"][rg]
        cells = [lab, f"{R['n']} / {R['n_pos']}"]
        for n in ("rule", "logreg", "hgb", sel):
            cells.append(f"{num(R[n]['recall']['mean'], 2)} / {num(R[n]['fpr']['mean'], 2)}")
        rows.append(row(cells))
    return "\n".join(rows) + "\n"


def tab_boot(m):
    sel = m["selected"]
    rows = []
    for n in ("logreg", "hgb", sel):
        b = m["bootstrap"]["models"][n]
        r0 = m["test"][n]["runs"][0]["metrics"]
        rows.append(
            row([NAMES[n], num(r0["pr_auc"]), ci(b["pr_auc"]), num(r0["recall"]), ci(b["recall"])])
        )
    return "\n".join(rows) + "\n"


def write_generated(metrics_path, report_dir):
    m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    rep = Path(report_dir)
    gen = rep / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    files = {
        "values.tex": values(m),
        "tab_summary.tex": tab_summary(m),
        "tab_cv.tex": tab_cv(m),
        "tab_test.tex": tab_test(m),
        "tab_capacity.tex": tab_capacity(m),
        "tab_sens.tex": tab_sens(m),
        "tab_paired.tex": tab_paired(m),
        "tab_regime.tex": tab_regime(m),
        "tab_boot.tex": tab_boot(m),
    }
    for name, text in files.items():
        (gen / name).write_text(text, encoding="utf-8")
    figs = rep / "figures"
    figs.mkdir(exist_ok=True)
    for f in FIGURES:
        shutil.copy(Path(metrics_path).parent / f, figs / f)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="data/processed/metrics.json")
    ap.add_argument("--tex", default="report/report.tex")
    args = ap.parse_args(argv)
    tex = Path(args.tex)
    write_generated(args.metrics, tex.parent)
    from time import perf_counter

    from seismic_hazard.timing import write_elapsed

    start_extra = perf_counter()
    from seismic_hazard.supplement import generate

    generate()
    from seismic_hazard.limits_report import generate as generate_limits

    generate_limits()
    from seismic_hazard.decision_report import generate as generate_decision

    generate_decision()
    write_elapsed(perf_counter() - start_extra)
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

"""Сборка отчёта: uv run python -m grid_stability.report

Читает только сохранённый data/processed/metrics.json и рисунки, пишет числа и таблицы для
LaTeX в report/generated/, копирует рисунки в report/figures/ и собирает report/report.pdf
командой latexmk (XeLaTeX). Папка report/ после этого собирается и отдельно (Overleaf).
Чисел, набранных вручную, в report.tex нет: все они приходят из generated/*.tex.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

UNITS_TEX = {"с": "с", "с^-1": "с$^{-1}$", "с^-2": "с$^{-2}$"}
FIGURES = [
    "pca_spectrum.png",
    "loadings.png",
    "fa_loglik.png",
    "cluster_selection.png",
    "dendrogram.png",
    "kdistance.png",
    "clusters_plane.png",
    "stab_plane.png",
    "stab_plane_center.png",
    "variant_loadings.png",
    "stab_projection.png",
    "tsne.png",
]
ALG = {"KMeans": "KMeans", "Agglomerative (Ward)": "Ward", "DBSCAN": "DBSCAN"}


def num(x, digits=3):
    """Число с десятичной запятой (ГОСТ), минус как в математике."""
    if x is None:
        return "---"
    s = f"{x:.{digits}f}".replace(".", "{,}")
    return s.replace("-", r"\ensuremath{-}", 1) if s.startswith("-") else s


def pct(x, digits=1):
    return num(100 * x, digits)


def pm(values, digits=2):
    a = np.asarray(values, dtype=float)
    return f"{num(a.mean(), digits)} $\\pm$ {num(a.std(), digits)}"


def tt(name):
    return r"\texttt{" + str(name).replace("_", r"\_") + "}"


def values(m):
    """Макросы \\v<Имя> для чисел в тексте."""
    a, pc, ps = m["audit"], m["pca"]["center"], m["pca"]["standard"]
    fa, cl = m["fa"], m["clustering"]
    sel, fin, db = cl["selection"], cl["final"], cl["dbscan"]
    cfg, env, sub = m["config"], m["environment"], m["subsamples"]
    km, ag, ds = fin["KMeans"], fin["Agglomerative (Ward)"], fin["DBSCAN"]
    corr = a["stab_corr_train"]
    tau_g = [abs(corr[f]) for f in corr if f[0] in "tg"]
    pw = [abs(corr[f]) for f in corr if f[0] == "p"]
    ari = lambda alg: [
        np.mean(sel[alg][str(k)]["stability_ari"]) for k in cfg["clustering"]["k_range"]
    ]
    sil = lambda alg: [sel[alg][str(k)]["silhouette"] for k in cfg["clustering"]["k_range"]]
    fa_test = [fa["factors"][k]["loglik_test"] for k in fa["factors"]]
    nv = np.array([fa["factors"][k]["noise_variance"] for k in fa["factors"]])
    rc, rs = pc["reconstruction"]["test"], ps["reconstruction"]["test"]
    r = cl["n_components"]
    sc = cl["scaling"]
    cen = np.array(sc["centroids_k2"]["center"])
    jdiff = int(np.argmax(np.abs(cen[0] - cen[1])))
    ho = cl["holdout"]
    shares_ds = ds["stable_share"]
    v = {
        "Commit": m["commit"],
        "Sha": r"\nolinkurl{" + m["data_sha256"] + "}",
        "Seed": str(cfg["seed"]),
        "NRuns": str(cfg["n_runs"]),
        "NSamples": str(m["n_samples"]),
        "NFeatures": str(m["n_features"]),
        "NTrain": str(m["split"]["n_train"]),
        "NTest": str(m["split"]["n_test"]),
        "TestPct": f"{100 * cfg['split']['test_size']:.0f}",
        "NPca": str(sub["pca_rows"]),
        "NFa": str(sub["fa_rows"]),
        "NCl": str(sub["cluster_rows"]),
        "NTsne": str(sub["tsne_rows"]),
        "NTestCl": str(sub["test_cluster_rows"]),
        "NBoot": str(cfg["pca"]["n_bootstrap"]),
        "NPerm": str(cfg["pca"]["n_permutations"]),
        "Perplexity": str(cfg["tsne"]["perplexity"]),
        "StabFrac": f"{100 * cfg['clustering']['stability_fraction']:.0f}",
        "NInit": str(cfg["clustering"]["kmeans_n_init"]),
        "NEps": str(cfg["clustering"]["n_eps"]),
        "NDendro": str(cfg["clustering"]["dendrogram_objects"]),
        "R": str(r),
        "NStable": str(a["label_counts"]["stable"]),
        "NUnstable": str(a["label_counts"]["unstable"]),
        "StablePct": pct(a["label_counts"]["stable"] / m["n_samples"]),
        "PoneRes": f"{a['p1_residual']:.1e}".replace(".", "{,}").replace("e-", r"\cdot 10^{-")
        + "}",
        "NDup": str(a["n_duplicates"]),
        "CorrTauGMin": num(min(tau_g), 2),
        "CorrTauGMax": num(max(tau_g), 2),
        "CorrPMax": num(max(pw), 2),
        "CenterFourPct": pct(sum(pc["explained_variance_ratio"][:4])),
        "CenterOnePct": pct(pc["explained_variance_ratio"][0]),
        "CenterFivePct": pct(pc["explained_variance_ratio"][4]),
        "StdOnePct": pct(ps["explained_variance_ratio"][0]),
        "StdLastPct": pct(ps["explained_variance_ratio"][-1]),
        "StdPermHiPct": pct(ps["permutation_ratio_hi"][0]),
        "StdPermLoLastPct": pct(ps["permutation_ratio_lo"][-1]),
        "StdCumFourPct": pct(sum(ps["explained_variance_ratio"][:4])),
        "StdCumEightPct": pct(sum(ps["explained_variance_ratio"][:8])),
        "UniformPct": pct(1 / m["n_features"]),
        "CosStdMean": num(ps["bootstrap_pc1_abs_cos"]["mean"], 2),
        "CosStdMin": num(ps["bootstrap_pc1_abs_cos"]["min"], 2),
        "CosCenMean": num(pc["bootstrap_pc1_abs_cos"]["mean"], 2),
        "CosCenMin": num(pc["bootstrap_pc1_abs_cos"]["min"], 2),
        "RecCenFour": num(rc[3]),
        "RecCenOne": num(rc[0]),
        "RecStdOne": num(rs[0]),
        "RecStdFour": num(rs[3]),
        "RecStdEight": num(rs[7]),
        "RecGap": num(
            max(
                abs(x - y)
                for x, y in zip(ps["reconstruction"]["test"], ps["reconstruction"]["train"])
            )
        ),
        "RTwoCenFour": num(pc["stab_r2_test"][3]),
        "RTwoStdFour": num(ps["stab_r2_test"][3]),
        "RTwoAll": num(ps["stab_r2_test"][-1]),
        "RTwoStdTwo": num(ps["stab_r2_test"][1]),
        "MaxCorrStd": num(max(abs(c) for c in ps["stab_corr_train"]), 2),
        "MaxCorrCen": num(max(abs(c) for c in pc["stab_corr_train"]), 2),
        "MaxCorrStdJ": str(1 + int(np.argmax(np.abs(ps["stab_corr_train"])))),
        "MaxCorrCenJ": str(1 + int(np.argmax(np.abs(pc["stab_corr_train"])))),
        "FaDiagTest": num(fa["diagonal"]["test"]),
        "FaDiagTrain": num(fa["diagonal"]["train"]),
        "FaBestTest": num(max(fa_test)),
        "FaNoiseMin": num(nv.min(), 2),
        "FaNoiseMax": num(nv.max(), 2),
        "KmK": str(km["k"]),
        "AgK": str(ag["k"]),
        "KmSil": num(km["silhouette"]),
        "AgSil": num(ag["silhouette"]),
        "KmSilMin": num(min(sil("kmeans"))),
        "KmSilMax": num(max(sil("kmeans"))),
        "AgSilMin": num(min(sil("agglomerative"))),
        "AgSilMax": num(max(sil("agglomerative"))),
        "KmAriMin": num(min(ari("kmeans")), 2),
        "KmAriMax": num(max(ari("kmeans")), 2),
        "AgAriMin": num(min(ari("agglomerative")), 2),
        "AgAriMax": num(max(ari("agglomerative")), 2),
        "KmAriStabf": num(km["ari_stabf"]),
        "AgAriStabf": num(ag["ari_stabf"]),
        "DsAriStabf": num(ds["ari_stabf"]),
        "KmStableMin": pct(min(km["stable_share"].values())),
        "KmStableMax": pct(max(km["stable_share"].values())),
        "MinSamples": str(db["min_samples"]),
        "Eps": num(db["eps"], 2),
        "EpsLo": num(db["scan"]["eps"][0], 2),
        "EpsHi": num(db["scan"]["eps"][-1], 2),
        "DsClusters": str(ds["n_clusters"]),
        "DsNoisePct": pct(ds["noise_fraction"]),
        "DsMaxClusters": str(max(db["scan"]["n_clusters"])),
        "DsNoiseLoPct": pct(db["scan"]["noise_fraction"][0]),
        "DsNoiseStablePct": pct(shares_ds.get("-1", float("nan"))),
        "DsCoreStablePct": pct(shares_ds.get("0", float("nan"))),
        "DimTwoK": str(cl["by_dim"]["2"]["kmeans_k"]),
        "DimTwoSil": num(cl["by_dim"]["2"]["kmeans_silhouette"]),
        "DimEightK": str(cl["by_dim"]["8"]["kmeans_k"]),
        "DimEightSil": num(cl["by_dim"]["8"]["kmeans_silhouette"]),
        "ScaleAri": num(sc["ari_between_k2"]),
        "ScaleCenK": str(sc["center"]["kmeans_k"]),
        "ScaleCenSil": num(sc["center"]["kmeans_silhouette"]),
        "ScaleCenFeat": tt(m["features"][jdiff]),
        "ScaleCenUnit": UNITS_TEX[a["features"][m["features"][jdiff]]["unit"]],
        "ScaleCenA": num(cen[:, jdiff].min(), 2),
        "ScaleCenB": num(cen[:, jdiff].max(), 2),
        "HoSil": num(ho["kmeans_test_silhouette"]),
        "Python": env["python"],
        "Machine": env["machine"].replace("_", r"\_"),
        "Platform": env["platform"].replace("_", r"\_"),
        "Seconds": f"{m['seconds']:.0f}",
    }
    for lib, ver in env["libraries"].items():
        v["Lib" + lib.replace("-", "").capitalize()] = ver
    return "\n".join(f"\\newcommand{{\\v{k}}}{{{val}}}" for k, val in v.items()) + "\n"


def tab_audit(m):
    a = m["audit"]
    rows = []
    for f, d in a["features"].items():
        corr = a["stab_corr_train"].get(f)
        rng = "---" if d["range"] is None else f"[{num(d['range'][0], 2)}; {num(d['range'][1], 2)}]"
        cells = [
            tt(f),
            UNITS_TEX[d["unit"]],
            rng,
            num(d["min"]),
            num(d["max"]),
            num(d["mean"]),
            num(d["std"]),
            "---" if d["n_out_of_range"] is None else str(d["n_out_of_range"]),
            str(d["n_abs_z_gt_3"]),
            "---" if corr is None else num(corr, 2),
        ]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_pca(m):
    pc, ps = m["pca"]["center"], m["pca"]["standard"]
    rows = []
    cc = np.cumsum(pc["explained_variance_ratio"])
    cs = np.cumsum(ps["explained_variance_ratio"])
    for j in range(len(cc)):
        cells = [
            str(j + 1),
            pct(pc["explained_variance_ratio"][j]),
            pct(cc[j]),
            num(pc["reconstruction"]["test"][j]),
            pct(ps["explained_variance_ratio"][j]),
            f"[{pct(ps['permutation_ratio_lo'][j])}; {pct(ps['permutation_ratio_hi'][j])}]",
            pct(cs[j]),
            num(ps["reconstruction"]["test"][j]),
        ]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_fa(m):
    fa = m["fa"]
    rows = [
        (
            f"0 (независимые признаки) & {num(fa['diagonal']['train'])} & "
            f"{num(fa['diagonal']['test'])} & --- & --- \\\\ \\hline"
        )
    ]
    for k, d in fa["factors"].items():
        rows.append(
            f"{k} & {num(d['loglik_train'])} & {num(d['loglik_test'])} & "
            f"{num(d['ppca_loglik_test'])} & {num(np.mean(d['noise_variance']), 2)} \\\\ \\hline"
        )
    return "\n".join(rows) + "\n"


def tab_noise(m):
    fa = m["fa"]["factors"]
    ks = list(fa)
    rows = []
    for i, f in enumerate(m["features"]):
        cells = [tt(f)] + [num(fa[k]["noise_variance"][i], 3) for k in ks]
        cells += [num(fa[k]["communality"][i], 3) for k in ks]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_selection(m):
    sel = m["clustering"]["selection"]
    rows = []
    for k in m["config"]["clustering"]["k_range"]:
        a, b = sel["kmeans"][str(k)], sel["agglomerative"][str(k)]
        cells = [
            str(k),
            num(a["silhouette"]),
            num(a["davies_bouldin"], 2),
            pm(a["stability_ari"]),
            num(b["silhouette"]),
            num(b["davies_bouldin"], 2),
            pm(b["stability_ari"]),
        ]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_final(m):
    rows = []
    for name, d in m["clustering"]["final"].items():
        if name == "DBSCAN":
            par = f"eps = {num(d['eps'], 2)}, min\\_samples = {d['min_samples']}"
        else:
            par = f"$K$ = {d['k']}"
        shares = ", ".join(
            ("шум" if c == "-1" else c) + ": " + pct(s, 0) for c, s in d["stable_share"].items()
        )
        cells = [
            ALG[name],
            par,
            str(d["n_clusters"]),
            ", ".join(map(str, d["sizes"])),
            pct(d["noise_fraction"]),
            num(d["silhouette"]),
            num(d["davies_bouldin"], 2),
            num(d["ari_stabf"]),
            shares,
        ]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_dims(m):
    rows = []
    for r, d in m["clustering"]["by_dim"].items():
        cells = [
            r,
            str(d["kmeans_k"]),
            num(d["kmeans_silhouette"]),
            str(d["dbscan_min_samples"]),
            num(d["dbscan_eps"], 2),
            str(d["dbscan_n_clusters"]),
            pct(d["dbscan_noise"]),
            num(d["dbscan_silhouette"]),
        ]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_scaling(m):
    c = m["clustering"]["scaling"]["centroids_k2"]
    a = m["audit"]["features"]
    rows = []
    for i, f in enumerate(m["features"]):
        cells = [tt(f), UNITS_TEX[a[f]["unit"]]]
        cells += [num(c["center"][g][i], 2) for g in (0, 1)]
        cells += [num(c["standard"][g][i], 2) for g in (0, 1)]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def tab_holdout(m):
    ho = m["clustering"]["holdout"]
    sh_tr = m["clustering"]["final"]["KMeans"]["stable_share"]
    rows = []
    for c, (a, b) in enumerate(zip(ho["kmeans_train_shares"], ho["kmeans_test_shares"])):
        cells = [
            str(c),
            str(a),
            str(b),
            pct(sh_tr[str(c)]),
            pct(ho["kmeans_test_stable_share"][str(c)]),
        ]
        rows.append(" & ".join(cells) + r" \\ \hline")
    return "\n".join(rows) + "\n"


def write_generated(metrics_path, gen_dir):
    m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    gen = Path(gen_dir)
    gen.mkdir(parents=True, exist_ok=True)
    files = {
        "values.tex": values(m),
        "tab_audit.tex": tab_audit(m),
        "tab_pca.tex": tab_pca(m),
        "tab_fa.tex": tab_fa(m),
        "tab_noise.tex": tab_noise(m),
        "tab_selection.tex": tab_selection(m),
        "tab_final.tex": tab_final(m),
        "tab_dims.tex": tab_dims(m),
        "tab_scaling.tex": tab_scaling(m),
        "tab_holdout.tex": tab_holdout(m),
    }
    for name, text in files.items():
        (gen / name).write_text(text, encoding="utf-8")
    return files


def copy_figures(src_dir, dst_dir):
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        shutil.copy(Path(src_dir) / name, dst / name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="data/processed/metrics.json")
    ap.add_argument("--tex", default="report/report.tex")
    args = ap.parse_args(argv)
    tex = Path(args.tex)
    write_generated(args.metrics, tex.parent / "generated")
    copy_figures(Path(args.metrics).parent, tex.parent / "figures")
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

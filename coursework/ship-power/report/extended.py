"""Таблицы и рисунки расширенного исследования."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).parent
out = root / "generated"


def read(name):
    return pd.read_csv(root.parent / "data" / "processed" / "full" / f"{name}.csv")


def fmt(x):
    return f"{x:.2f}".replace(".", ",")


values = []


def val(k, x):
    values.append(r"\newcommand{" + chr(92) + k + "}{" + fmt(x) + "}")


def table(n, rows):
    (out / (n + ".tex")).write_text(
        "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    )


scores = read("benchmarks")
b = scores.set_index(["model", "search", "target"])
names = {
    "ridge": "Ridge",
    "elastic": "ElasticNet",
    "rf": "Случайный лес",
    "extra": "ExtraTrees",
    "hgb": "HistGradientBoosting",
    "cat": "CatBoost",
    "xgb": "XGBoost",
    "mlp": "Перцептрон",
}
rows = []
for k, label in names.items():
    for method in ["TPE", "random", "grid"] if k == "xgb" else ["TPE"]:
        p = b.loc[k, method, "power"]
        rows.append(
            [
                label,
                {"TPE": "TPE", "random": "случайный", "grid": "сетка"}[method],
                fmt(p.rmse),
                fmt(p.mae),
                fmt(b.loc[k, method, "fuel"].rmse),
            ]
        )
table("methods", rows)
val("ElasticErr", b.loc["elastic", "TPE", "power"].rmse)
val("ElasticFuel", b.loc["elastic", "TPE", "fuel"].rmse)
val("InletBest", b.loc["ridge", "TPE", "fuel"].rmse)
val(
    "Xrange",
    scores.query("target=='power' and model=='xgb'").rmse.max()
    - scores.query("target=='power' and model=='xgb'").rmse.min(),
)
a = read("availability").query("method=='selected'").set_index("threshold")
val("GateKeep", a.loc[-1, "coverage"])
val("GateBase", a.loc[0, "rmse"])
val("GateErr", a.loc[-1, "rmse"])
net = read("networks").set_index(["target", "method"])
mix = read("last_scores").set_index(["target", "method"])


def row(s, k, title):
    r = s.loc["power", k]
    return [title, fmt(r.rmse), fmt(r.mae), fmt(s.loc[("fuel", k), "rmse"])]


table(
    "nets",
    [
        row(net, k, label)
        for k, label in [
            ("ridge_week", "Ridge, неделя"),
            ("ridge_hour", "Ridge, час"),
            ("static", "Статическая сеть"),
            ("esn", "Сеть с эхо-состоянием"),
            ("blend", "Ансамбль трёх моделей"),
        ]
    ],
)
table(
    "ensembles",
    [
        row(mix, k, label) + [int(mix.loc[("power", k), "episodes60"])]
        for k, label in [
            ("mean60", "Среднее"),
            ("median_60", "Медиана"),
            ("huber_60", "Оценка Хьюбера"),
            ("kalman_0.001", "Фильтр Калмана"),
            ("delta_100", "Прогноз приращения"),
            ("equal", "Равные веса"),
            ("adaptive_10080", "Адаптивные веса"),
            ("control", "Заданные параметры"),
            ("regimes_smooth", "Подбор окна и порога"),
            ("optimized", "Выбор комбинации"),
            ("chosen", "Выбор модели"),
        ]
    ],
)
for tag, key in [("Week", "ridge_week"), ("Hour", "ridge_hour"), ("Net", "blend")]:
    val("Err" + tag, net.loc[("power", key), "rmse"])
pair = read("last_pairs").query("target=='power' and reference=='optimized'").iloc[0]
val("SelectLo", pair.lo)
val("SelectHi", pair.hi)
val("ChosenErr", mix.loc[("power", "chosen"), "rmse"])
v = read("intervals").query("target=='power'")
table(
    "intervals",
    [
        [
            int(r.level * 100),
            "По режиму" if r.conditional else "Общий",
            fmt(r.coverage),
            fmt(r.width),
            fmt(r.interval_score),
        ]
        for r in v.itertuples()
    ],
)
val("CoverGlobal", v.query("conditional and level==0.9").coverage.item())
w = read("coverage").query("target=='power' and level==0.9 and conditional").set_index("week")
val("CoverBad", w.loc[47, "coverage"])
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
)
fig, ax = plt.subplots(figsize=(7, 2.4))
idx = np.arange(14, 53)
y = w.coverage.reindex(idx)
ax.bar(idx, y, color=np.where(w.n.reindex(idx) < 1000, "#c58737", "#146375"))
ax.axhline(90, color="#96223e", ls="--", lw=1.5)
ax.set(xlabel="Неделя года", ylabel="Покрытие, %", ylim=(0, 102), xlim=(13, 53))
fig.savefig(out / "bands.pdf", bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
fig, ax = plt.subplots(figsize=(7, 2.7))
for k, lab, c in [
    ("ridge", "Ridge, логарифмы", "#96223e"),
    ("elastic", "ElasticNet", "#146375"),
    ("rf", "Случайный лес", "#c58737"),
    ("cat", "CatBoost", "#677180"),
]:
    q = read("outer_" + k).query("target=='power' and search=='TPE'")
    ax.plot(range(3), q.rmse, ".-", color=c, label=lab, markersize=9)
ax.set_xticks(range(3), ["Недели 14–26", "Недели 27–39", "С недели 40"])
ax.set(ylabel="RMSE, кВт", xlim=(-0.2, 2.2))
ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
fig.savefig(out / "blocks.pdf", bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
ab = read("ablation").set_index("model")
table(
    "ablation",
    [
        [
            name,
            fmt(ab.loc[k, "rmse"]),
            fmt(ab.loc[k, "mae"]),
            fmt(ab.loc[k, "bias"]),
            int(ab.loc[k, "wins"]) if k != "speed" else "---",
        ]
        for k, name in [
            ("speed", "Скорость"),
            ("wind", "Скорость и ветер"),
            ("waves", "Скорость и волны"),
            ("both", "Все слагаемые"),
        ]
    ],
)
val("WeatherGain", -ab.loc["both", "delta"])
val("AblLo", ab.loc["both", "lo"])
val("AblHi", ab.loc["both", "hi"])
ex = read("exponent").iloc[0]
val("PooledN", ex.pooled)
val("WithinN", ex["within"])
(out / "extended.tex").write_text("\n".join(values) + "\n")

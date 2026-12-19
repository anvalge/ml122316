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

common = read("common_power").set_index("model")
labels = {
    "NNLS": "МНК, веса $\\geq 0$",
    "OLS0": "МНК без константы",
    "OLS": "МНК с константой",
    "RF": "Случайный лес",
    "HistGB": "Гист. бустинг",
}
table(
    "common",
    [
        [labels.get(k, k), fmt(r.rmse), fmt(r.mae), fmt(r.bias)]
        for k, r in common.iterrows()
        if k not in ("paired", "draft")
    ],
)
for name, k, col in [
    ("MatchRidge", "Ridge", "rmse"),
    ("MatchLo", "Ridge", "lo"),
    ("MatchHi", "Ridge", "hi"),
    ("LagBase", "paired", "rmse"),
    ("LagRMSE", "draft", "rmse"),
    ("LagBias", "draft", "bias"),
    ("LagLo", "draft", "lo"),
    ("LagHi", "draft", "hi"),
]:
    val(name, common.loc[k, col])
reg = read("regimes")
period = reg.query("group=='period'").set_index("level").join(read("shift").set_index("end"))
table(
    "shift",
    [
        [label, fmt(r.train_bias), fmt(r.mapped_bias), fmt(r.bias), fmt(r.adj_bias)]
        for label, (_, r) in zip(["14--26", "27--39", "40--52"], period.iterrows(), strict=True)
    ],
)
for name, level in (("Light", 0), ("Heavy", 2)):
    val(name + "Bias", reg.query("group=='draft' and level==@level").bias.iloc[0])


def digits(x, n):
    return f"{x:.{n}f}".replace(".", ",")


dims = read("dimensionless")
for i, k in enumerate(["Low", "Ref", "High"]):
    for col in ["min", "max"]:
        val("Re" + k + col, dims.iloc[i][col] / 1e8)
for col in ["lo", "hi"]:
    values.append(r"\newcommand{\Fr" + col + "}{" + digits(dims.iloc[1][col], 3) + "}")
fr = reg.query("group=='Fr'")
table(
    "fr",
    [
        [label, int(r.n), fmt(r.bias), fmt(r.rmse)]
        for label, (_, r) in zip(
            [
                r"$Fr\leq 0{,}11$",
                r"$0{,}11<Fr\leq 0{,}13$",
                r"$0{,}13<Fr\leq 0{,}15$",
                r"$Fr>0{,}15$",
            ],
            fr.iterrows(),
            strict=True,
        )
    ],
)
link = read("linked").set_index(["hour", "method"])
ci = read("linked_ci").set_index("hour")
table(
    "linkcorr",
    [
        [
            h,
            *[
                v
                for k in ("all", "positive")
                for v in (int(link.loc[(h, k), "n"]), digits(link.loc[(h, k), "corr"], 3))
            ],
        ]
        for h in ci.index
    ],
)
table(
    "linkfuel",
    [
        [
            h,
            int(link.loc[(h, "weather"), "n"]),
            *[fmt(link.loc[(h, k), "wape"]) for k in ("weather", "power", "combined")],
            r"$[" + fmt(r.lo) + r";\, " + fmt(r.hi) + r"]$",
        ]
        for h, r in ci.iterrows()
    ],
)
val("ViaPower", link.loc[(12, "power"), "wape"])
val("PairedFuel", link.loc[(12, "weather"), "wape"])
fig, axes = plt.subplots(1, 2, figsize=(8, 2.85), layout="constrained")
b = read("linked_12")
b = b[b["count"] >= 1380]
for good, sub in b.groupby("positive"):
    axes[0].scatter(
        sub.measured / 1000, sub.logfuel, s=10, color="#216a87" if good else "#ab3531", alpha=0.7
    )
axes[0].set(xlabel="Средняя мощность на валу, МВт", ylabel="Расход по журналу")
p = pd.read_parquet(root.parent / "data/processed/full/matched.parquet")
p["error"] = p.NNLS - p.actual
g = p.groupby(pd.Grouper(freq="D")).agg({"lag": "mean", "error": "mean", "actual": "count"})
g = g[g.actual >= 360]
axes[1].scatter(g.lag, g.error, s=12, alpha=0.6, color="#216a87")
axes[1].axhline(0, color="0.35", lw=0.8)
axes[1].set(xlabel="Осадка за три дня до оценки, м", ylabel="Средняя ошибка, кВт")
for ax in axes:
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
fig.savefig(out / "links.pdf")
plt.close(fig)

trial = read("trial_scores").set_index(["mode", "method", "end"])
check = read("trial_sensitivity").set_index(["scope", "sample", "method"])


def metrics_for(keys, method="blocks"):
    return [
        [label, *[fmt(trial.loc[(method, k, 0), col]) for col in ("rmse", "mae", "bias")]]
        for k, label in keys
    ]


table(
    "loss",
    metrics_for(
        [
            ("plain", "Исходная модель"),
            ("mean", "Штраф за смещение"),
            ("week", "Штраф по неделям"),
            ("robust", "Перевзвешивание недель"),
            ("w_ittc", "Трение и число Фруда"),
            ("wref_ml", "Бустинг для поправки"),
            ("j_depth", "Осадка"),
            ("j_mass", "Водоизмещение"),
            ("j_trim", "Дифферент"),
            ("j_joint", "Все три показателя"),
        ]
    ),
)
table(
    "blends",
    metrics_for(
        [
            ("plain", "Исходная модель"),
            ("w_blend", "Проектная осадка"),
            ("w_tank_only", "Только бассейн"),
            ("w_strict", "В пределах испытаний"),
            ("j_blend", "Осадка из журнала"),
        ]
    ),
)
for code, key in [("Weather", "w"), ("Loaded", "j")]:
    for suf, col in [
        ("Lo", "lo"),
        ("Hi", "hi"),
        ("Error", "rmse"),
        ("Bias", "bias"),
        ("Weekly", "weekly_abs_bias"),
    ]:
        val("Mix" + code + suf, trial.loc[("blocks", key + "_blend", 0), col])
    val(
        "Share" + code,
        100 * check.loc[(key, "inside", "blend"), "n"] / check.loc[(key, "steady", "blend"), "n"],
    )
    for suf, col in [("RM", "rmse"), ("Bias", "bias")]:
        val("Frozen" + code + suf, trial.loc[("frozen", key + "_blend", 0), col])
val("OldWeekly", trial.loc[("blocks", "plain", 0), "weekly_abs_bias"])
val("OldFrozenBias", trial.loc[("frozen", "plain", 0), "bias"])
val("AllMix", check.loc[("w", "measured", "blend"), "rmse"])
val("LagSeven", check.loc[("j", "steady", "lag7"), "rmse"])
val("PixelA", check.loc[("w", "steady", "pixel3"), "rmse"])
val("PixelB", check.loc[("w", "steady", "pixel-3"), "rmse"])
val("StrictHigh", trial.loc[("blocks", "w_strict", 0), "hi"])
fig, ax = plt.subplots(figsize=(7.6, 2.4), layout="constrained")
positions = np.arange(3)
for i, (k, name, c) in enumerate(
    [
        ("plain", "Исходная", "#74787f"),
        ("w_blend", "Проектная осадка", "#226786"),
        ("j_blend", "Журнальная осадка", "#aa3233"),
    ]
):
    ys = [trial.loc[("blocks", k, n), "bias"] for n in (13, 26, 39)]
    bars = ax.bar(positions + 0.23 * (i - 1), ys, width=0.22, color=c, label=name)
    ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=9)
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(positions, ["Недели 14–26", "Недели 27–39", "Недели 40–52"])
ax.set(ylabel="Смещение, кВт", ylim=(-700, 1050))
ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, fontsize=9)
fig.savefig(out / "biasperiod.pdf")
plt.close(fig)

stable = read("stability").set_index(["mode", "method", "end"])
support = read("stability_groups")
stress = read("stability_stress").set_index(["mode", "method", "case"])
pairs = ["w_half", "w_mid", "j_half", "q_mid"]
table(
    "comparison",
    [
        [period, *[fmt(stable.loc[("frozen", key, end), "rmse"]) for key in pairs]]
        for end, period in [(13, "14--26"), (26, "27--39"), (39, "40--52"), (0, "Все")]
    ],
)
for key, label in [("w_mid", "Wind"), ("q_mid", "Load")]:
    for field in ["rmse", "bias", "lo", "hi", "cover", "width"]:
        val("Stable" + label + field, stable.loc[("frozen", key, 0), field])
    val("Block" + label, stable.loc[("blocks", key, 0), "rmse"])
for case, label in [("speed+", "Fast"), ("speed-", "Slow"), ("reverse", "Reverse")]:
    val("Stress" + label, stress.loc[("frozen", "w_mid", case), "rmse"])
groups = support[(support["mode"] == "frozen") & (support["by"] == "segment")].pivot(
    index="level", columns="method", values="rmse"
)
for key, num in [("Legs", len(groups)), ("BetterLegs", (groups.w_mid < groups.w_half).sum())]:
    values.append(r"\newcommand{" + chr(92) + key + "}{" + str(num) + "}")
val("BlockLoadBias", stable.loc[("blocks", "q_mid", 0), "bias"])
val("ThirdLoad", stable.loc[("blocks", "q_mid", 39), "rmse"])
val("ThirdBase", stable.loc[("blocks", "j_half", 39), "rmse"])
val("WorstChoice", stable.loc[("frozen", "w_minimax", 0), "rmse"])
transfer = read("generalization").set_index(["mode", "model", "end"])
table(
    "transfer",
    [
        [
            label,
            *[
                fmt(transfer.loc[(mode, key, end), metric])
                for end in (13, 26, 39)
                for metric in ("train_rmse", "test_rmse")
            ],
        ]
        for mode, key, label in [
            ("TPE", "elastic", "ElasticNet"),
            ("TPE", "rf", "Случайный лес"),
            ("TPE", "xgb", "XGBoost"),
            ("TPE", "mlp", "Перцептрон"),
            ("blocks", "w_mid", "Без журнала"),
            ("blocks", "q_mid", "С журналом"),
        ]
    ],
)

fuel_tests = read("consumption").set_index(["hour", "model", "end"])
fu = fuel_tests.loc[12]
specific = read("specific").query("hour == 12").set_index("factor")
for field, macro in [("median", "SpecMed"), ("q25", "SpecLow"), ("q75", "SpecHigh")]:
    val(macro, specific.loc["measured", field])
for field, macro in [
    ("measured", "Load"),
    ("stw", "Speed"),
    ("draft", "Draft"),
    ("wave_h_mb", "Wave"),
    ("wind_head", "Wind"),
]:
    val("Rank" + macro, specific.loc[field, "rho"])
for k, name in [("loaded", "DraftFuel"), ("selected", "SelectFuel"), ("law", "LawFuel")]:
    val(name, fu.loc[(k, 0), "wape"])
for key, macro in [("lo", "FuelLow"), ("hi", "FuelHigh")]:
    val(macro, read("fuel_adjusted").set_index("model").loc["loaded", key])
val("LateFuel", read("fuel_delay").set_index("delay").loc[7, "wape"])
groups = read("fuel_groups").query("hour == 12").set_index("group")
table(
    "fuelmasks",
    [
        [name, int(groups.loc[k, "n"]), fmt(groups.loc[k, "corr"])]
        for k, name in [
            ("all", "Исходный отбор"),
            ("complete", "Все 1440 минут"),
            ("no_slow", "Без скорости над грунтом ниже 1 узла"),
            ("no_turn", "Без поворотов свыше 5 градусов в минуту"),
            ("no_zero", "Без нулей"),
            ("no_negative", "Без отрицательных значений"),
            ("positive", "Только положительные значения"),
        ]
    ],
)
table(
    "fuellaws",
    [
        [name, *[fmt(fu.loc[(k, end), "wape"]) for end in (13, 26, 39, 0)]]
        for k, name in [
            ("ridge", "Ridge по мощности"),
            ("prop", "Пропорциональная"),
            ("linear", "Линейная"),
            ("quadratic", "Квадратичная"),
            ("law", "Степенная"),
            ("weather", "Ridge с погодой"),
            ("variable", "Ridge с режимами"),
            ("trial", "Кривые испытаний"),
            ("blend", "Смесь, проектная осадка"),
            ("blend_var", "Та же смесь с режимами"),
            ("loaded", "Смесь, осадка из журнала"),
            ("selected", "Выбор по прошлым данным"),
        ]
    ],
)
table(
    "fuelhours",
    [
        [
            h,
            *[fmt(fuel_tests.loc[(h, k, 0), "wape"]) for k in ("ridge", "blend", "loaded")],
            fmt(fuel_tests.loc[(h, "loaded", 0), "delta"]),
        ]
        for h in (0, 12, 24)
    ],
)
days = read("consumption_days_12").query("count >= 1380")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.35), layout="constrained")
for mask, color, label in [
    (days.positive, "#28657b", "Все значения положительны"),
    (~days.positive, "#ae472f", "Есть нули или отрицательные"),
]:
    sub = days[mask]
    ax[0].scatter(sub.measured / 1000, sub.logfuel, c=color, s=15, alpha=0.8, label=label)
ax[0].legend(fontsize=8, loc="lower left")
ax[0].set(xlabel="Средняя мощность, МВт", ylabel="Расход по журналу за сутки")
sub = days[days.positive]
ax[1].scatter(sub.measured / 1000, sub.specific, c="#28657b", s=15, alpha=0.8)
ax[1].set(xlabel="Средняя мощность, МВт", ylabel="Удельный расход, г/(кВт·ч)")
for axis in ax:
    axis.grid(alpha=0.2)
    axis.set_axisbelow(True)
fig.savefig(out / "specific.pdf")
plt.close(fig)
(out / "extended.tex").write_text("\n".join(values) + "\n")

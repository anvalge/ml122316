from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).parent
out = root / "generated"
out.mkdir(exist_ok=True)


def read(n):
    return pd.read_csv(root.parent / "data" / "processed" / f"{n}.csv")


def fmt(x):
    return f"{x:.2f}".replace(".", ",")


def integer(x):
    return f"{int(x):,}".replace(",", r"\,")


lines = []


def val(k, v):
    lines.append(r"\newcommand{" + chr(92) + k + "}{" + str(v) + "}")


def table(n, rows):
    (out / (n + ".tex")).write_text(
        "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    )


s = read("weather_scores").set_index(["mode", "group", "method"])
p = read("weather_pairs").set_index(["mode", "method"])
t = read("sensor_check").query("target=='power'").set_index("gate")
a = read("shaft_sign").set_index("group")
w = read("weather_weekly")
j = read("journal_model").set_index(["end_hour", "model"])
for key, x in [
    ("nAll", t.loc["all_inputs", "issued"]),
    ("nMeas", t.loc["all_inputs", "scored"]),
    ("nGood", t.loc["retrospective", "scored"]),
    ("nZero", a.loc["zero", "n"]),
    ("nNeg", a.loc["negative", "n"]),
    ("nPair", a.loc["zero", "zero_pair"]),
    ("nOpp", a.loc["negative", "opposite"]),
    ("nAgree", read("mechanical_balance").set_index("group").loc["steady", "same_1pct"]),
    ("nRev", read("mechanical_balance").set_index("group").loc["negative", "reverse_1pct"]),
]:
    val(key, integer(x))
for mode, tag in [("blocks", "Block"), ("frozen", "Fix")]:
    r = s.loc[mode, "steady", "phys15"]
    for k, x in [
        ("Err", r.rmse),
        ("Base", s.loc[mode, "steady", "ridge"].rmse),
        ("Bias", r.bias),
        ("Gain", 100 * (1 - r.rmse / s.loc[mode, "steady", "ridge"].rmse)),
        ("Low", p.loc[mode, "phys15"].lo),
        ("High", p.loc[mode, "phys15"].hi),
    ]:
        val(k + tag, fmt(x))
val("Wins", integer(p.loc["blocks", "phys15"].wins))
val("Weeks", w.week.nunique())
val("FullError", fmt(s.loc["blocks", "measured", "phys15"].rmse))
val("CubeErr", fmt(s.loc["blocks", "steady", "cube"].rmse))
val("ControlErr", fmt(t.loc["retrospective", "control"]))
val("FuelErr", fmt(j.loc[12, "weather"].wape))
val("FuelBase", fmt(j.loc[12, "speed"].wape))
val("FuelN", integer(j.loc[12, "speed"].n))
val("FuelDiff", fmt(j.loc[12, "speed"].wape - j.loc[12, "weather"].wape))
val("FuelExt", fmt(read("last_daily").query("hour==12 and method=='extended'").wape.item()))
names = {
    "ridge": "Ridge",
    "cube": "Куб скорости",
    "phys1": "Текущая минута",
    "phys15": "Окно 15 мин",
    "phys60": "Окно 60 мин",
}
table(
    "power",
    [
        [
            v,
            *map(fmt, s.loc["blocks", "steady", k][["rmse", "mae", "bias"]]),
            fmt(s.loc["frozen", "steady", k].rmse),
        ]
        for k, v in names.items()
    ],
)
table(
    "fuel",
    [
        [
            h,
            integer(j.loc[h, "speed"].n),
            *[fmt(j.loc[h, m].wape) for m in ["constant", "speed", "weather"]],
        ]
        for h in [0, 12, 24]
    ],
)
table(
    "sensor",
    [
        [label, fmt(t.loc[k, "coverage"]), integer(t.loc[k, "scored"]), fmt(t.loc[k, "control"])]
        for k, label in [
            ("all_inputs", "Все минуты"),
            ("speed_only", "Устойчивая скорость"),
            ("past_sensor", "История датчика"),
            ("both", "Оба условия"),
            ("retrospective", "Отбор после измерения"),
        ]
    ],
)
(out / "results.tex").write_text("\n".join(lines))
red = "#96223e"
blue = "#146375"
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
)


def save(n):
    plt.savefig(out / (n + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close()


sw = read("sensor_weeks").set_index("week").reindex(range(14, 53))
fig, ax = plt.subplots(figsize=(7.1, 2.7))
ax.bar(sw.index, sw.measured / 1000, color="#c2d5da", label="Все измерения")
ax.bar(sw.index, sw.zero / 1000, color=red, label="Нулевые")
ax.bar(sw.index, sw.negative / 1000, bottom=sw.zero / 1000, color=blue, label="Отрицательные")
ax.set(xlabel="Неделя года", ylabel="Тысячи минут", xlim=(13, 53))
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
save("quality")
fig, ax = plt.subplots(figsize=(7.1, 3.1))
for k, c, l in [("ridge", red, "Ridge"), ("phys15", blue, "Скорость, ветер и волны")]:
    v = w[(w["mode"] == "blocks") & (w.method == k)].set_index("week").rmse.reindex(range(14, 53))
    ax.plot(v.index, v, ".-", label=l, color=c)
for x in [26.5, 39.5]:
    ax.axvline(x, color=".6", ls="--", lw=1)
ax.set(xlabel="Неделя года", ylabel="RMSE, кВт", xlim=(13, 53))
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
save("weekly")
fig, ax = plt.subplots(figsize=(7.1, 3.2))
v = np.linspace(7, 14, 100)
for i, (u, h, c, l) in enumerate(
    [
        (0, 0, blue, "Штиль"),
        (10, 0, "#bf822d", "Встречный ветер"),
        (10, 2, red, "Ветер и встречные волны"),
    ]
):
    b = read("weather_coefficients").iloc[0]
    ax.plot(
        v,
        (b.cube * v**3 + b.air * v * (v + u) ** 2 + v * h**2 * (b.sea + 2 * b.front)) / 1000,
        color=c,
        label=l,
        ls=["-", "--", "-."][i],
    )
ax.set(xlabel="Скорость по воде, уз", ylabel="Мощность, МВт")
ax.grid(alpha=0.2)
ax.legend(frameon=False)
save("curves")
b = read("weather_coefficients").iloc[0]
val("CalmPower", fmt(12**3 * (b.cube + b.air)))
val("WindAdd", fmt(b.air * 12 * (22**2 - 12**2)))
val("WaveAdd", fmt(12 * 4 * (b.sea + 2 * b.front)))
(out / "results.tex").write_text("\n".join(lines))

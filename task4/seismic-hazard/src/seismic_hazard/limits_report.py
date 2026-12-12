"""Оценка рабочих порогов по внешним прогнозам."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from seismic_hazard.baselines import threshold_for_fpr

names = {
    "logreg": "Регрессия",
    "hgb": "Бустинг",
    "bce": "BCE",
    "weighted": "BCE с весами",
    "focal": "Focal",
    "rule": "seismic",
}
levels = [10, 25, 50, 100, 150, 200, 300, "rule", 90, 95, 98]
out = Path("data/processed")


def measure(rows, k, level):
    sums = {}
    for r in rows:
        if k == "rule":
            alarm = r["rule"]
        else:
            sv = np.array(r[k]["val"])
            yv = np.array(r["yv"])
            if level in (90, 95, 98):
                a = np.sort(sv[yv == 1])
                h = np.nextafter(a[len(a) * (100 - level) // 100], -np.inf)
            else:
                h = threshold_for_fpr(sv, yv, r["rate"] if level == "rule" else level / 604)
            alarm = np.array(r[k]["eval"]) > h
        for j, y, p in zip(r["eval"], r["y"], alarm):
            sums.setdefault((j, y), []).append(int(p))
    pos, neg = [np.array([sums[key] for key in sorted(sums) if key[1] == y]) for y in (1, 0)]
    avg = pos.mean(axis=1)
    draws = np.random.default_rng(42).integers(len(avg), size=(3000, len(avg)))
    ci = np.quantile(avg[draws].mean(axis=1), [0.025, 0.975])
    return {
        "means": avg,
        "rec": pos.mean() * 100,
        "sd": pos.mean(axis=0).std(ddof=1) * 100,
        "fp": neg.mean() * 604,
        "lo": ci[0] * 100,
        "hi": ci[1] * 100,
        "tp": pos.mean() * 128,
        "fpr": neg.mean() * 100,
    }


def calculate():
    rows = json.loads((out / "limits.json").read_text())
    return {k: [measure(rows, k, l) for l in levels] for k in names}


def fmt(v):
    return f"{v:.1f}".replace(".", ",")


def table(rows):
    return "\n".join(" & ".join(row) + r"\\" for row in rows)


def generate():
    d = calculate()
    ks = list(names)[:-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, mark in zip(ks, "os^Dv"):
        m = np.array([v["rec"] for v in d[k][:7]])
        sd = np.array([v["sd"] for v in d[k][:7]])
        line = ax.plot(levels[:7], m, marker=mark, label=names[k], ms=4, lw=1.5)[0]
        ax.fill_between(levels[:7], m - sd, m + sd, color=line.get_color(), alpha=0.12)
    ax.set(
        xlabel="Целевое число ложных тревог на 604 безопасные смены",
        ylabel="Полнота, %",
        ylim=(0, 100),
        xticks=[10, 50, 100, 150, 200, 250, 300],
    )
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", ncol=2, fontsize=8)
    fig.tight_layout()
    for folder in (out, Path("report/figures")):
        fig.savefig(folder / "limits.png", dpi=200)
    plt.close(fig)

    def pair(v):
        return fmt(v["fp"]) + " / " + fmt(v["rec"])

    def interval(v):
        return f"[{fmt(v['lo'])}; {fmt(v['hi'])}]"

    comp = []
    for k, label in names.items():
        r = d[k][7]
        comp.append(
            [
                label,
                fmt(r["fpr"]),
                fmt(r["tp"]),
                fmt(r["rec"]),
                interval(r),
                fmt(r["tp"] - d["rule"][7]["tp"]),
            ]
        )
    delta = d["weighted"][7]["means"] - d["bce"][7]["means"]
    ix = np.random.default_rng(42).integers(len(delta), size=(3000, len(delta)))
    lo, hi = np.quantile(delta[ix].mean(axis=1) * 100, [0.025, 0.975])
    text = r"""
\clearpage
\subsection{Устойчивость порога при повторных разбиениях}
Для проверки устойчивости использованы только @n смен обучающей части. В каждом из десяти повторов стратифицированной проверки по пяти блокам каждая смена один раз попадала во внешний блок. Из остальных смен выделялось 20~\% для ранней остановки и выбора порога. Кодирование и стандартизация обучались на оставшихся данных. Тест в этом эксперименте не использовался.

Для всех моделей порог выбирался по проверочной части при ограничении доли ложных тревог $B/604$. Число 604 задаёт масштаб предыдущих таблиц. На внешних блоках фактическое число ложных тревог пересчитывалось на тот же объём безопасных смен. Оно может отличаться от $B$.

\begin{figure}[ht]
\centering\includegraphics[width=.95\linewidth]{limits.png}
\caption{Средняя полнота при заданном лимите. Полосы показывают одно стандартное отклонение по десяти повторам}
\end{figure}

\begin{table}[ht]
\caption{Средняя полнота на внешних блоках, \%}
\centering\small
\begin{tabular}{rrrrrr}\hline
$B$ & Регрессия & Бустинг & BCE & BCE с весами & Focal\\\hline
@curve
\hline\end{tabular}
\end{table}

\clearpage
\subsection{Функция потерь и сравнение с оценкой seismic}
Для дополнительного сравнения широкая сеть реализована отдельно на NumPy. Архитектура сохранена (два слоя по 128 нейронов, ReLU). Внутри разбиения у трёх вариантов совпадают начальные веса и порядок мини-батчей. Использованы AdamW, шаг $10^{-3}$, штраф $10^{-4}$, пакеты по 64 объекта и не более 300 эпох. После 20 эпох без улучшения возвращались лучшие веса по соответствующей проверочной потере.

Взвешенная BCE увеличивает вклад опасной смены в отношении числа безопасных смен к числу опасных на части для подгонки. В Focal Loss обычная потеря умножается на $(1-p_t)^2$, где $p_t$ --- вероятность истинного класса. Это уменьшает вклад легко распознаваемых примеров. Оценки этих сетей получены заново и отличаются от запусков PyTorch в основном эксперименте.

За ориентир взята доля ложных тревог правила $\mathrm{seismic}\ne\mathrm{a}$ на обучающей части каждого внешнего разбиения. Для каждой модели порог подбирался на внутренней проверке. В таблице приведены фактическая доля ложных тревог, среднее число обнаружений из @pos и прирост относительно правила.
\begin{table}[ht]
\caption{Сравнение при частоте ложных тревог, близкой к seismic}
\centering\small
\begin{tabular}{lrrrrr}\hline
Модель & FP, \% & TP & Полнота, \% & 95\,\% интервал & Прирост TP\\\hline
@compare
\hline\end{tabular}
\end{table}

Для каждой опасной смены усреднены десять индикаторов обнаружения. При бутстрепе 3000 раз выбирались с возвращением сами смены, сохраняя пары прогнозов. Границы --- процентили 2,5 и 97,5. Интервалы условны для полученных прогнозов и не учитывают повторную подгонку моделей и возможную зависимость смен во времени.

Прирост полноты от взвешивания BCE составил @diff п.п. с интервалом @ci п.п. Устойчивого преимущества над обычной BCE не выявлено.

\clearpage
\subsection{Выбор режима предупреждений}
Для сравнения режимов в таблице приведены фактические ложные тревоги на 604 безопасные смены и доля обнаруженных опасных смен. Порог в каждом разбиении выбран до оценки на внешнем блоке.
\begin{table}[ht]
\caption{Ложные тревоги / полнота в процентах при ограничении числа ложных тревог}
\centering\small
\begin{tabular}{lrrr}\hline
Модель & $B=50$ & $B=100$ & $B=200$\\\hline
@actual
\hline\end{tabular}
\end{table}

При лимите 50 ни одна модель в среднем не обнаруживает половину опасных смен. При лимите 100 регрессия и сеть с весами обнаруживают около трёх пятых. Если сохранить нагрузку на уровне seismic, регрессия даёт близкую к сети полноту и может служить простым ориентиром для дальнейшей проверки.

Рассмотрена и обратная задача. На внутренней проверке выбирался наибольший порог, при котором обнаруживается не менее заданной доли опасных смен. При совпадающих оценках смены учитывались вместе. Внешние результаты показывают, какой ценой достигается высокая полнота.
\begin{table}[ht]
\caption{Ложные тревоги / фактическая полнота в процентах при заданной целевой полноте}
\centering\small
\begin{tabular}{lrrr}\hline
Модель & 90\,\% & 95\,\% & 98\,\%\\\hline
@inverse
\hline\end{tabular}
\end{table}

На внутренней проверке около двадцати опасных смен, поэтому цель 98\,\% требует обнаружить их все. На внешних блоках средняя полнота у всех моделей ниже цели. Такой порог не гарантирует пропуск лишь одной смены из пятидесяти. Для применения в шахте необходима отдельная проверка на более позднем периоде с заранее определённой допустимой нагрузкой.
"""
    for key, value in {
        "n": json.loads((out / "metrics.json").read_text())["split"]["n_dev"],
        "pos": len(delta),
        "curve": table(
            [[str(l)] + [fmt(d[k][i]["rec"]) for k in ks] for i, l in enumerate(levels[:7])]
        ),
        "compare": table(comp),
        "diff": fmt(delta.mean() * 100),
        "ci": f"[{fmt(lo)}; {fmt(hi)}]",
        "actual": table([[names[k]] + [pair(d[k][i]) for i in [2, 3, 5]] for k in ks]),
        "inverse": table([[names[k]] + [pair(d[k][i]) for i in [8, 9, 10]] for k in ks]),
    }.items():
        text = text.replace("@" + key, str(value))
    Path("report/generated/limits.tex").write_text(text)

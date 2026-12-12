"""Иллюстрация калибровки и сценарии стоимости ошибок."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from seismic_hazard.decision import analyze, out, ratios
from seismic_hazard.limits_report import fmt, names, table


def generate():
    data = analyze(json.loads((out / "limits.json").read_text()))
    (out / "decision.json").write_text(json.dumps(data, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for j, ax in enumerate(axes):
        bound = [0.85, 0.32][j]
        ax.plot([0, bound], [0, bound], "--", color="gray", lw=1)
        for k in ["bce", "weighted", "focal"]:
            u, v = np.array(data[k]["bins"][j]).T
            ax.plot(u, v, "o-", ms=3, label=names[k])
        ax.set(
            xlabel="Средняя оценка",
            title=["До калибровки", "После калибровки"][j],
            xlim=(0, bound),
            ylim=(0, 0.34),
        )
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Доля опасных смен")
    axes[0].legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0))
    fig.tight_layout()
    for folder in (out, Path("report/figures")):
        fig.savefig(folder / "calibration.png", dpi=200)
    plt.close(fig)

    def score(v):
        return f"{v:.4f}".replace(".", ",")

    costs = table([[names[k]] + [fmt(r["cost"]) for r in d["costs"]] for k, d in data.items()])
    stats = table(
        [
            [names[k]]
            + [fmt(x * 100) for x in d["means"][1:3]]
            + [score(x) for x in d["brier"][:2]]
            for k, d in data.items()
            if k != "rule"
        ]
    )
    r = data["weighted"]["costs"][1]
    text = r"""
\clearpage
\subsection{Цена пропуска опасной смены}
При заданном лимите ложных тревог оценивается число обнаружений. Если известны относительные потери от ошибок, порог можно выбрать по минимуму условных затрат
\[
C_r(t)=\mathrm{FP}(t)+r\,\mathrm{FN}(t).
\]
За единицу принята одна ложная тревога. Коэффициент $r$ показывает, во сколько раз дороже пропустить опасную смену. Реальные затраты шахты неизвестны, поэтому значения $r$ задают условные сценарии.

На внутренней проверке перебирались все различные оценки модели и вариант без тревог. Тревога подавалась при оценке не ниже порога. При равных затратах выбирался вариант с меньшим числом пропусков. Затраты на внешних блоках суммировались за каждый повтор, затем усреднялись по десяти повторам. В каждом повторе учтены все 1938 смен обучающей части. Для сравнения приведены действующее правило и два крайних режима.
\begin{table}[ht]
\caption{Средние затраты в единицах стоимости ложной тревоги}
\centering\small
\begin{tabular}{lrrrr}\hline
Модель & $r=5$ & $r=10$ & $r=20$ & $r=50$\\\hline
@costs
\hline
Без тревог & @none\\
Тревога всегда & @all\\\hline
\end{tabular}
\end{table}

При $r=10$ наименьшие средние затраты получены для сети со взвешенной BCE. За один повтор она в среднем давала @fp ложных тревог и пропускала @fn опасных смен. Этот режим может оказаться неприемлемым по числу пропусков.

При $r=50$ все модели с порогами, выбранными на внутренней проверке, уступили по затратам постоянной тревоге. Редкие пропуски сильно меняют оценку затрат на малой выборке. Кроме того, сама формула не учитывает снижение внимания к частым предупреждениям. При выборе режима следует отдельно задать предел нагрузки и допустимое число пропусков.

\clearpage
\subsection{Калибровка оценок опасности}
Калибровка проверяет соответствие оценок наблюдаемой частоте события. На внутренней проверке обучалась логистическая регрессия от логита оценки модели. Коррекция применялась к внешнему блоку. Предыдущие расчёты порогов выполнены без этой коррекции.

Оценка Брайера $N^{-1}\sum_i(p_i-y_i)^2$ измеряет среднюю квадратичную ошибку вероятностей. Меньшее значение лучше. Для постоянного прогноза по частоте на внутренней проверке получено @base. Фактическая доля опасных смен во внешних прогнозах равна @rate~\%.
\begin{table}[ht]
\caption{Средний прогноз в процентах и оценка Брайера}
\centering\small
\begin{tabular}{lrrrr}\hline
&\multicolumn{2}{c}{Средний прогноз}&\multicolumn{2}{c}{Оценка Брайера}\\
Модель & До & После & До & После\\\hline
@stats
\hline\end{tabular}
\end{table}
\begin{figure}[ht]
\centering\includegraphics[width=.88\linewidth]{calibration.png}
\caption{Оценки сетей по десяти равным по численности группам прогнозов. Пунктир показывает точную калибровку. Масштабы горизонтальных осей различаются}
\end{figure}

Взвешивание BCE и Focal Loss завышали среднюю оценку риска. Коррекция снизила ошибку обеих сетей. Для обычной BCE ошибка немного выросла. 
"""
    for k, v in {
        "costs": costs,
        "none": " & ".join(str(128 * i) for i in ratios),
        "all": " & ".join(["1810"] * 4),
        "fp": fmt(r["fp"]),
        "fn": fmt(r["fn"]),
        "base": score(data["bce"]["brier"][2]),
        "rate": fmt(data["bce"]["means"][0] * 100),
        "stats": stats,
    }.items():
        text = text.replace("@" + k, v)
    Path("report/generated/decision.tex").write_text(text)

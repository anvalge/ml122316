import json
import shutil
from pathlib import Path


def generate():
    d = json.loads(Path("data/processed/budget.json").read_text())
    shutil.copy("data/processed/budget.png", "report/figures/budget.png")
    a, b, c = d["data"].values()
    total = d["total"]

    def rows(items):
        return "\n".join(" & ".join(map(str, row)) + r"\\" for row in items)

    fp, tp, _ = d["data"]["logreg"]["observed"][3]
    Path("report/generated/budget_summary.tex").write_text(
        f"При целевом лимите {d['budgets'][3]} ложных тревог порог регрессии выбрали "
        f"на проверочной части. На тесте модель обнаружила {tp} из {total} опасных смен "
        f"и выдала {fp} ложных тревог."
    )
    text = r"""
\clearpage
\subsection{Сколько опасных смен удаётся обнаружить при ограничении ложных тревог}
Для каждого порога подсчитаны ложные тревоги (FP) и обнаруженные опасные смены (TP). При лимите $B$ выбирается наибольшее TP среди точек с $\mathrm{FP}\le B$. Смены с одинаковой оценкой включаются одновременно. Для широкой сети взят первый запуск, как на тестовой ROC-кривой.

\begin{figure}[ht]
\centering\includegraphics[width=.94\linewidth]{budget.png}
\caption{Обнаруженные опасные смены в зависимости от числа ложных тревог на тесте}
\end{figure}
\begin{table}[ht]
\caption{Максимальное число обнаружений из @total при заданном лимите}
\centering\small
\begin{tabular}{rrrr}\hline
Лимит FP & Регрессия & Бустинг & Широкая сеть\\\hline
@direct
\hline\end{tabular}
\end{table}

При строгом ограничении в @small ложных тревог сеть обнаруживает @net опасных смен, регрессия --- @lr. При лимите @large преимущество переходит к регрессии. Эти границы рассчитаны по уже известным исходам теста и описывают ранжирование смен. Для назначения порога заранее нужна отдельная проверочная выборка.

\clearpage
\subsection{Цена высокой полноты и выбор порога заранее}
Для заданной полноты найдём минимальное число ложных тревог, при котором модель обнаруживает требуемую долю опасных смен. Требуемое число обнаружений округляется вверх.
\begin{table}[ht]
\caption{Минимальное число ложных тревог на тестовой кривой}
\centering\small
\begin{tabular}{rrrr}\hline
Полнота, \% & Регрессия & Бустинг & Широкая сеть\\\hline
@inverse
\hline\end{tabular}
\end{table}

Чтобы обнаружить все опасные смены, даже регрессии пришлось бы выдать @all ложных тревог при общем числе безопасных смен, равном @neg. Это почти лишает предупреждение практической ценности.

Для двух базовых моделей порог выбран до оценки на тесте. Лимит $B$ пересчитан в долю $B/@neg$ для сопоставления выборок разного размера. На проверочной части выбран минимальный наблюдаемый порог, при котором доля ложных тревог не превышает заданную. Тревога возникает при строгом превышении порога. Для сети сохранены только тестовые оценки, поэтому она в эту проверку не включена.
\begin{table}[ht]
\caption{Фактические результаты при порогах с проверочной части}
\centering\small
\begin{tabular}{r|rrrr|rr}\hline
&\multicolumn{4}{c|}{Регрессия}&\multicolumn{2}{c}{Бустинг}\\
Лимит & FP & TP & Пропуски & Полнота, \% & FP & TP\\\hline
@actual
\hline\end{tabular}
\end{table}

При лимите @limit регрессия обнаружила @tp опасных смен, пропустила @fn и выдала @fp ложных тревог. Лимит не гарантирован на новых данных. Например, при целевом значении @large регрессия дала @over ложных тревог. При выборе режима важно учитывать и число пропусков, и фактическую нагрузку на персонал.
"""
    for k, v in {
        "total": total,
        "neg": d["n"],
        "direct": rows(zip(d["budgets"], *[m["detected"] for m in (a, b, c)])),
        "inverse": rows(zip(d["levels"], *[m["required"] for m in (a, b, c)])),
        "actual": rows(
            (k, f, t, total - t, f"{100 * t / total:.1f}".replace(".", ","), g, u)
            for k, (f, t, _), (g, u, _) in zip(d["budgets"], a["observed"], b["observed"])
        ),
        "small": d["budgets"][2],
        "net": c["detected"][2],
        "lr": a["detected"][2],
        "large": d["budgets"][-1],
        "all": a["required"][-1],
        "limit": d["budgets"][3],
        "tp": a["observed"][3][1],
        "fn": total - a["observed"][3][1],
        "fp": a["observed"][3][0],
        "over": a["observed"][-1][0],
    }.items():
        text = text.replace("@" + k, str(v))
    Path("report/generated/budget.tex").write_text(text)

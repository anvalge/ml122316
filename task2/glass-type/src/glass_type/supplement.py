import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def generate():
    d = json.loads(Path("data/processed/extended.json").read_text())

    def fmt(x):
        return f"{x:.3f}".replace(".", ",")

    folds = json.loads(Path("data/processed/nested.json").read_text())

    def row(n):
        external = np.mean([f[n]["score"] for f in folds])
        r = d[n]
        return f"{fmt(r['mean'])} $\\pm$ {fmt(r['std'])} & {fmt(external)}"

    def stage(n):
        return (
            str(len(d[n]))
            + " конфигураций, лучший macro-F1 составил "
            + fmt(max(r["score"] for r in d[n]))
        )

    all_rows = d["random"] + d["grid"]
    scores = np.array([r["score"] for r in all_rows])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(1, len(scores) + 1)
    n = len(d["random"])
    ax.scatter(x, scores, s=12, alpha=0.55, label="Отдельные конфигурации")
    ax.step(
        x,
        np.maximum.accumulate(scores),
        where="post",
        color="#a23414",
        lw=2,
        label="Лучший результат к этому шагу",
    )
    ax.axvline(n + 0.5, ls="--", color="#555", label="Начало поиска по сетке")
    ax.set(xlabel="Номер конфигурации", ylabel="Средний macro-F1 на CV", xlim=(0, len(scores) + 2))
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig("data/processed/search_progress.png", dpi=220)
    plt.close(fig)
    rows = []
    seen = set()
    for r in sorted(all_rows, key=lambda r: -r["score"]):
        q = r["params"]
        key = tuple(sorted(q.items()))
        if key in seen:
            continue
        seen.add(key)
        sample = (q["max_samples"] or 1) if q["bootstrap"] else "---"
        w = {None: "---", "balanced": "B", "balanced_subsample": "BS"}[q["class_weight"]]
        values = [
            q["n_estimators"],
            q["max_depth"] or r"$\infty$",
            q["max_features"],
            q["min_samples_leaf"],
            q["min_samples_split"],
            "G" if q["criterion"] == "gini" else "E",
            w,
            sample,
            q["ccp_alpha"],
            fmt(r["score"]),
        ]
        rows.append(" & ".join(str(z).replace(".", ",") for z in values) + r"\\")
        if len(rows) == 5:
            break
    text = r"""
\clearpage
\subsection{Расширенный поиск параметров случайного леса}
В исходной сетке менялись число признаков в узле, минимальное число объектов в листе и веса классов. Расширенная область охватывает десять параметров. Доля объектов (\texttt{max\_samples}) задаётся только при бутстрепе. Чем больше коэффициент штрафа за сложность дерева (\texttt{ccp\_alpha}), тем сильнее обрезаются ветви.

\begin{table}[ht]
\caption{Область случайного поиска}
\centering\small
\begin{tabular}{ll}\hline
Параметр & Значения \\ \hline
Число деревьев & 100, 200, 500, 1000\\
Глубина & 3, 5, 8, 10, 15, 20, без ограничения\\
Признаки в узле & sqrt, log2, 0{,}3, 0{,}5, 0{,}7, 1{,}0\\
Минимум в листе & 1, 2, 3, 4, 5\\
Минимум для разбиения & 2, 3, 5, 8, 10\\
Критерий & Джини, энтропия\\
Выборка с возвращением & да, нет\\
Доля объектов & 0{,}5, 0{,}7, 0{,}85, 1\\
Штраф за сложность & 0, 0{,}0005, 0{,}001, 0{,}002, 0{,}005, 0{,}01\\
Веса классов & None, balanced, balanced\_subsample\\ \hline
\end{tabular}
\end{table}

На одних и тех же разбиениях обучающей части (пять блоков, три повтора) RandomizedSearchCV проверил @random. Затем GridSearchCV уточнил число признаков, оба минимума и штраф за сложность в окрестности найденного решения. На втором этапе проверено @grid.

Повторная проверка оценивает фиксированные настройки на пяти блоках в десяти повторах. Вложенная проверка оценивает сам поиск по пяти внешним блокам. Разбиения совпадают у двух лесов в пределах каждого столбца.
 
\begin{table}[ht]
\caption{Сравнение способов настройки леса по macro-F1}
\centering
\begin{tabular}{lcc}\hline
Поиск & Повторная CV & Вложенная CV\\ \hline
Исходный & @old\\
Расширенный & @new\\ \hline
\end{tabular}
\end{table}

При расширении поиска средняя оценка фиксированной модели выросла, но средняя внешняя оценка снизилась. Подбор и сравнение лесов в этом разделе выполнены на обучающей части.

\clearpage
\subsection{Как менялось качество в ходе поиска}
\begin{figure}[ht]
\centering\includegraphics[width=.86\linewidth]{search_progress.png}
\caption{Средний macro-F1 на пятнадцати разбиениях при подборе леса}
\end{figure}

Каждая точка соответствует одной конфигурации. Ступенчатая линия меняется только при улучшении лучшего результата. @gain

\begin{table}[ht]
\caption{Пять лучших различных конфигураций по среднему macro-F1 при подборе}
\centering\small
\begin{tabular}{rrrrrrrrrr}\hline
$N$ & $D$ & $m$ & $L$ & $S$ & $C$ & $W$ & $b$ & $\alpha$ & macro-F1\\\hline
@top
\hline\end{tabular}
\end{table}

Здесь $N$ --- число деревьев, $D$ --- глубина, $m$ --- доля признаков или правило их выбора, $L$ и $S$ --- минимумы для листа и разбиения. Для критерия $C$ обозначения G и E соответствуют индексу Джини и энтропии. В столбце $W$ буква B означает балансировку классов по всей выборке, BS --- отдельно в каждой бутстреп-выборке. В столбце $b$ указана доля объектов при бутстрепе, $\alpha$ --- штраф за сложность. Прочерк означает отсутствие соответствующей настройки.

Три лучших варианта отличаются лишь штрафом и дают одинаковый macro-F1 до третьего знака. Повторное использование данных для подбора и оценки может завышать результат.
"""
    for k, v in {
        "random": stage("random"),
        "grid": stage("grid"),
        "top": "\n".join(rows),
        "gain": (
            "Уточнение по сетке увеличило лучший средний macro-F1 на "
            + fmt(scores.max() - scores[:n].max())
            + "."
            if scores.max() > scores[:n].max()
            else "Поиск по сетке не улучшил результат случайного поиска."
        ),
        "old": row("initial"),
        "new": row("extended"),
    }.items():
        text = text.replace("@" + k, str(v))
    Path("report/generated/extended.tex").write_text(text)

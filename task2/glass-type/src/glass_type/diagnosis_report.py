"""Кривые обучения, результаты регуляризации и внешние ошибки по классам."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score


def fmt(v):
    return f"{v:.3f}".replace(".", ",")


def generate():
    out = Path("data/processed")
    d = json.loads((out / "diagnosis.json").read_text())
    folds = json.loads((out / "nested.json").read_text())

    def scores(name, size, metric):
        return np.array(
            [r[metric] for r in d["results"] if r["name"] == name and r["size"] == size]
        )

    sizes = sorted({r["size"] for r in d["results"]})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 3.35))
    for ax, k, title in zip(axes, ["initial", "extended"], ["Исходный лес", "Расширенный лес"]):
        for metric, label, color in [
            ("train", "Обучение", "#ae4b22"),
            ("validation", "Проверка", "#18547b"),
        ]:
            vals = np.array([scores(k, s, metric) for s in sizes])
            m = vals.mean(axis=1)
            sd = vals.std(axis=1)
            ax.plot(sizes, m, "o-", color=color, label=label, ms=4)
            ax.fill_between(sizes, m - sd, m + sd, color=color, alpha=0.13)
        ax.set(title=title, xlabel="Число обучающих образцов", xticks=sizes)
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "diagnosis.png", dpi=220)
    plt.close(fig)
    rows = []
    for k, label in zip(
        ["initial", "base_regular", "extended", "depth", "leaf", "regular"],
        [
            "Исходный",
            "Исходный, обе меры",
            "Расширенный",
            "Ограничение глубины",
            "Увеличение листа",
            "Обе меры",
        ],
    ):
        t = scores(k, 128, "train")
        v = scores(k, 128, "validation")
        rows.append(
            " & ".join([label, fmt(t.mean()), fmt(v.mean()), fmt(v.std()), fmt((t - v).mean())])
            + r"\\"
        )
    y = np.concatenate([f["truth"] for f in folds])
    a, b = [np.concatenate([f[k]["pred"] for f in folds]) for k in ("initial", "extended")]
    classes = []
    for c in np.unique(y):
        row = [str(c), str(sum(y == c))]
        for pred in (a, b):
            row.extend(
                [
                    str(sum((y == c) & (pred == c))),
                    fmt(f1_score(y, pred, labels=[c], average="macro")),
                ]
            )
        classes.append(" & ".join(row) + r"\\")
    text = r"""
\clearpage
\subsection{Кривые обучения и регуляризация леса}
Для обоих лесов зафиксированы настройки из сравнения на полной обучающей части. На новых разбиениях (пять блоков, пять повторов) размер обучающей подвыборки менялся от 32 до 128 образцов. Подвыборки вложены друг в друга с сохранением долей классов. Внутри каждого разбиения проверочные 32 образца одинаковы для всех вариантов.
\begin{figure}[ht]
\centering\includegraphics[width=.98\linewidth]{diagnosis.png}
\caption{Средний macro-F1 на обучении и проверке. Полосы показывают одно стандартное отклонение по разбиениям}
\end{figure}

Глубина деревьев ограничивалась шестью уровнями, минимальный размер листа увеличивался с одного до двух объектов. Для расширенного леса меры проверялись отдельно и вместе, для исходного --- вместе.
\begin{table}[ht]
\caption{Результаты при 128 обучающих образцах. Разброс относится к проверке, разрыв равен разности обучения и проверки}
\centering\small
\begin{tabular}{lrrrr}\hline
Лес & Обучение & Проверка & Разброс & Разрыв\\\hline
@rows
\hline\end{tabular}
\end{table}

\clearpage
\subsection{Обобщающая способность и ошибки по классам}
На обучении оба леса почти безошибочно распознают образцы. На проверке качество заметно ниже, что указывает на переобучение. При увеличении объёма данных проверочный macro-F1 растёт у обоих лесов. Рост сохраняется и на последнем участке кривой, поэтому дополнительные образцы могут быть полезны.

Ограничение глубины уменьшило разрыв у расширенного леса при практически неизменном качестве проверки. Увеличение минимального размера листа уменьшило разрыв главным образом за счёт снижения качества обучения. На проверке результат также ухудшился.

Параметры обоих лесов подбирались ранее с участием этих же данных. Поэтому кривые характеризуют поведение фиксированных моделей. Для сравнения процедур подбора использованы прогнозы внешних блоков вложенной проверки, где каждый объект классифицировался один раз без участия в подборе параметров для своего блока.

\begin{table}[ht]
\caption{Распознавание типов стекла по объединённым прогнозам пяти внешних блоков}
\centering\small
\begin{tabular}{rrrrrr}\hline
& & \multicolumn{2}{c}{Исходный поиск}&\multicolumn{2}{c}{Расширенный поиск}\\
Тип & Всего & Верно & F1 & Верно & F1\\\hline
@classes
\hline\end{tabular}
\end{table}

Оба поиска дали наименьший F1 для автомобильного оконного стекла типа~3. Большинство ошибок этого класса приходится на другие виды оконного стекла. Даже при полном обнаружении типа~6 его F1 меньше единицы из-за ложных отнесений к этому типу. При малом числе образцов такие ошибки заметно сказываются на macro-F1.

Для настройки леса оставлена исходная сетка. Её преимущество на внешних блоках не удалось объяснить большей сложностью расширенного леса. У него разрыв между обучением и проверкой даже меньше. Подтверждения того, что более жёсткие ограничения улучшают распознавание новых образцов, не получено.
"""
    text = text.replace("@rows", "\n".join(rows)).replace("@classes", "\n".join(classes))
    Path("report/generated/diagnosis.tex").write_text(text)

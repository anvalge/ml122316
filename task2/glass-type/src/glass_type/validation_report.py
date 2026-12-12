"""Таблицы и рисунки для сравнения процедур настройки леса."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

OUT = Path("data/processed")
GEN = Path("report/generated")


def num(x):
    return f"{x:.3f}".replace(".", ",")


def sensitivity():
    d = json.loads((OUT / "sensitivity.json").read_text())
    p = json.loads((OUT / "extended.json").read_text())["params"]
    labels = {
        "n_estimators": "Число деревьев",
        "max_depth": "Глубина",
        "max_features": "Признаки в узле",
        "min_samples_leaf": "Минимум в листе",
        "min_samples_split": "Минимум для разбиения",
        "criterion": "Критерий",
        "ccp_alpha": "Штраф за сложность",
        "class_weight": "Веса классов",
        "bootstrap": "Бутстреп",
        "max_samples": "Доля объектов",
    }
    vals = {k: [] for k in labels}
    for r in d["items"]:
        q = d["configs"][r["index"]]
        vals[r["key"]].append((np.mean(q["scores"]), r["value"]))
    ref = next(np.mean(q["scores"]) for q in d["configs"] if q["params"] == p)
    order = sorted(vals, key=lambda k: np.ptp([s for s, v in vals[k]]), reverse=True)
    fig, ax = plt.subplots(figsize=(8, 4.1))
    for j, k in enumerate(order):
        a = [s for s, v in vals[k]]
        ax.hlines(j, min(a), max(a), color="#6297b9", lw=2)
        ax.scatter(a, [j] * len(a), s=24, color="#18547b")
    ax.axvline(ref, color="#aa401d", ls="--", lw=1.6)
    ax.set_yticks(range(len(order)), [labels[k] for k in order])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: num(x)))
    ax.set_xlabel("Средний macro-F1 на 15 разбиениях")
    ax.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT / "forest_sensitivity.png", dpi=220)
    plt.close(fig)

    def show(k, v):
        if v is None:
            return {
                "max_depth": "без ограничения",
                "class_weight": "без весов",
                "max_samples": "1",
            }[k]
        if isinstance(v, bool):
            return "да" if v else "нет"
        return str(v).replace(".", ",").replace("_", r"\_")

    rows = []
    for k in order:
        lo, u = min(vals[k], key=lambda t: t[0])
        hi, v = max(vals[k], key=lambda t: t[0])
        rows.append(
            " & ".join(
                [
                    labels[k],
                    show(k, u) if hi != lo else "---",
                    show(k, v) if hi != lo else "---",
                    num(hi - lo),
                ]
            )
            + r"\\"
        )
    text = r"""
\clearpage
\subsection{Чувствительность к параметрам случайного леса}
У выбранного леса менялся один параметр за раз на тех же разбиениях, что при подборе. Без бутстрепа каждое дерево обучалось на всех объектах.
\begin{figure}[ht]
\centering\includegraphics[width=.82\linewidth]{forest_sensitivity.png}
\caption{Каждая точка показывает результат одной настройки. Пунктир соответствует выбранному лесу (macro-F1 равен @ref)}
\end{figure}
\begin{table}[ht]
\caption{Значения параметров при минимуме и максимуме macro-F1 и размах метрики. При совпадении приведено одно из значений}
\centering\small
\begin{tabular}{lrrr}\hline
Параметр & При минимуме & При максимуме & Размах\\\hline
@rows
\hline\end{tabular}
\end{table}

Сильнее всего качество снизилось при увеличении минимума в листе. Влияние числа деревьев мало, а штраф за сложность не изменил macro-F1. Выводы относятся к выбранному лесу и проверенным диапазонам.
"""
    return text.replace("@rows", "\n".join(rows)).replace("@ref", num(ref))


def generate():
    data = json.loads((OUT / "nested.json").read_text())
    assert len(data) == 5
    a, b = [np.array([r[k]["score"] for r in data]) for k in ("initial", "extended")]
    diff = b - a
    rows = []
    for i, r in enumerate(data):
        vals = [r["initial"]["inner"], a[i], r["extended"]["inner"], b[i], diff[i]]
        rows.append(str(i + 1) + " & " + " & ".join(map(num, vals)) + r"\\")
    av = [
        np.mean([r["initial"]["inner"] for r in data]),
        a.mean(),
        np.mean([r["extended"]["inner"] for r in data]),
        b.mean(),
        diff.mean(),
    ]
    rows.append(r"\hline Среднее & " + " & ".join(map(num, av)) + r"\\")
    text = r"""
\clearpage
\subsection{Вложенная кросс-валидация}
При повторной проверке выбранных параметров одни и те же образцы участвовали и в поиске, и в оценке. Чтобы проверить, как работает сама процедура подбора, обучающая часть разбита на пять стратифицированных блоков. В каждом цикле один блок оставался для внешней проверки. На остальных четырёх оба поиска заново выбирали параметры по среднему macro-F1. Отложенный тест в этом опыте не использовался.

Во внутреннем цикле применялись три блока и два повтора для сокращения числа обучений. Разбиения у обеих процедур одинаковые. Исходная сетка содержала 18 комбинаций. Расширенный поиск проверял 200 случайных комбинаций и 36 точек локальной сетки. После подбора каждый лес обучался на всех четырёх доступных блоках и классифицировал оставшийся блок.

\begin{table}[ht]
\caption{Macro-F1 внутри подбора и на внешнем блоке. Разность вычислена на внешнем блоке вычитанием исходного результата из расширенного}
\centering\small
\begin{tabular}{lrrrrr}\hline
&\multicolumn{2}{c}{Исходный поиск}&\multicolumn{2}{c}{Расширенный поиск}&\\
Блок & Внутр. & Внеш. & Внутр. & Внеш. & Разность\\\hline
@rows
\hline\end{tabular}
\end{table}

Расширенный поиск выиграл только на одном из пяти внешних блоков. Разность внешних оценок менялась от @low до @high. @note

Результаты зависят от состава небольших внешних блоков. Обучающие части перекрываются, поэтому пять разностей нельзя считать независимыми наблюдениями. Расхождение с результатом на тесте само по себе не доказывает переобучение.
"""
    for k, v in {
        "rows": "\n".join(rows),
        "wins": int(sum(diff > 0)),
        "low": num(diff.min()),
        "high": num(diff.max()),
        "note": f"Средняя разность составила {num(diff.mean())}. Внутри подбора средний результат расширенного поиска выше, но на внешних блоках преимущество осталось за исходной сеткой.",
    }.items():
        text = text.replace("@" + k, str(v))
    (GEN / "validation.tex").write_text(text + sensitivity())

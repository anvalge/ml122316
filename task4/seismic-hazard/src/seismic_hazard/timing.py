"""Время дополнительного эксперимента без компиляции PDF."""

import json
import os
import platform
from pathlib import Path
from time import perf_counter

out = Path("data/processed")


def main():
    from .budget import main as budget
    from .limits import main as limits

    start = perf_counter()
    budget()
    mid = perf_counter()
    limits()
    end = perf_counter()
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    meta = {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "budget": mid - start,
        "limits": end - mid,
        "python": platform.python_version(),
    }
    (out / "timing.json").write_text(json.dumps(meta, indent=2))


def write_elapsed(elapsed):
    meta = json.loads((out / "timing.json").read_text())
    base = json.loads((out / "metrics.json").read_text())
    n = len(json.loads((out / "limits.json").read_text()))
    meta["analysis"] = elapsed
    extra = meta["budget"] + meta["limits"] + elapsed
    meta["sum_seconds"] = base["seconds"] + extra
    (out / "runtime.json").write_text(json.dumps(meta, indent=2))

    def fmt(x):
        return f"{x:.1f}".replace(".", ",")

    cpu = meta["cpu"].replace("_", r"\_")
    text = rf"""
Дополнительные расчёты выполнены отдельно на CPU {cpu} (логических процессоров --- {meta["cores"]}, Python {meta["python"]}). Восстановление прогнозов двух базовых моделей и анализ лимитов на тесте заняли {fmt(meta["budget"])}~с. Для сети использованы сохранённые прогнозы.

На {n} разбиениях дополнительно обучены {3 * n} сетей на NumPy и {2 * n} базовых моделей. Один запуск модели учитывается как одна подгонка без отдельного подсчёта внутренних шагов поиска. Повторная проверка заняла {fmt(meta["limits"])}~с, обработка прогнозов, расчёт интервалов, затрат и калибровки с подготовкой дополнительных таблиц и рисунков --- {fmt(elapsed)}~с.

На дополнительные этапы затрачено {fmt(extra)}~с. Сумма времени основного и дополнительных этапов составила {fmt(meta["sum_seconds"])}~с без компиляции PDF. Это сумма измерений на двух машинах. Время одного запуска всего проекта на конкретном компьютере может отличаться.
"""
    Path("report/generated/runtime.tex").write_text(text)


if __name__ == "__main__":
    main()

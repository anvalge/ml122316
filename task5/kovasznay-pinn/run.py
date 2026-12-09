"""Одна команда для всего расчёта и отчёта: uv run python run.py

Генерация данных, пробная тренировка, обучение PyTorch с нуля, контрольный расчёт,
эксперимент с отключением штрафа несжимаемости, метрики, графики, таблицы и report.pdf.
"""

import sys

from kovasznay_pinn.train import main

if __name__ == "__main__":
    main(sys.argv[1:])

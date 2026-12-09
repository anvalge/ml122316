# battery-capacity

Задача 1, вариант 11: прогноз измеренной разрядной ёмкости Li-ion аккумулятора (А·ч) по циклам
старения. Данные: NASA PCoE Battery Data Set, аккумуляторы B0005, B0006, B0007, B0018.

## Запуск

```bash
uv sync                    # окружение по uv.lock (Python 3.14)
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
uv run python -m battery_capacity.train --config configs/default.toml
```

Последняя команда делает всё за один запуск (около 3 минут):

1. скачивает архив NASA (~210 МБ), проверяет контрольные суммы SHA-256 и кладёт `.mat` в `data/raw/`;
2. считает признаки циклов, делит данные, подбирает степень и alpha, обучает модели;
3. сохраняет результаты в `data/processed/`: `metrics.json` (все метрики и сведения для
   воспроизведения), `table.md`, `features.csv` и графики `.png`;
4. собирает отчёт `report/report.pdf` из `report/report.tex`.

Пересобрать только отчёт из сохранённых результатов: `uv run python -m battery_capacity.report`.
Для отчёта нужны `latexmk` и XeLaTeX (TeX Live: `texlive-xetex`, `texlive-lang-cyrillic`,
`texlive-latex-extra`). Числа и таблицы в отчёт подставляются из `metrics.json`, вручную не набираются.

## Постановка

* Цель: `capacity_Ah`, ёмкость, измеренная NASA в каждом разрядном цикле.
* Признаки цикла (участок разряда под нагрузкой, ток больше 1 А): длительность разряда,
  среднее напряжение, средний ток, максимальная температура, минимальное и максимальное напряжение.
* Физический признак: заряд по току `Q = I·t / 3600`, А·ч.
* Разбиение: циклы 1–100 аккумуляторов B0005–B0007 для обучения, циклы 101–168 для проверки
  экстраполяции во времени, B0018 целиком для проверки на другом аккумуляторе.
* Кросс-валидация только на обучающей части: GroupKFold, 5 фолдов, блоки по 10 соседних циклов.

## Структура

```
pyproject.toml, uv.lock          зависимости и их точные версии
AGENTS.md                        правила проекта
configs/default.toml             источник и SHA-256 данных, разбиение, сетки, seed
src/battery_capacity/data.py     загрузка и проверка данных, признаки циклов
src/battery_capacity/model.py    Pipeline, разбиения, метрики, подбор по CV, бутстреп
src/battery_capacity/train.py    единая точка входа
src/battery_capacity/report.py   подстановка чисел из metrics.json и сборка report.pdf
report/report.tex                текст отчёта (LaTeX, ГОСТ 7.32-2017)
tests/                           тесты признаков, разбиения, Pipeline, метрик и формата отчёта
notebooks/                       только для просмотра, логика в src/
data/raw, data/processed         данные (в Git не попадают)
```

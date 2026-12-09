# glass-type

Идентификация типа стекла по показателю преломления и химическому составу,
UCI Glass Identification (214 образцов, 6 классов). Задача 2, вариант 16.

## Запуск

Команды:

```bash
uv sync                           # окружение по uv.lock (Python 3.14)
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
uv run python -m glass_type.train --config configs/default.toml   # всё, включая report.pdf
```

Последняя команда читает данные, проверяет sha256, делит выборку, подбирает гиперпараметры,
обучает и сравнивает модели, считает метрики, матрицы ошибок, ROC и PR, пишет таблицы и графики
в `data/processed/` и в конце собирает `report/report.pdf` (XeLaTeX, ГОСТ 7.32-2017).
Время работы около 4 минут на 4 ядрах. Только отчёт из сохранённых результатов:
`uv run python -m glass_type.report`.

Для сборки отчёта нужны `latexmk` и XeLaTeX (TeX Live: `texlive-xetex`, `texlive-lang-cyrillic`,
`texlive-latex-extra`) и шрифт Liberation Serif. Отчёт читает только `data/processed/metrics.json`:
таблицы и числа подставляются из него в `report/generated/`, вручную в `report.tex` не набираются.
Производные файлы (`data/processed/*`, `report/generated/`, `report/build/`, `report/report.pdf`)
можно удалить и получить заново той же командой.

## Данные

Источник: UCI Glass Identification, https://archive.ics.uci.edu/dataset/42/glass+identification.
Сервер UCI недоступен из среды, где собирался проект, поэтому `configs/default.toml` указывает
на копию `glass.data` без столбца Id (те же 214 строк и метки), sha256 зафиксирован в конфиге.
Загрузчик принимает и исходный `glass.data` с UCI (11 столбцов), тогда Id удаляется.
Признаки: RI (безразмерный), Na, Mg, Al, Si, K, Ca, Ba, Fe — % масс. соответствующего оксида.
Класс 4 в выборке отсутствует.

## Постановка

* Цель: тип стекла (1, 2, 3, 5, 6, 7). Основная метрика, выбранная заранее: macro-F1.
* Разбиение: стратифицированно 25 % в тест (используется один раз), 75 % — обучение.
* CV на обучающей части: RepeatedStratifiedKFold, 5 фолдов × 10 повторов (поиск — 5 × 3).
* Модели: Dummy, логистическая регрессия, kNN, SVM (RBF) со StandardScaler внутри Pipeline,
  а также дерево, случайный лес и HistGradientBoosting без масштабирования.
* Подбор: GridSearchCV (компактные сетки), RandomizedSearchCV для бустинга.

## Структура

```
pyproject.toml, uv.lock     зависимости и их точные версии (Python 3.14)
AGENTS.md                   правила проекта для агента
configs/default.toml        источник и sha256 данных, разбиение, CV, сетки кривых, seed
src/glass_type/data.py      загрузка и проверка данных, удаление Id
src/glass_type/model.py     Pipeline моделей, пространства поиска, разбиение, метрики, ROC
src/glass_type/train.py     единая точка входа: подбор, CV, кривые, тест, графики, metrics.json
src/glass_type/report.py    числа и таблицы из metrics.json, сборка report.pdf
report/report.tex           текст отчёта (LaTeX, ГОСТ 7.32-2017)
tests/                      данные и Id, разбиение без утечки, Pipeline, AUC, формат чисел
notebooks/                  только для просмотра, логика в src/
data/raw, data/processed    данные и результаты (в Git не попадают)
```

`data/processed/metrics.json` содержит commit, sha256 данных, разбиение (номера тестовых
образцов), конфигурацию, seed и число запусков, версии библиотек, платформу, команду, а также
результаты поиска, метрики CV по каждому разбиению, метрики теста, матрицы ошибок и кривые.
`table.md` — итоговая таблица, строится только из `metrics.json`.

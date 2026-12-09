# grid-stability

Снижение размерности и кластеризация параметров четырёхузловой электрической сети,
UCI Electrical Grid Stability Simulated Data (10 000 расчётов). Задача 3, вариант 11:
«Скрытые режимы устойчивости электрической сети».

## Запуск

```bash
uv sync                           # окружение по uv.lock (Python 3.14)
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
uv run python -m grid_stability.train --config configs/default.toml   # всё, включая report.pdf
```

Последняя команда скачивает данные (если их нет в `data/raw/`), проверяет sha256, проводит
аудит, делит расчёты на обучение и контроль, строит PCA (центрирование и стандартизация),
FactorAnalysis, сравнивает KMeans, AgglomerativeClustering (Ward) и DBSCAN, рисует графики,
пишет `data/processed/metrics.json` и `table.md` и в конце собирает `report/report.pdf`
(XeLaTeX, ГОСТ 7.32-2017). Только отчёт из сохранённых результатов:
`uv run python -m grid_stability.report`.

Для сборки отчёта нужны `latexmk` и XeLaTeX (TeX Live: `texlive-xetex`, `texlive-lang-cyrillic`,
`texlive-latex-extra`) и шрифт Liberation Serif (иначе берётся CMU Serif). Отчёт читает только
`data/processed/metrics.json` и рисунки: числа и таблицы пишутся в `report/generated/`,
рисунки копируются в `report/figures/`. Поэтому папку `report/` можно целиком загрузить
в Overleaf (компилятор XeLaTeX) и собрать там. Производные файлы (`data/processed/*`,
`report/generated/`, `report/figures/`, `report/build/`, `report/report.pdf`) можно удалить
и получить заново той же командой.

## Данные

Источник: UCI Electrical Grid Stability Simulated Data,
https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data
(файл `Data_for_UCI_named.csv`). Сервер UCI недоступен из среды, где собирался проект, поэтому
`configs/default.toml` указывает на копию этого файла на GitHub. В конфиге зафиксированы
два sha256: копии (концы строк LF) и исходного файла UCI (CRLF). После удаления `\r`
содержимое совпадает, и загрузчик принимает оба.

| признак | смысл | единицы |
|---|---|---|
| tau1–tau4 | время реакции участника (1 — производитель, 2–4 — потребители) | с |
| p2–p4 | номинальная мощность потребителей (отрицательная) | с^-2 |
| g1–g4 | коэффициент, пропорциональный ценовой эластичности | с^-1 |
| p1 | мощность производителя, p1 = \|p2 + p3 + p4\| — исключён | с^-2 |
| stab | наибольшая вещественная часть корня характеристического уравнения | с^-1 |
| stabf | метка stable/unstable (stab < 0 / > 0) | — |

stab и stabf не входят в признаки PCA, FA и кластеризации.

## Постановка

* Разбиение: 75 % расчётов — обучение, 25 % — отложенный контроль (`seed = 0`).
* PCA на всей обучающей части (7 500 строк) после центрирования и после стандартизации,
  ошибка `PCA.inverse_transform` на контроле при r от 1 до 11, бутстреп и перестановки столбцов.
* FactorAnalysis с 2, 3 и 5 факторами на 2 000 строках обучения (те же 11 признаков):
  нагрузки, `noise_variance_`, `score` на контроле.
* KMeans, Ward и DBSCAN на одной подвыборке 1 200 расчётов в первых 4 PCA-координатах после
  стандартизации, K от 2 до 6 по силуэту и устойчивости (ARI), eps по графику k-расстояния.
* Только после этого: состав групп по stabf, проекция stab на компоненты, t-SNE на 1 000.

## Структура

```
pyproject.toml, uv.lock       зависимости и их точные версии (Python 3.14)
AGENTS.md                     правила проекта для агента
configs/default.toml          источник и sha256 данных, разбиение, размеры подвыборок, seed
src/grid_stability/data.py    загрузка, проверка, аудит, исключение p1
src/grid_stability/model.py   масштабирование, PCA, FA, кластеризация и её метрики
src/grid_stability/train.py   единая точка входа: расчёты, рисунки, metrics.json
src/grid_stability/report.py  числа и таблицы из metrics.json, сборка report.pdf
report/report.tex             текст отчёта (LaTeX, ГОСТ 7.32-2017)
tests/                        данные и p1, разбиение, ошибка PCA, метрики кластеров, формат чисел
notebooks/                    только для просмотра, логика в src/
data/raw, data/processed      данные и результаты (в Git не попадают)
```

`data/processed/metrics.json` содержит commit, sha256 данных, разбиение (номера контрольных
расчётов), номера подвыборки кластеризации, конфигурацию, seed и число повторов, версии
библиотек, платформу, команду и все результаты. `table.md` строится только из `metrics.json`.

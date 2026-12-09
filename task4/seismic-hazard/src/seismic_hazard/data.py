"""Загрузка UCI Seismic Bumps (ARFF) и проверка данных.

Каждая строка --- смена в одной из двух лав польской угольной шахты. Все входные величины
описывают предыдущую смену (оценки опасности, энергия и число импульсов геофона, число и
энергия толчков). Цель `hazard` = 1, если в следующую смену произошёл толчок с энергией
больше 10^4 Дж.
"""

import hashlib
import io
import urllib.request
from pathlib import Path

import pandas as pd

CATEGORICAL = ["seismic", "seismoacoustic", "shift", "ghazard"]
NUMERIC = [
    "genergy",
    "gpuls",
    "gdenergy",
    "gdpuls",
    "nbumps",
    "nbumps2",
    "nbumps3",
    "nbumps4",
    "nbumps5",
    "nbumps6",
    "nbumps7",
    "nbumps89",
    "energy",
    "maxenergy",
]
COLUMNS = [
    "seismic",
    "seismoacoustic",
    "shift",
    "genergy",
    "gpuls",
    "gdenergy",
    "gdpuls",
    "ghazard",
    *NUMERIC[4:],
    "class",
]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "hazard"
# Категории оценок опасности: a --- нет опасности, b --- низкая, c --- высокая, d --- опасное
# состояние; смена W --- добычная, N --- подготовительная.
CATEGORIES = {
    "seismic": ["a", "b", "c", "d"],
    "seismoacoustic": ["a", "b", "c", "d"],
    "shift": ["W", "N"],
    "ghazard": ["a", "b", "c", "d"],
}
# Величины, которые измеряются энергией сейсмических событий, Дж.
ENERGY = ["genergy", "energy", "maxenergy"]
UNITS = {
    "genergy": "Дж",
    "gpuls": "имп.",
    "gdenergy": "%",
    "gdpuls": "%",
    "energy": "Дж",
    "maxenergy": "Дж",
    **{c: "шт." for c in NUMERIC if c.startswith("nbumps")},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(data_cfg, root="."):
    """Скачивает файл в data/raw, если его нет, и проверяет sha256."""
    path = Path(root) / data_cfg["raw_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(data_cfg["url"]) as r:
            path.write_bytes(r.read())
    if sha256(path) != data_cfg["sha256"]:
        raise ValueError(f"sha256 файла {path} не совпадает с конфигурацией")
    return path


def parse_arff(text):
    """Секция @data ARFF-файла в таблицу; заголовок проверяется по списку атрибутов."""
    lines = [ln.strip() for ln in text.splitlines()]
    attrs = [ln.split()[1] for ln in lines if ln.lower().startswith("@attribute")]
    if attrs != COLUMNS:
        raise ValueError(f"неожиданные атрибуты ARFF: {attrs}")
    start = next(i for i, ln in enumerate(lines) if ln.lower() == "@data") + 1
    body = "\n".join(ln for ln in lines[start:] if ln and not ln.startswith("%"))
    df = pd.read_csv(io.StringIO(body), header=None, names=COLUMNS)
    df = df.rename(columns={"class": TARGET})
    df[TARGET] = df[TARGET].astype(int)
    for c in NUMERIC:
        df[c] = df[c].astype(float)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    return df


def load(path):
    df = parse_arff(Path(path).read_text(encoding="utf-8"))
    if df[FEATURES].isna().any().any():
        raise ValueError("в признаках есть пропуски")
    if sorted(df[TARGET].unique()) != [0, 1]:
        raise ValueError("цель должна быть бинарной")
    for c in CATEGORICAL:
        bad = set(df[c]) - set(CATEGORIES[c])
        if bad:
            raise ValueError(f"неизвестные категории {c}: {bad}")
    return df

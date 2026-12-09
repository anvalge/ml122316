"""Загрузка UCI Glass Identification и проверка данных.

Признаки: показатель преломления RI и массовые доли оксидов (% масс.). Номер образца (Id)
признаком не является и удаляется. Класс 4 (стекло окон автомобилей, не флоат) описан в
документации, но в выборке отсутствует: остаются шесть классов.
"""

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

FEATURES = ["RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe"]
TARGET = "Type"
CLASSES = [1, 2, 3, 5, 6, 7]
CLASS_NAMES = {
    1: "окна зданий, флоат",
    2: "окна зданий, не флоат",
    3: "окна автомобилей, флоат",
    5: "тара",
    6: "посуда",
    7: "фары",
}
UNITS = {"RI": "", **{f: "% масс." for f in FEATURES[1:]}}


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


def parse(df):
    """Таблица без заголовка: [Id,] RI, Na, ..., Fe, Type. Id удаляется."""
    if df.shape[1] == len(FEATURES) + 2:
        df = df.iloc[:, 1:]
    if df.shape[1] != len(FEATURES) + 1:
        raise ValueError(f"ожидалось {len(FEATURES) + 1} столбцов, получено {df.shape[1]}")
    df = df.copy()
    df.columns = [*FEATURES, TARGET]
    df[TARGET] = df[TARGET].astype(int)
    return df.reset_index(drop=True)


def load(path):
    df = parse(pd.read_csv(path, header=None))
    if df[FEATURES].isna().any().any():
        raise ValueError("в признаках есть пропуски")
    if sorted(df[TARGET].unique()) != CLASSES:
        raise ValueError(f"неожиданные классы: {sorted(df[TARGET].unique())}")
    return df

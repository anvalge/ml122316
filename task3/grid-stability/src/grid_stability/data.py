"""Загрузка UCI Electrical Grid Stability Simulated Data и аудит данных.

Каждая строка --- отдельный расчёт модели четырёхузловой сети (звезда: производитель 1,
потребители 2--4). Входные параметры: время реакции tau, с; номинальная мощность p, с^-2
(p > 0 --- производство, p < 0 --- потребление); коэффициент ценовой эластичности g, с^-1.
p1 = |p2 + p3 + p4| вычисляется из остальных и в признаки не входит. stab (наибольшая
вещественная часть корня характеристического уравнения, с^-1) и метка stabf --- результаты
расчёта, используются только после построения пространства без учителя.
"""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

TAU = ["tau1", "tau2", "tau3", "tau4"]
POWER = ["p2", "p3", "p4"]
GAMMA = ["g1", "g2", "g3", "g4"]
FEATURES = TAU + POWER + GAMMA
DERIVED = "p1"
STAB = "stab"
LABEL = "stabf"
COLUMNS = ["tau1", "tau2", "tau3", "tau4", "p1", "p2", "p3", "p4", "g1", "g2", "g3", "g4"]
COLUMNS += [STAB, LABEL]
UNITS = {**{c: "с" for c in TAU}, **{c: "с^-2" for c in POWER + [DERIVED]}}
UNITS |= {**{c: "с^-1" for c in GAMMA}, STAB: "с^-1"}
# Диапазоны из описания набора данных
RANGES = {**{c: (0.5, 10.0) for c in TAU}, **{c: (-2.0, -0.5) for c in POWER}}
RANGES |= {c: (0.05, 1.0) for c in GAMMA}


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
    allowed = data_cfg["sha256"]
    allowed = [allowed] if isinstance(allowed, str) else allowed
    if sha256(path) not in allowed:
        raise ValueError(f"sha256 файла {path} не совпадает с конфигурацией")
    return path


def load(path):
    df = pd.read_csv(path)
    if list(df.columns) != COLUMNS:
        raise ValueError(f"неожиданные столбцы: {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError("в данных есть пропуски")
    if set(df[LABEL]) != {"stable", "unstable"}:
        raise ValueError("неожиданные метки stabf")
    return df


def p1_residual(df):
    """Наибольшее отклонение p1 от |p2 + p3 + p4|: проверка, что p1 производный."""
    return float(np.max(np.abs(df[DERIVED] - (df[POWER].sum(axis=1)).abs())))


def audit(df):
    """Сводка по каждому признаку: диапазон, пропуски, выход за паспортный диапазон."""
    rows = {}
    for c in FEATURES + [DERIVED, STAB]:
        x = df[c]
        z = (x - x.mean()) / x.std()
        lo, hi = RANGES.get(c, (None, None))
        rows[c] = {
            "unit": UNITS[c],
            "min": float(x.min()),
            "max": float(x.max()),
            "mean": float(x.mean()),
            "std": float(x.std()),
            "n_unique": int(x.nunique()),
            "n_missing": int(x.isna().sum()),
            "n_out_of_range": None if lo is None else int(((x < lo) | (x > hi)).sum()),
            "n_abs_z_gt_3": int((z.abs() > 3).sum()),
            "range": None if lo is None else [lo, hi],
        }
    constant = [c for c in FEATURES if df[c].nunique() <= 1]
    return {
        "features": rows,
        "constant_columns": constant,
        "n_duplicates": int(df.duplicated().sum()),
        "label_counts": {k: int(v) for k, v in df[LABEL].value_counts().items()},
        "p1_residual": p1_residual(df),
        "stab_label_consistent": bool(((df[STAB] > 0) == (df[LABEL] == "unstable")).all()),
    }

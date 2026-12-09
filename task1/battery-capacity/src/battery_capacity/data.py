"""Загрузка NASA PCoE Battery Data Set и признаки разрядных циклов.

Признаки считаются на участке разряда под нагрузкой (ток разряда больше LOAD_CURRENT_A);
после отключения нагрузки напряжение восстанавливается, и эти точки в признаки не входят.
"""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

LOAD_CURRENT_A = 1.0  # порог |I|, А: отличает разряд под нагрузкой от паузы
FEATURES = ["t_dis_s", "V_mean_V", "I_mean_A", "T_max_C", "V_min_V", "V_max_V"]
TARGET = "capacity_Ah"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(data_cfg, root="."):
    """Скачивает архив NASA, извлекает .mat в data/raw и проверяет sha256 каждого файла."""
    raw = Path(root) / data_cfg["raw_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    expected = data_cfg["mat_sha256"]
    missing = [b for b in expected if not (raw / f"{b}.mat").exists()]
    if missing:
        with urllib.request.urlopen(data_cfg["url"]) as r:
            blob = r.read()
        if hashlib.sha256(blob).hexdigest() != data_cfg["archive_sha256"]:
            raise ValueError("sha256 архива не совпадает с конфигурацией")
        with zipfile.ZipFile(io.BytesIO(blob)) as outer:
            inner = zipfile.ZipFile(io.BytesIO(outer.read(data_cfg["inner_zip"])))
            for b in missing:
                (raw / f"{b}.mat").write_bytes(inner.read(f"{b}.mat"))
    for b, h in expected.items():
        if sha256(raw / f"{b}.mat") != h:
            raise ValueError(f"sha256 файла {b}.mat не совпадает с конфигурацией")
    return {b: str(raw / f"{b}.mat") for b in expected}


def cycle_features(d):
    """Признаки одного разрядного цикла (словарь полей NASA) в единицах СИ/°C."""
    t = np.asarray(d["Time"], float)
    v = np.asarray(d["Voltage_measured"], float)
    i = -np.asarray(d["Current_measured"], float)  # ток разряда положителен
    temp = np.asarray(d["Temperature_measured"], float)
    on = i > LOAD_CURRENT_A
    if on.sum() < 3:
        raise ValueError("в цикле нет участка разряда под нагрузкой")
    idx = np.flatnonzero(on)
    seg = slice(idx[0], idx[-1] + 1)
    return {
        "t_dis_s": float(t[idx[-1]] - t[idx[0]]),
        "V_mean_V": float(v[seg].mean()),
        "I_mean_A": float(i[seg].mean()),
        "T_max_C": float(temp[seg].max()),
        "V_min_V": float(v[seg].min()),
        "V_max_V": float(v[seg].max()),
    }


def load_battery(path, name):
    """Таблица разрядных циклов одного аккумулятора: cycle (1, 2, ...), признаки, ёмкость."""
    cycles = loadmat(path, simplify_cells=True)[name]["cycle"]
    rows = []
    for c in cycles:
        if c["type"] != "discharge":
            continue
        row = {"battery": name, "cycle": len(rows) + 1}
        row.update(cycle_features(c["data"]))
        row["ambient_C"] = float(c["ambient_temperature"])
        row[TARGET] = float(c["data"]["Capacity"])
        rows.append(row)
    return pd.DataFrame(rows)


def load_all(paths):
    return pd.concat([load_battery(p, b) for b, p in paths.items()], ignore_index=True)


def add_physical(df):
    """Физически мотивированный признак: заряд по току, Q = I·t/3600, А·ч."""
    out = df.copy()
    out["Q_cc_Ah"] = out["I_mean_A"] * out["t_dis_s"] / 3600.0
    return out

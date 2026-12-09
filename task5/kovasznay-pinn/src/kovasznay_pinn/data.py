"""Точное решение Коваснея и воспроизводимая генерация точек.

Течение Коваснея (Kovasznay, 1948) — точное решение стационарных несжимаемых уравнений
Навье—Стокса:
    u = 1 - exp(lam x) cos(2 pi y),
    v = lam / (2 pi) exp(lam x) sin(2 pi y),
    p = (1 - exp(2 lam x)) / 2,
    lam = Re/2 - sqrt(Re^2/4 + 4 pi^2).
Измерений нет: эталон и граничные значения берутся из этих формул. Генератор и его параметры
(configs/default.toml) — часть набора данных; результат сохраняется в CSV с контролем sha256.
"""

import hashlib
import math
from pathlib import Path

import numpy as np

SPLITS = ["train_interior", "train_boundary", "val_interior", "val_boundary", "test"]
COLUMNS = ["split", "x", "y", "u", "v", "p"]


def lam(re):
    """Параметр lambda решения Коваснея."""
    return re / 2 - math.sqrt(re**2 / 4 + 4 * math.pi**2)


def exact(x, y, re, xp=np):
    """Точные u, v, p; xp — numpy или torch (для проверки невязки через autograd)."""
    la = lam(re)
    e = xp.exp(la * x)
    u = 1 - e * xp.cos(2 * math.pi * y)
    v = la / (2 * math.pi) * e * xp.sin(2 * math.pi * y)
    p = 0.5 * (1 - xp.exp(2 * la * x))
    return u, v, p


def sample_interior(rng, n, box):
    x0, x1, y0, y1 = box
    return np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])


def sample_boundary(rng, n, box):
    """Равномерно по периметру прямоугольника."""
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    s = rng.uniform(0, 2 * (w + h), n)
    pts = np.empty((n, 2))
    for i, t in enumerate(s):
        if t < w:
            pts[i] = (x0 + t, y0)
        elif t < w + h:
            pts[i] = (x1, y0 + t - w)
        elif t < 2 * w + h:
            pts[i] = (x1 - (t - w - h), y1)
        else:
            pts[i] = (x0, y1 - (t - 2 * w - h))
    return pts


def grid(n, box):
    """Равномерная сетка n x n, включая границу; возвращает точки (n*n, 2)."""
    x0, x1, y0, y1 = box
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n), indexing="xy")
    return np.column_stack([gx.ravel(), gy.ravel()])


def box_of(cfg):
    p = cfg["problem"]
    return (p["x_min"], p["x_max"], p["y_min"], p["y_max"])


def generate(cfg):
    """Все наборы точек: обучение, валидация (ранняя остановка), тестовая сетка."""
    d, box, re = cfg["data"], box_of(cfg), cfg["problem"]["re"]
    rng = np.random.default_rng(cfg["seed"])
    parts = {
        "train_interior": sample_interior(rng, d["n_interior"], box),
        "train_boundary": sample_boundary(rng, d["n_boundary"], box),
        "val_interior": sample_interior(rng, d["n_val_interior"], box),
        "val_boundary": sample_boundary(rng, d["n_val_boundary"], box),
        "test": grid(d["test_grid"], box),
    }
    rows = []
    for name in SPLITS:
        pts = parts[name]
        u, v, p = exact(pts[:, 0], pts[:, 1], re)
        for (x, y), a, b, c in zip(pts, u, v, p):
            rows.append(f"{name},{x:.17g},{y:.17g},{a:.17g},{b:.17g},{c:.17g}")
    return ",".join(COLUMNS) + "\n" + "\n".join(rows) + "\n"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_raw(cfg):
    """Создать (или проверить) файл точек; вернуть путь и sha256."""
    path = Path(cfg["data"]["raw_file"])
    text = generate(cfg)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    digest = sha256(path)
    expected = cfg["data"].get("sha256", "")
    if expected and digest != expected:
        raise ValueError(f"sha256 данных {digest} не совпадает с конфигом {expected}")
    return path, digest


def load(path):
    """Прочитать CSV в словарь split -> массив (n, 5): x, y, u, v, p."""
    out = {s: [] for s in SPLITS}
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if lines[0].split(",") != COLUMNS:
        raise ValueError("неожиданные столбцы файла точек")
    for line in lines[1:]:
        name, *vals = line.split(",")
        out[name].append([float(t) for t in vals])
    return {k: np.array(v) for k, v in out.items()}

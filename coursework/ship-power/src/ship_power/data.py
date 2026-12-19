"""Загрузка сводной таблицы датчиков судна и приведение её к минутному шагу."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from .common import AUD, FEATURES, ROOT, TARGETS

# Соответствие названий каналов и переменных модели.
COLUMNS = {
    "Main Engine Fuel Load %": "fuel_load",
    "Main Engine Fuel Oil Inlet Mass Flow": "fuel",
    "Main Engine Rotational Speed": "me_rpm",
    "Main Engine Scavenging Air Pressure": "scav_p",
    "Main Engine Turbocharger Rotational Speed": "tc_rpm",
    "Vessel External Conditions Eastward Sea Water Velocity(MB)": "cur_e_mb",
    "Vessel External Conditions Eastward Sea Water Velocity(S)": "cur_e",
    "Vessel External Conditions Eastward Wind Velocity": "wind_e",
    "Vessel External Conditions Northward Sea Water Velocity(MB)": "cur_n_mb",
    "Vessel External Conditions Northward Sea Water Velocity(S)": "cur_n",
    "Vessel External Conditions Northward Wind Velocity": "wind_n",
    "Vessel External Conditions Sea Water Temperature": "sst",
    "Vessel External Conditions Swell Significant Height": "swell_h",
    "Vessel External Conditions Wave Period": "wave_t",
    "Vessel External Conditions Wave Significant Height(MB)": "wave_h_mb",
    "Vessel External Conditions Wave Significant Height(S)": "wave_h",
    "Vessel External Conditions Wave True Angle": "wave_dir",
    "Vessel External Conditions Wind Relative Angle": "wind_rel_dir",
    "Vessel External Conditions Wind Relative Speed": "wind_rel",
    "Vessel External Conditions Wind True Angle": "wind_dir_mb",
    "Vessel External Conditions Wind True Speed": "wind_mb",
    "Vessel Hull Aft Draft": "draft_aft",
    "Vessel Hull Fore Draft": "draft_fore",
    "Vessel Hull Heading True Angle": "heading",
    "Vessel Hull Heading Turn Rate": "turn_rate",
    "Vessel Hull MidP Draft": "draft_midp",
    "Vessel Hull MidS Draft": "draft_mids",
    "Vessel Hull Over Ground Speed": "sog",
    "Vessel Hull Relative To Transducer Water Depth": "depth",
    "Vessel Hull Through Water Longitudinal Speed": "stw",
    "Vessel Propeller Shaft Mechanical Energy": "shaft_energy",
    "Vessel Propeller Shaft Mechanical Power": "power",
    "Vessel Propeller Shaft Revolutions": "shaft_revs",
    "Vessel Propeller Shaft Rotational Speed": "shaft_rpm",
    "Vessel Propeller Shaft Thrust Force": "thrust",
    "Vessel Propeller Shaft Torque": "torque",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


WEATHER = FEATURES + ["current", "wind_load", "wave_energy", "wave_direction"]


def check_inputs():
    cfg = tomllib.loads((ROOT / "configs/default.toml").read_text())
    raw = ROOT / cfg["data"]["raw_file"]
    noon = raw.parent / "noon"
    for path, digest in [
        (raw, cfg["data"]["sha256"]),
        *((noon / k, v) for k, v in cfg["noon"].items()),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует исходный файл {path}. См. README.md")
        if sha256(path) != digest:
            raise ValueError(f"Ошибка SHA256 для {path}")
    if {p.name for p in noon.glob("*.csv")} != set(cfg["noon"]):
        raise ValueError("Проверьте состав журналов")
    return raw


def add_features(m: pd.DataFrame) -> pd.DataFrame:
    rel = np.deg2rad(m["wind_rel_dir"])
    out = m.assign(
        wind_head=m["wind_rel"] * np.cos(rel) - m["stw"],
        wind_cross=(m["wind_rel"] * np.sin(rel)).abs(),
        wave_cos=np.cos(np.deg2rad(m["wave_dir"] - m["heading"])),
        current=m["sog"] - m["stw"],
    )
    return out


def eligible(d):
    return (d.stw >= 6) & (d.turn_rate.abs() <= 5) & np.isfinite(d[WEATHER]).all(axis=1)


def prepare():
    raw = check_inputs()
    AUD.mkdir(parents=True, exist_ok=True)
    slow = ["sst", "swell_h", "wave_t", "wave_h_mb", "wave_h", "wave_dir"]
    fast = [
        "stw",
        "sog",
        "wind_rel",
        "wind_rel_dir",
        "heading",
        "turn_rate",
        "power",
        "fuel",
        "me_rpm",
        "torque",
        "shaft_rpm",
    ]
    names = ["timestamp"] + [k for k, v in COLUMNS.items() if v in slow + fast]
    chunks = []
    parts = []
    for block in pd.read_csv(raw, usecols=names, chunksize=250000):
        z = block.rename(columns=COLUMNS)
        z.index = pd.to_datetime(z.timestamp, format="ISO8601", utc=True)
        parts.append(z[slow].dropna(how="all"))
        chunks.append(z[fast].dropna(how="all").astype("float32"))
    h = pd.concat(parts)
    q = pd.concat(chunks)
    del chunks
    assert q.index.is_monotonic_increasing
    m = q.drop(columns=["wind_rel_dir", "heading"]).resample("min").mean()
    for col in ["wind_rel_dir", "heading"]:
        r = np.deg2rad(q[col].dropna())
        m[col] = (
            np.degrees(
                np.arctan2(np.sin(r).resample("min").mean(), np.cos(r).resample("min").mean())
            )
            % 360
        )
    m["me_rpm_std"] = q.me_rpm.resample("min").std()
    m["n_obs"] = q.power.resample("min").count().reindex(m.index, fill_value=0)
    for col in slow:
        v = h[col].dropna().sort_index()
        assert v.groupby(level=0).nunique().max() == 1
        v = v[~v.index.duplicated()]
        m[col] = v.reindex(m.index, method="ffill", tolerance=pd.Timedelta(hours=3))
    m = add_features(m)
    m["wind_load"] = m.wind_rel**2 * np.cos(np.deg2rad(m.wind_rel_dir))
    m["wave_energy"] = m.wave_h_mb**2
    m["wave_direction"] = m.wave_h**2 * m.wave_cos
    m["week"] = ((m.index - pd.Timestamp("2024-01-01", tz="UTC")).days // 7) + 1
    m[["me_rpm", "sog", "shaft_rpm", "torque", "turn_rate", "n_obs", "me_rpm_std"]].to_parquet(
        AUD / "minutes.parquet"
    )
    d = m.loc[eligible(m)].copy()
    d["steady"] = (d.power >= 100) & (d.n_obs >= 3) & (d.me_rpm_std <= 2) & d.fuel.notna()
    d[["week", *WEATHER, *TARGETS, "steady"]].to_parquet(AUD / "inputs.parquet")

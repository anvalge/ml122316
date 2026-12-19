from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUD = ROOT / "data" / "processed"
WINDOWS = [(13, 26), (26, 39), (39, 53)]
TARGETS = ["power", "fuel"]
FEATURES = [
    "stw",
    "wind_head",
    "wind_cross",
    "wave_h_mb",
    "wave_h",
    "swell_h",
    "wave_t",
    "wave_cos",
    "sst",
]

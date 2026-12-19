"""Оценка вклада ветра и волнения на одинаковых временных интервалах."""

import numpy as np
import pandas as pd

from .common import AUD, FEATURES, WINDOWS
from .mixtures import OUT, metrics
from .sequential import slopes
from .weather_only import START, compare, design, fit_predict, labels


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    x = design(d[FEATURES])["phys15"]
    parts = {
        "speed": x[["cube"]],
        "wind": x[["cube", "air"]],
        "waves": x[["cube", "sea", "front"]],
        "both": x,
    }
    frames = []
    for end, stop in WINDOWS:
        h = labels(d, START + pd.Timedelta(weeks=end))
        frames.append(fit_predict(parts, h, d.index[d.week.between(end + 1, stop)]))
    b = d[d.steady & (d.week > 13)]
    p = pd.concat(frames).loc[b.index]
    rows = [
        {"model": k, **metrics(b.power, p[k]), **compare(b.power, p[k], p.speed, b.week)} for k in p
    ]
    check = pd.read_csv(AUD / "weather_scores.csv").query(
        "mode=='blocks' and group=='steady' and method=='phys15'"
    )
    np.testing.assert_allclose(rows[-1]["rmse"], check.rmse.item())
    pd.DataFrame(rows).to_csv(OUT / "ablation.csv", index=False)
    pd.DataFrame([slopes(b)]).to_csv(OUT / "exponent.csv", index=False)

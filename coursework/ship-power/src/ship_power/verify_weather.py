"""Проверка подменой данных и независимым решением задачи наименьших квадратов."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .weather_only import AUD, FEATURES, START, WINDOWS, design, fit_predict, labels, run


def main():
    d = pd.read_parquet(AUD / "inputs.parquet")
    preds, _ = run(d)
    f = preds["blocks"]
    z = d[FEATURES].astype(float)
    head = z.wind_head + z.stw

    def avg(a):
        return a.rolling("900s").mean()

    v = avg(z.stw)
    x = pd.concat(
        [
            v**3,
            v * avg(head * (head**2 + z.wind_cross**2) ** 0.5),
            v * avg(z.wave_h_mb**2),
            v * avg((1 + z.wave_cos) * z.wave_h**2),
        ],
        axis=1,
    )
    betas = []
    for end, stop in WINDOWS:
        bound = START + pd.Timedelta(weeks=end)
        idx = d.index[d.week.between(end + 1, stop)]
        poison = d.copy()
        poison.loc[bound - pd.Timedelta(hours=3) :, ["power", "fuel"]] = -9999
        poison.loc[bound - pd.Timedelta(hours=3) :, "steady"] = False
        cut = idx[len(idx) // 2]
        poison.loc[poison.index > cut, FEATURES] = 0
        sub = idx[idx <= cut]
        check = fit_predict(design(poison[FEATURES]), labels(poison, bound), sub)
        np.testing.assert_allclose(check, f.loc[sub, check.columns], atol=1e-7)
        if end == 13:
            np.testing.assert_allclose(preds["frozen"].loc[sub], check, atol=1e-7)
        train = d.index[d.index < bound - pd.Timedelta(minutes=180)][::5]
        train = train[d.loc[train, "steady"].to_numpy()]
        sol = lsq_linear(
            x.loc[train].values,
            d.loc[train, "power"].values.astype(float),
            bounds=(0, np.inf),
            method="bvls",
        )
        assert sol.success
        beta = sol.x
        betas.append([end, *beta])
        np.testing.assert_allclose(
            np.maximum(0, x.loc[idx].values @ beta), f.loc[idx, "phys15"], atol=1e-6
        )
        if end == 13:
            np.testing.assert_allclose(
                np.maximum(0, x.loc[f.index].values @ beta), preds["frozen"].phys15, atol=1e-6
            )
    w = pd.read_csv(AUD / "weather_weekly.csv")
    for row in pd.read_csv(AUD / "weather_scores.csv").query("group=='steady'").itertuples():
        s = w[(w["mode"] == row.mode) & (w.method == row.method)]
        assert s.n.sum() == row.n
        np.testing.assert_allclose(np.sqrt(np.average(s.rmse**2, weights=s.n)), row.rmse)
    t = pd.DataFrame(betas, columns=["end", "cube", "air", "sea", "front"])
    print(t)
    t.to_csv(AUD / "weather_coefficients.csv", index=False)


if __name__ == "__main__":
    main()

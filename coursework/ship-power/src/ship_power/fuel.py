import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .common import AUD, ROOT, WINDOWS


def read_noon():
    base = ROOT / "data/raw/noon"
    daily = pd.concat([pd.read_csv(x) for x in sorted(base.glob("*.csv"))])
    daily.index = pd.to_datetime(daily.Date, format="%d/%m/%Y", utc=True)
    assert daily.index.equals(pd.date_range("2024-01-01", "2024-12-31", tz="UTC"))
    return daily.rename(
        columns={
            "Mid Draft": "draft",
            "Displacement": "disp",
            "Consumption for Propulsion": "logfuel",
        }
    )


def metrics(y, p):
    e = p - y
    return {
        "n": len(y),
        "mae": e.abs().mean(),
        "bias": e.mean(),
        "rmse": np.sqrt((e**2).mean()),
        "wape": 100 * e.abs().sum() / y.sum(),
        "mape": 100 * (e.abs() / y).mean(),
    }


def daily(d):
    j = read_noon()
    scores = []
    rows = []
    for hour in (0, 12, 24):
        day = (d.index - pd.Timedelta(hours=hour)).normalize() + pd.Timedelta(days=1)
        cols = ["stw", "wind_head", "wind_cross", "wave_h_mb", "swell_h", "current", "sst"]
        ext = cols + ["cube", "speed_sd", "height_sq"]
        g = d.groupby(day)
        a = g[cols].mean().join(j.logfuel)
        a["cube"] = d.stw.astype(float).pow(3).groupby(day).mean()
        a["height_sq"] = d.wave_h_mb.astype(float).pow(2).groupby(day).mean()
        a["speed_sd"] = g.stw.std()
        a = a[(g.size() >= 1380) & (a.logfuel > 0)].copy()
        origin = pd.Timestamp("2024-01-01", tz="UTC")
        a["week"] = (a.index - origin).days // 7 + 1
        pred = []
        for end, stop in WINDOWS:
            boundary = origin + pd.Timedelta(weeks=end)
            train = a[a.index + pd.Timedelta(hours=hour + 48) < boundary]
            test = a[(a.week > end) & (a.week <= stop)].copy()
            assert train.index.max() + pd.Timedelta(hours=hour + 48) < boundary
            for key, features in [
                ("speed", ["stw"]),
                ("original", cols),
                ("extended", ext),
                ("recent", cols),
                ("both", ext),
            ]:
                w = np.ones(len(train))
                if key in ["recent", "both"]:
                    w = np.exp2((train.index - train.index.max()).days.to_numpy() / 30)
                    w /= w.mean()
                scale = StandardScaler().fit(train[features], sample_weight=w)
                reg = Ridge(alpha=10).fit(
                    scale.transform(train[features]), train.logfuel, sample_weight=w
                )
                test[key] = reg.predict(scale.transform(test[features]))
            test["constant"] = train.logfuel.mean()
            pred.append(test)
        p = pd.concat(pred)
        for key in ["constant", "speed", "original"]:
            scores.append(
                {
                    "end_hour": hour,
                    "model": "weather" if key == "original" else key,
                    **metrics(p.logfuel, p[key]),
                }
            )
        for key in ["original", "extended", "recent", "both"]:
            rows.append(dict(hour=hour, method=key, **metrics(p.logfuel, p[key])))
    r = pd.DataFrame(rows)
    r.to_csv(AUD / "last_daily.csv", index=False)
    pd.DataFrame(scores).to_csv(AUD / "journal_model.csv", index=False)

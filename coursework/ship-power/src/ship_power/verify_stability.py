"""Независимая оценка, проверка изоляции и чувствительности."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .stability import (
    AUD,
    CORE,
    DAY,
    FEATURES,
    GAP,
    OUT,
    START,
    WAVE,
    WINDOWS,
    calibrate,
    features,
    fit_block,
    prequential,
    read_noon,
    run,
    stats,
)

KEYS = ["w_half", "w_mid", "j_half", "j_mid", "q_mid", "q_ensemble"]


def independent(d, x, end, stop):
    t = START + 7 * DAY * end
    tr = d.index[d.index < t - GAP][::5]
    train = tr[d.steady.loc[tr].values]
    b = x.loc[d.week.between(end + 1, stop)]
    assert train.max() + GAP < b.index.min()

    def solve(cols):
        return lsq_linear(
            x.loc[train, cols].values,
            d.loc[train, "power"].astype(float).values,
            bounds=(0, np.inf),
            method="bvls",
        ).x

    return solve(CORE), solve(WAVE)


def independent_predict(x, coefs):
    base, wave = coefs
    f = (x[CORE] @ base).clip(lower=0)
    w = (x[WAVE] @ wave).clip(lower=0)
    weight = (0.5 + x.alpha) / 2
    p = pd.DataFrame(index=x.index)
    for code, col in [("w", "weather"), ("j", "journal"), ("q", "verified")]:
        p[code + "_half"] = (f + x[col]) / 2
        p[code + "_mid"] = w * (1 - weight) + x[col] * weight
    return p


def isolation(d, j, x, prior, mode, end, stop, pred):
    boundary = START + 7 * DAY * end
    idx = d.index[d.week.between(end + 1, stop)]
    changed = d.copy()
    changed.loc[boundary - GAP :, ["power", "fuel"]] = -1e8
    changed.loc[boundary - GAP :, "steady"] = False
    poison = prior.copy()
    poison.loc[boundary - GAP :] = 1e8
    check, _ = fit_block(changed, x, end, stop)
    check, _ = calibrate(changed, poison, check, end)
    pd.testing.assert_frame_equal(pred.loc[idx], check)
    if mode == "blocks":
        cut = idx[len(idx) // 2]
        changed.loc[cut:, FEATURES] = 1
        changed.loc[cut:, "stw"] = 9
        altered = j.copy()
        altered.loc[cut.normalize() - 2 * DAY :, ["draft", "disp", "Fwd Draft", "Aft Draft"]] = 999
        z = features(changed, altered)
        pd.testing.assert_frame_equal(z.loc[z.index < cut], x.loc[x.index < cut])


def sensitivity(d, j, coefs, old):
    rows = []
    for scenario in [
        "speed+",
        "speed-",
        "height+",
        "height-",
        "reverse",
        "delay5",
        "delay7",
        "no_log",
    ]:
        v = d.copy()
        delay = 3
        log = j.copy()
        if scenario.startswith("speed"):
            change = 0.2 if scenario.endswith("+") else -0.2
            v["stw"] = v.stw.astype(float) + change
            v["wind_head"] = v.wind_head.astype(float) - change
        elif scenario.startswith("height"):
            v[["wave_h", "wave_h_mb", "swell_h"]] *= 1.1 if scenario.endswith("+") else 0.9
        elif scenario == "reverse":
            v["wave_cos"] = -v.wave_cos
        elif scenario.startswith("delay"):
            delay = int(scenario[-1])
        else:
            log = log.iloc[:0]
        # Модели зафиксированы, меняются только показания на входе.
        z = features(v, log, delay)
        for mode, coef in coefs.items():
            forecasts = []
            for (end, stop), beta in coef.items():
                sample = z.loc[d.week.between(end + 1, stop) & d.steady]
                forecasts.append(independent_predict(sample, beta))
            p = pd.concat(forecasts)
            for k in ["w_mid", "j_mid", "q_mid"]:
                if scenario in ("delay5", "delay7", "no_log") and k == "w_mid":
                    np.testing.assert_allclose(p[k], old[mode].loc[p.index, k], atol=1e-5)
                rows.append(
                    {
                        "mode": mode,
                        "case": scenario,
                        "method": k,
                        **stats(d.power.loc[p.index], p[k]),
                    }
                )
    return rows


def transfer(d, x):
    rows = []
    for end, stop in [(13, 53), *WINDOWS]:
        t = START + 7 * DAY * end
        tr = d.index[d.index < t - GAP][::5]
        tr = tr[(d.steady.loc[tr] & x.stable.loc[tr]).values]
        te = d.index[d.week.between(end + 1, stop) & d.steady & x.stable]
        assert tr.max() + GAP < te.min()
        for light in [True, False]:
            ix = tr[x.light.loc[tr].values == light]
            assert len(ix) >= 500
            beta = lsq_linear(
                x.loc[ix, WAVE].values,
                d.loc[ix, "power"].astype(float),
                bounds=(0, np.inf),
                method="bvls",
            ).x
            for state in [True, False]:
                target = te[x.light.loc[te].values == state]
                if not len(target):
                    continue
                part = x.loc[target]
                pred = (part[WAVE] @ beta).clip(lower=0)
                weight = (0.5 + part.alpha) / 2
                for name, v in [
                    ("waves", pred),
                    ("mix", (1 - weight) * pred + weight * part.verified),
                ]:
                    rows.append(
                        {
                            "end": end,
                            "stop": stop,
                            "light_train": light,
                            "light_test": state,
                            "train_n": len(ix),
                            "model": name,
                            **stats(d.power.loc[target], v),
                        }
                    )
    return pd.DataFrame(rows)


def audit():
    d = pd.read_parquet(AUD / "inputs.parquet")
    j = read_noon()
    x = features(d, j)
    transfer(d, x).to_csv(OUT / "stability_transfer.csv", index=False)
    prior = prequential(d, x)
    saved = pd.read_csv(OUT / "stability.csv")
    coefs = {}
    old = {}
    rows = []
    for mode in ["blocks", "frozen"]:
        p, _, _ = run(d, x, mode, prior)
        old[mode] = p[KEYS]
        coefs[mode] = {}
        for end, stop in WINDOWS if mode == "blocks" else [(13, 53)]:
            isolation(d, j, x, prior, mode, end, stop, p)
            beta = independent(d, x, end, stop)
            coefs[mode][end, stop] = beta
            b = x.loc[d.week.between(end + 1, stop)]
            ref = independent_predict(b, beta)
            np.testing.assert_allclose(p.loc[b.index, ref.columns], ref, atol=1e-5)
        for end, stop in [(0, 53), *WINDOWS]:
            ix = d.index[d.week.between(max(end, 13) + 1, stop) & d.steady]
            scores = saved[(saved["mode"] == mode) & (saved.end == end)].set_index("method")
            e = p.loc[ix, scores.index].to_numpy() - d.power.loc[ix].to_numpy()[:, None]
            assert (scores.n == len(ix)).all()
            np.testing.assert_allclose(
                scores[["rmse", "mae", "bias"]].values,
                np.column_stack(
                    [np.linalg.norm(e, axis=0) / np.sqrt(len(ix)), abs(e).mean(0), e.mean(0)]
                ),
                atol=1e-6,
            )
        b = x.loc[p.index]
        for group, levels in [
            ("segment", b.segment),
            ("week", d.week.loc[p.index]),
            ("load", np.where(~b.stable, "uncertain", np.where(b.light, "light", "deep"))),
            ("jump", b.transition),
        ]:
            for label, idx in b.groupby(levels).groups.items():
                idx = idx[d.steady.loc[idx].values]
                if not len(idx):
                    continue
                for k in KEYS:
                    q = p.loc[idx, k + "_radius"]
                    y = d.power.loc[idx]
                    v = p.loc[idx, k]
                    rows.append(
                        {
                            "mode": mode,
                            "by": group,
                            "level": label,
                            "method": k,
                            "coverage": 100 * ((v - y).abs() <= q).mean(),
                            **stats(y, v),
                        }
                    )
        # Все имеющиеся измерения, включая нули и отрицательные значения.
        ix = p.index[d.power.loc[p.index].notna()]
        for k in KEYS:
            rows.append(
                {
                    "mode": mode,
                    "by": "all",
                    "level": 0,
                    "method": k,
                    **stats(d.power.loc[ix], p.loc[ix, k]),
                }
            )
    pd.DataFrame(sensitivity(d, j, coefs, old)).to_csv(OUT / "stability_stress.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "stability_groups.csv", index=False)


if __name__ == "__main__":
    audit()

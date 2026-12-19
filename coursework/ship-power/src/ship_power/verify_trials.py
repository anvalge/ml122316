"""Проверка изоляции блоков, чувствительности и охвата испытаний."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .trials import (
    AUD,
    BARE,
    DAY,
    FEATURES,
    GAP,
    GEOM,
    OUT,
    PSV,
    START,
    WINDOWS,
    bank,
    curve,
    read_noon,
    run_block,
    sea_curves,
    stats,
)


def independent_curve(v, q, table, depths):
    coeff = []
    for lo, hi, a, b, c in table:
        z = (np.clip(v, lo, hi) / 13) ** 2 - 1
        coeff.append(np.polyval([a, b, c], z))
    # Кусочно-линейная интерполяция через сумму приращений.
    k = coeff[0]
    for i, step in enumerate(np.diff(depths)):
        k = k + (coeff[i + 1] - coeff[i]) * np.clip((q - depths[i]) / step, 0, 1)
    return k * v**3


def audit():
    d = pd.read_parquet(AUD / "inputs.parquet")
    j = read_noon()
    x = bank(d, j)
    p = pd.read_parquet(OUT / "trials_blocks.parquet")
    frozen = pd.read_parquet(OUT / "trials_frozen.parquet")
    assert p.index.equals(d.index[d.week > 13]) and frozen.index.equals(p.index)
    scores = pd.read_csv(OUT / "trial_scores.csv")
    for mode, table in [("blocks", p), ("frozen", frozen)]:
        assert np.isfinite(table).all().all() and (table >= 0).all().all()
        for end, stop in [(0, 53), *WINDOWS]:
            mask = d.steady & d.week.between(max(end, 13) + 1, stop)
            v = table.loc[d.index[mask]]
            errors = v.to_numpy() - d.power[mask].to_numpy()[:, None]
            result = (
                scores[(scores["mode"] == mode) & (scores.end == end)]
                .set_index("method")
                .loc[v.columns]
            )
            assert (result.n == len(v)).all()
            np.testing.assert_allclose(
                result[["bias", "rmse", "mae"]],
                np.column_stack(
                    [
                        errors.mean(0),
                        np.linalg.norm(errors, axis=0) / np.sqrt(len(v)),
                        np.abs(errors).mean(0),
                    ]
                ),
                atol=1e-7,
            )
    for end, stop in [*WINDOWS, (13, 53)]:
        bound = START + 7 * end * DAY
        past = d.loc[d.index < bound - GAP].iloc[::5].query("steady")
        target = p if stop != 53 or end != 13 else frozen
        ix = d.index[d.week.between(end + 1, stop)]
        cols = ["cube", "air", "sea", "front"]
        beta = lsq_linear(
            x.loc[past.index, cols].values,
            past.power.astype(float),
            bounds=(0, np.inf),
            method="bvls",
        ).x
        np.testing.assert_allclose(
            target.loc[ix, "plain"], (x.loc[ix, cols] @ beta).clip(lower=0), atol=1e-6
        )
        mutated = d.copy()
        mutated.loc[bound - GAP :, ["power", "fuel"]] = -1e8
        mutated.loc[bound - GAP :, "steady"] = False
        # Прогноз строится по всем допустимым входам, до ретроспективного отбора.
        check = run_block(mutated, x, end, stop)
        np.testing.assert_allclose(check, target.loc[ix], atol=1e-7)
        if stop != 53 or end != 13:
            cut = ix[len(ix) // 2]
            mutated.loc[cut:, FEATURES] = 0
            mutated.loc[cut:, "stw"] = 7.0
            journals = j.copy()
            journals.loc[
                cut.normalize() - 2 * DAY :, ["draft", "disp", "Aft Draft", "Fwd Draft"]
            ] = 100
            changed = bank(mutated, journals)
            pd.testing.assert_frame_equal(x.loc[x.index < cut], changed.loc[changed.index < cut])
    records = []
    steady = d.steady.loc[p.index]
    measured = d.power.loc[p.index].notna()
    for prefix in ("w", "j"):
        v = d.stw.astype(float).rolling("15min").mean().loc[p.index].values
        depth = (
            np.full(len(p), 12.2)
            if prefix == "w"
            else j.draft.reindex(p.index.normalize() - 3 * DAY).values
        )
        tank = independent_curve(v, depth, PSV, GEOM[:, 0])
        bare = independent_curve(v, depth, BARE, GEOM[:, 0])
        sea = independent_curve(v, depth, sea_curves(), [6.4, 12.2])
        blend = p[prefix + "_blend"]
        np.testing.assert_allclose(blend, p.plain / 2 + (tank + bare + sea) / 6, atol=1e-6)
        inside = x.loc[p.index, prefix + "tankin"] & x.loc[p.index, prefix + "seain"]
        np.testing.assert_allclose(p[prefix + "_strict"], blend.where(inside, p.plain))
        for k, mask in [
            ("inside", steady & inside),
            ("outside", steady & ~inside),
            ("measured", measured),
            ("steady", steady),
        ]:
            for name, est in [("base", p.plain), ("blend", blend)]:
                records.append(
                    {
                        "scope": prefix,
                        "sample": k,
                        "method": name,
                        **stats(d.power.loc[p.index[mask]], est[mask]),
                    }
                )
        for delta in (-3, 3):
            alt = curve(v, depth, sea_curves(delta), np.array([6.4, 12.2]))[0]
            altpred = blend + (alt - sea) / 6
            records.append(
                {
                    "scope": prefix,
                    "sample": "steady",
                    "method": f"pixel{delta}",
                    **stats(d.power.loc[p.index[steady]], altpred[steady]),
                }
            )
    for delay in (5, 7):
        other = bank(d, j, delay).loc[p.index]
        for col in x.columns:
            if col.startswith("w"):
                np.testing.assert_array_equal(other[col], x.loc[p.index, col])
        adj = p.plain / 2 + (other.jtank + other.jbare + other.jsea) / 6
        records.append(
            {
                "scope": "j",
                "sample": "steady",
                "method": f"lag{delay}",
                **stats(d.power.loc[p.index[steady]], adj[steady]),
            }
        )
    pd.DataFrame(records).to_csv(OUT / "trial_sensitivity.csv", index=False)


if __name__ == "__main__":
    audit()

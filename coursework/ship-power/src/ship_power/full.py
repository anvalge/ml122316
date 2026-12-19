"""Сравнение моделей во времени и оценка прогнозных интервалов."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import adaptive, mixtures, nested, sequential
from .common import AUD, TARGETS
from .data import WEATHER
from .mixtures import OUT, metrics
from .weather_only import compare


def hybrids():
    d = pd.read_parquet(AUD / "inputs.parquet")
    OUT.mkdir(exist_ok=True)
    strict = mixtures.masks(d)["strict"]
    for mode in mixtures.MODES:
        print("Regression", mode, flush=True)
        a = mixtures.expert(d, mode, strict if mode in ("strict", "joint") else d.steady)
        a.to_parquet(OUT / f"{mode}.parquet")
    mixtures.evaluate()
    adaptive.bank_main(d)
    adaptive.minute(d)
    adaptive.verify()
    scores = pd.read_csv(OUT / "last_scores.csv")
    raw = pd.read_csv(AUD / "sensor_check.csv").query("gate=='retrospective'").control.item()
    np.testing.assert_allclose(
        scores.query("method=='control' and target=='power'").rmse.item(), raw
    )


def networks():
    d = pd.read_parquet(AUD / "inputs.parquet")
    OUT.mkdir(exist_ok=True)
    bank = {}
    for clock in ("week", "hour"):
        x = sequential.design(d, WEATHER)
        bank["ridge_" + clock] = sequential.predict(d, x, "ridge", clock, 3, 100)
    for k in ("static", "esn"):
        for seed in range(3):
            x = sequential.reservoir(d, seed, memory=k == "esn")
            bank[f"{k}{seed}"] = sequential.predict(d, x, k, "hour", 3, 100)
        bank[k] = sum(bank[f"{k}{seed}"] for seed in range(3)) / 3
    bank["blend"] = (bank["ridge_hour"] + bank["static"] + bank["esn"]) / 3
    b = d[d.week >= 6]
    ok = b.steady & (b.week > 13)
    rows = []
    intervals = []
    byweek = []
    reg = sequential.regimes(d)
    groups = reg[d.steady & (d.week >= 6)]
    for j, t in enumerate(TARGETS):
        p = pd.DataFrame({k: v[:, j] for k, v in bank.items()}, index=b.index)
        assert np.isfinite(p).all().all()
        y = b.loc[ok, t]
        for name in p:
            a = p.loc[ok, name]
            rows.append(
                {
                    "method": name,
                    "target": t,
                    **metrics(y, a),
                    **compare(y, a, p.loc[ok, "ridge_hour"], b.week[ok]),
                }
            )
        hist = b[b.steady]
        errors = np.abs(np.log(hist[t] / p.loc[hist.index, "blend"])).to_numpy()
        levels = np.array([0.90, 0.95])
        for cond in [False, True]:
            q = sequential.quantiles(errors, hist.index, groups, y.index, levels, cond)
            for k, level in enumerate(levels):
                lo = p.loc[ok, "blend"] * np.exp(-q[:, k])
                hi = p.loc[ok, "blend"] * np.exp(q[:, k])
                meta = {"target": t, "conditional": cond, "level": level}
                intervals.append({**meta, **sequential.stats(y, lo, hi, level)})
                for week, z in y.groupby(b.week[ok]):
                    byweek.append(
                        {
                            **meta,
                            "week": week,
                            **sequential.stats(z, lo.loc[z.index], hi.loc[z.index], level),
                        }
                    )
        p.to_parquet(OUT / f"net_{t}.parquet")
    for key, table in [("networks", rows), ("intervals", intervals), ("coverage", byweek)]:
        pd.DataFrame(table).to_csv(OUT / f"{key}.csv", index=False)


def worker(name):
    cmd = (
        [sys.executable, "-m", "ship_power.nested", name]
        if name in nested.MODELS
        else [sys.executable, "-m", "ship_power.full", name]
    )
    print("Запуск", name, flush=True)
    with (OUT / f"{name}.log").open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if proc.returncode:
        raise RuntimeError(f"{name}: " + (OUT / f"{name}.log").read_text()[-1800:])
    print("Готово", name, flush=True)


def summarize():
    expected = pd.read_parquet(AUD / "inputs.parquet").query("steady and week>13")
    scores = []
    for name in nested.MODELS:
        outer = pd.read_csv(OUT / f"outer_{name}.csv")
        trials = pd.read_csv(OUT / f"trials_{name}.csv")
        pred = pd.read_parquet(OUT / f"pred_{name}.parquet")
        assert len(outer) == (18 if name == "xgb" else 6)
        for (t, method), p in pred.groupby(["target", "search"]):
            assert p.index.equals(expected.index)
            np.testing.assert_array_equal(p.actual, expected[t])
            for end, g in p.groupby("end"):
                row = outer[
                    (outer.target == t) & (outer.search == method) & (outer.end == end)
                ].iloc[0]
                z = trials[(trials.target == t) & (trials.method == method) & (trials.end == end)]
                assert len(z) == 8
                np.testing.assert_allclose(row.inner, z.rmse.min())
                np.testing.assert_allclose(row.rmse, np.sqrt(np.mean((g.pred - g.actual) ** 2)))
            scores.append(
                {"model": name, "target": t, "search": method, **metrics(p.actual, p.pred)}
            )
    pd.DataFrame(scores).to_csv(OUT / "benchmarks.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    jobs = ["mlp", "rf", "hybrids", "extra", "networks", "xgb", "cat", "hgb", "elastic", "ridge"]
    with ThreadPoolExecutor(max_workers=int(os.environ.get("SHIP_WORKERS", "4"))) as pool:
        list(pool.map(worker, jobs))
    summarize()
    from . import ablation, availability

    availability.main()
    ablation.main()


if __name__ == "__main__":
    {"networks": networks, "hybrids": hybrids}[sys.argv[1]]()

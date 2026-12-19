"""Расчёт таблиц курсовой работы."""

import pandas as pd

from . import data, diagnostics, fuel, verify_weather, weather_only
from .common import AUD


def main(*, quick=False):
    print("Проверка SHA256 и формирование минутных рядов", flush=True)
    data.prepare()
    print("Расчёт мощности и проверка независимым решателем", flush=True)
    weather_only.main()
    verify_weather.main()
    print("Суточные модели и диагностика измерений", flush=True)
    fuel.daily(pd.read_parquet(AUD / "inputs.parquet"))
    diagnostics.main()
    if not quick:
        from . import (
            audit,
            bias,
            full,
            physics,
            propulsion,
            stability,
            trials,
            verify_physics,
            verify_stability,
            verify_trials,
        )

        full.main()
        physics.main()
        verify_physics.audit()
        propulsion.main()
        bias.main()
        trials.main()
        verify_trials.audit()
        stability.main()
        verify_stability.audit()
        audit.audit()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    main(quick=parser.parse_args().quick)

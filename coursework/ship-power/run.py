"""Воспроизведение курсовой работы по таблице измерений и суточным журналам."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Базовые модели и сокращённый отчёт")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(root / ".mpl"),
    )
    from ship_power import report, train

    report.check_tex()
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    train.main(quick=args.quick)
    report.main(quick=args.quick)


if __name__ == "__main__":
    main()

"""Подготовка таблиц и сборка курсовой в отдельном каталоге."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import ROOT


def check_tex():
    for tool in ("latexmk", "pdflatex"):
        if not shutil.which(tool):
            raise SystemExit(f"Не найден {tool}. Установите TeX Live и latexmk по README.md.")


def main(*, quick=False):
    check_tex()
    report = ROOT / "report"
    job = "quick" if quick else "main"
    dest = "quick.pdf" if quick else "report.pdf"
    subprocess.run([sys.executable, "generate.py"], cwd=report, check=True)
    if not quick:
        subprocess.run([sys.executable, "extended.py"], cwd=report, check=True)
    with tempfile.TemporaryDirectory(dir=report) as tmp:
        target = Path(tmp)
        proc = subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-halt-on-error",
                "-interaction=nonstopmode",
                f"-outdir={target.name}",
                f"{job}.tex",
            ],
            cwd=report,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (report / f"{job}.log").write_bytes(proc.stdout)
        if proc.returncode:
            raise SystemExit(f"Ошибка LaTeX. Подробности в report/{job}.log.")
        log = (target / f"{job}.log").read_text(errors="replace")
        if any(
            s in log for s in ["Overfull ", "There were undefined references", "multiply defined"]
        ):
            raise RuntimeError(f"Проверьте вёрстку или ссылки в report/{job}.log")
        (target / f"{job}.pdf").replace(report / dest)
    print(f"Готово: report/{dest}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    main(quick=parser.parse_args().quick)

#!/usr/bin/env python3
"""Figures of the report, in docs/report/figures/: three figures of scripts/make_plots.py, drawn
without their titles (the captions in report.tex replace them), in a serif font, as vector PDF.

Usage, from the repository root:
  .env/bin/python docs/report/make_figures.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "scripts"))

import matplotlib.figure  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import make_plots  # noqa: E402

FIGURES = ["sp_transfer", "review_plan", "estimate"]
OUT = HERE / "figures"

make_plots.titles = lambda fig, title, subtitle: None  # the caption says it
make_plots.write_csv = lambda path, rows: None  # the numbers are already in docs/figures/*.csv
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 10})
_savefig = matplotlib.figure.Figure.savefig
matplotlib.figure.Figure.savefig = lambda self, path, **kw: _savefig(self, Path(path).with_suffix(".pdf"), **kw)


def main():
    OUT.mkdir(exist_ok=True)
    for name in FIGURES:
        make_plots.FIGURES[name](OUT)
        print(OUT / f"{name}.pdf")


if __name__ == "__main__":
    main()

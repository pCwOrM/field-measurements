#!/usr/bin/env python3
"""Compatibility entry point for the 35-regime Rayleigh-Benard master benchmark.

Delegates directly to ``run_the_well_35regime_master.py`` (all 35 validation
regimes across 5 Rayleigh decades, native (x, y) orientation, non-periodic wall
stencils, strictly (Ra, Pr)-grouped nested CV, 5-draw LOO/mismatched/bracket
matrices, 42-trajectory prospective test, and 6-readout ablation) so all JSON
and CSV tables remain consistent with the published manuscript protocol.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    runner = Path(__file__).resolve().parent / "run_the_well_35regime_master.py"
    subprocess.run([sys.executable, str(runner), *sys.argv[1:]], check=True)


if __name__ == "__main__":
    main()

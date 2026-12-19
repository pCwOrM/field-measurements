#!/usr/bin/env python3
"""Compatibility entry point for the interior-DMSO cross-plate JUMP-CP benchmark.

Delegates directly to ``run_jump_cp_dl_baselines.py`` (1,080 raw 16-bit TIFFs,
8 strictly interior DMSO wells D14..M17, well-grouped 4-fold inner CV, direct
224x224 deep-learning inputs, and 3 optical regimes) so that both
``jump_cp_dl_baselines_results.json`` and ``jump_cp_wetlab_results.json`` stay
consistent with the published manuscript protocol.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    runner = Path(__file__).resolve().parent / "run_jump_cp_dl_baselines.py"
    subprocess.run([sys.executable, str(runner), *sys.argv[1:]], check=True)


if __name__ == "__main__":
    main()

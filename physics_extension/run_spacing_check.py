#!/usr/bin/env python3
"""Reproduce and verify analysis/spacing.csv for the 4:1 anisotropic gas benchmark.

Evaluates all 4 combinations of (physical_spacing in {False, True}) x
(mask_both_axes in {False, True}) over 25 evenly spaced polytropic exponents
gamma in [1.10, 2.05] on a 128x128 grid covering x in [0, 4), y in [0, 1)
with fixed slope cutoffs 0.9 < q < 2.5.

Usage:
    python physics_extension/run_spacing_check.py --check
    python physics_extension/run_spacing_check.py --write
"""
from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unified_formula_wm.it98b_patch_primitives import estimate_polytropic_gamma


def compute_spacing_rows() -> list[dict]:
    gammas = np.linspace(1.10, 2.05, 25)
    H, W = 128, 128
    Lx, Ly = 4.0, 1.0
    dx, dy = Lx / H, Ly / W
    x = np.linspace(0.0, Lx, H, endpoint=False)[:, None]
    y = np.linspace(0.0, Ly, W, endpoint=False)[None, :]
    rho = 1.5 + 0.35 * np.sin(2.0 * math.pi * x / Lx) + 0.10 * np.cos(2.0 * math.pi * y / Ly)
    baro = y < 0.70 * Ly
    baro_factor = np.where(baro, np.exp(0.45 * 0.35 * np.sin(2.0 * math.pi * x / Lx) / 1.5), 1.0)

    rows = []
    for g_true in gammas:
        p = 0.8 * (rho ** float(g_true)) * baro_factor
        for phys_sp in (False, True):
            for mask_both in (False, True):
                est = float(
                    estimate_polytropic_gamma(
                        rho,
                        p,
                        dx=dx,
                        dy=dy,
                        use_physical_spacing=phys_sp,
                        mask_both_axes=mask_both,
                        q_min=0.9,
                        q_max=2.5,
                    )["gamma_median"]
                )
                rows.append(
                    {
                        "gamma": float(g_true),
                        "physical_spacing": phys_sp,
                        "mask_both_axes": mask_both,
                        "estimate": est,
                        "abs_error": abs(est - float(g_true)),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify analysis/spacing.csv without overwriting")
    parser.add_argument("--write", action="store_true", help="Regenerate analysis/spacing.csv")
    args = parser.parse_args()

    out_csv = REPO_ROOT / "analysis" / "spacing.csv"
    rows = compute_spacing_rows()

    for phys_sp, mask_both in [(False, False), (False, True), (True, False), (True, True)]:
        vals = [r["abs_error"] for r in rows if r["physical_spacing"] == phys_sp and r["mask_both_axes"] == mask_both]
        print(f"  physical_spacing={str(phys_sp):5s} mask_both_axes={str(mask_both):5s} -> MAE={np.mean(vals):.4f}")

    if args.write:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["gamma", "physical_spacing", "mask_both_axes", "estimate", "abs_error"])
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {len(rows)} rows to {out_csv}")
    else:
        stored = list(csv.DictReader(out_csv.open(encoding="utf-8")))
        assert len(stored) == len(rows) == 100, f"Row count mismatch: {len(stored)} vs {len(rows)}"
        max_diff = 0.0
        for s_row, c_row in zip(stored, rows):
            assert str(c_row["physical_spacing"]) == s_row["physical_spacing"]
            assert str(c_row["mask_both_axes"]) == s_row["mask_both_axes"]
            max_diff = max(max_diff, abs(float(s_row["estimate"]) - c_row["estimate"]))
        assert max_diff < 1e-12, f"spacing.csv mismatch: max_diff={max_diff}"
        print(f"spacing.csv verified: 100/100 rows match within {max_diff:.2e}.")


if __name__ == "__main__":
    main()

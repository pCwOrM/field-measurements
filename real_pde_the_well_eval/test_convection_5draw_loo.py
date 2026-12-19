#!/usr/bin/env python3
"""
v2/real_pde_the_well_eval/test_convection_5draw_loo.py
======================================================
Deterministic verification suite (4/4 tests) for:
  1. 5-noise-draw (seeds 202611..202615) & Leave-One-Out (`pair`, `Prandtl level`,
     `Rayleigh level`) robustness study on The Well 21-regime Rayleigh-Benard convection.
  2. Exact parity of recomputed original seed (202610) with Extended Data Table 1.
  3. Honest Leave-One-Rayleigh-Out reversal boundary (`absent from the fit`).
  4. Live execution of the 256-draw translating-sinusoid motion vs. correlated-noise
     crossover law (`bias = C - D`, `D < N`, 2.33 px crossover, <0.04% cancellation at r=0.75).
"""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
LOO_DIR = THIS_DIR / "convection_robustness_5draw_loo"
MOTION_PY = THIS_DIR.parent / "physics_extension" / "motion_correlated_noise_check.py"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    summary_rows = _load_csv(LOO_DIR / "summary.csv")
    by_draw_rows = _load_csv(LOO_DIR / "by_draw.csv")
    assert len(summary_rows) == 32, f"Expected 32 summary rows (4 splits x 2 targets x 2 cal x 2 sets), got {len(summary_rows)}"

    # Index summary by (split, target, calibration, measurements)
    sidx = {
        (r["split"], r["target"], r["calibration"], int(r["measurements"])): float(r["mean_mae"])
        for r in summary_rows
    }

    # Test 1: Original seed (202610) parity with Extended Data Table 1
    orig = {
        (r["split"], r["target"], r["calibration"], int(r["measurements"])): float(r["mae"])
        for r in by_draw_rows
        if int(r["seed"]) == 202610 and r["split"] == "familiar"
    }
    assert abs(orig[("familiar", "Ra", "clean", 20)] - 0.368656) < 1e-4
    assert abs(orig[("familiar", "Ra", "clean", 1102)] - 2.389191) < 1e-4
    assert abs(orig[("familiar", "Ra", "matched", 1102)] - 0.107620) < 1e-4
    assert abs(orig[("familiar", "Pr", "clean", 20)] - 0.217333) < 1e-4
    print("[PASS] test_01_original_seed_parity_with_extended_data_table1")

    # Test 2: Reversal holds in ALL 5 new draws (seeds 202611..202615) on familiar, pair, Prandtl level
    for split in ("familiar", "pair", "Prandtl level"):
        for target in ("Ra", "Pr"):
            for seed in range(202611, 202616):
                c20 = [float(r["mae"]) for r in by_draw_rows if r["split"] == split and r["target"] == target and r["calibration"] == "clean" and int(r["measurements"]) == 20 and int(r["seed"]) == seed][0]
                cb = [float(r["mae"]) for r in by_draw_rows if r["split"] == split and r["target"] == target and r["calibration"] == "clean" and int(r["measurements"]) == 1102 and int(r["seed"]) == seed][0]
                m20 = [float(r["mae"]) for r in by_draw_rows if r["split"] == split and r["target"] == target and r["calibration"] == "matched" and int(r["measurements"]) == 20 and int(r["seed"]) == seed][0]
                mb = [float(r["mae"]) for r in by_draw_rows if r["split"] == split and r["target"] == target and r["calibration"] == "matched" and int(r["measurements"]) == 1102 and int(r["seed"]) == seed][0]
                assert c20 < cb, f"Clean reversal failed on {split}/{target}/seed={seed}: {c20} vs {cb}"
                assert mb < m20, f"Matched reversal failed on {split}/{target}/seed={seed}: {mb} vs {m20}"
    assert abs(sidx[("familiar", "Ra", "clean", 20)] - 0.3447) < 5e-4
    assert abs(sidx[("pair", "Ra", "clean", 20)] - 0.4623) < 5e-4
    assert abs(sidx[("Prandtl level", "Ra", "clean", 20)] - 0.4026) < 5e-4
    print("[PASS] test_02_reversal_holds_5of5_draws_familiar_pair_and_prandtl_loo")

    # Test 3: Honest Leave-One-Rayleigh-Out boundary (only 2 Ra levels left -> base wins both calibrations)
    assert sidx[("Rayleigh level", "Ra", "clean", 1102)] < sidx[("Rayleigh level", "Ra", "clean", 20)]
    assert sidx[("Rayleigh level", "Ra", "matched", 1102)] < sidx[("Rayleigh level", "Ra", "matched", 20)]
    assert abs(sidx[("Rayleigh level", "Ra", "clean", 1102)] - 2.0562) < 5e-4
    assert abs(sidx[("Rayleigh level", "Ra", "clean", 20)] - 2.1441) < 5e-4
    print("[PASS] test_03_leave_one_rayleigh_out_honest_boundary_verified")

    # Test 4: Live motion vs. correlated-noise crossover verification (256 draws)
    spec = importlib.util.spec_from_file_location("motion_mod", MOTION_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    rows = mod.run()
    r0_d2 = [r for r in rows if r["correlation"] == 0.0 and r["shift_pixels"] == 2 and r["method"] == "cross"][0]
    r0_d3 = [r for r in rows if r["correlation"] == 0.0 and r["shift_pixels"] == 3 and r["method"] == "cross"][0]
    r75_d2 = [r for r in rows if r["correlation"] == 0.75 and r["shift_pixels"] == 2 and r["method"] == "cross"][0]
    assert abs(r0_d2["crossover_pixels"] - 2.325) < 0.01
    assert abs(r0_d2["mean_error"] - (-0.0431)) < 0.002
    assert abs(r0_d3["mean_error"] - (-0.0961)) < 0.002
    assert abs(r75_d2["mean_error"]) < 0.0004
    print(
        f"[PASS] test_04_motion_correlated_noise_crossover "
        f"(r=0 crossover={r0_d2['crossover_pixels']:.2f}px, r=0.75@2px cancel={abs(r75_d2['mean_error'])*100:.3f}%)"
    )

    print("\nALL 4/4 CONVECTION 5-DRAW/LOO & MOTION-NOISE CROSSOVER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

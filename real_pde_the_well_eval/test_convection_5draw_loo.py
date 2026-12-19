#!/usr/bin/env python3
"""
test_convection_5draw_loo.py
============================
Deterministic verification suite (3/3 tests) for:
  1. Axis-corrected 5-noise-draw (seeds 202611..202615) & Leave-One-Out (`same settings`,
     `pair`, `Prandtl`, `Rayleigh`) across ALL 35 Rayleigh-Benard regimes (5 Ra decades).
  2. Contrast with the 21-setting 3-Ra subset showing the 2-level Leave-One-Rayleigh-Out
     extrapolation boundary disappears once all 5 Ra levels are included.
  3. Live execution of the 256-draw translating-sinusoid motion vs. correlated-noise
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
    assert len(summary_rows) == 64, f"Expected 64 summary rows (2 scopes x 4 splits x 2 targets x 2 cal x 2 sets), got {len(summary_rows)}"

    sidx = {
        (r["scope"], r["split"], r["target"], r["calibration"], int(r["measurements"])): float(r["mean_mae"])
        for r in summary_rows
    }

    # Test 1: On all 35 settings (5 Ra decades), reversal holds in EVERY split INCLUDING Leave-One-Rayleigh-Out!
    for split in (
        "Five new draws, same settings",
        "Withhold one (Ra, Pr) pair",
        "Withhold one Prandtl number",
        "Withhold one Rayleigh number",
    ):
        for target in ("Ra", "Pr"):
            c_base = sidx[("35_settings", split, target, "clean", 1102)]
            c_red = sidx[("35_settings", split, target, "clean", 20)]
            m_base = sidx[("35_settings", split, target, "matched", 1102)]
            m_red = sidx[("35_settings", split, target, "matched", 20)]
            assert c_red < c_base, f"35-setting clean reversal failed on {split}/{target}: {c_red} vs {c_base}"
            assert m_base < m_red, f"35-setting matched reversal failed on {split}/{target}: {m_base} vs {m_red}"
    print("[PASS] test_01_reversal_holds_all_splits_including_5decade_rayleigh_loo")

    # Test 2: On the 21-setting 3-Ra subset, withholding 1 Ra leaves only 2 Ra levels and breaks reduced-set Ra extrapolation
    assert sidx[("21_settings", "Withhold one Rayleigh number", "Ra", "clean", 1102)] < sidx[("21_settings", "Withhold one Rayleigh number", "Ra", "clean", 20)]
    assert sidx[("21_settings", "Withhold one Rayleigh number", "Ra", "matched", 1102)] < sidx[("21_settings", "Withhold one Rayleigh number", "Ra", "matched", 20)]
    print("[PASS] test_02_21setting_2level_rayleigh_extrapolation_boundary_verified")

    # Test 3: Live motion vs. correlated-noise crossover verification (256 draws)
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
        f"[PASS] test_03_motion_correlated_noise_crossover "
        f"(r=0 crossover={r0_d2['crossover_pixels']:.2f}px, r=0.75@2px cancel={abs(r75_d2['mean_error'])*100:.3f}%)"
    )

    print("\nALL 3/3 CONVECTION 35-REGIME 5-DRAW/LOO & MOTION-NOISE CROSSOVER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

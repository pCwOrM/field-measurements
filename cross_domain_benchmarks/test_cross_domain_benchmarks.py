#!/usr/bin/env python3
"""
test_cross_domain_benchmarks.py
===============================
Fast CI-safe unit tests verifying:
  1. Genuine phase-separated Shen & Yang (2010) N=96 Cahn-Hilliard mass conservation
     (< 1e-12) and nonlinear spinodal saturation (max|phi| >= 0.85, eps/dx >= 2.4).
  2. Exact 7.5x common-gain invariance of relative-threshold microscopy descriptors
     vs. collapse of fixed power-of-10 thresholds.
  3. Verified 5-draw Cahn-Hilliard calibration-mismatch & bracket results stored in
     `cross_domain_results.json` (robust_28 vs. with_raw_31 vs. radial FFT baseline).
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_cross_domain_benchmarks import (
    _extract_cell_painting_features,
    _synth_cell_painting_field,
    simulate_cahn_hilliard_2d,
)


def test_01_cahn_hilliard_genuine_saturation_and_mass_conservation() -> None:
    phi, mu, dx, dt_f, drift = simulate_cahn_hilliard_2d(M=1.0, eps_int=0.04, N=96, seed=11)
    assert phi.shape == (8, 96, 96) and mu.shape == (8, 96, 96)
    assert drift < 1e-12, f"Mass conservation drift too high: {drift}"
    assert float(np.max(np.abs(phi[0]))) >= 0.85, "Must be genuinely phase-separated before observation"
    assert 0.04 / dx >= 2.4, "Interface must be well-resolved (eps/dx >= 2.4)"
    print(
        f"[PASS] test_01_cahn_hilliard_genuine_saturation "
        f"(max|phi0|={float(np.max(np.abs(phi[0]))):.3f}, eps/dx={0.04/dx:.2f}, drift={drift:.2e})"
    )


def test_02_cell_painting_exact_gain_invariance() -> None:
    clip_1x = _synth_cell_painting_field(3, illumination_gain=1.0, noise_frac=0.0, seed=77)
    clip_7x = clip_1x * 7.5
    f_fix_1 = _extract_cell_painting_features(clip_1x, "fixed_unpatched")
    f_fix_7 = _extract_cell_painting_features(clip_7x, "fixed_unpatched")
    f_rms_1 = _extract_cell_painting_features(clip_1x, "patched_rms_only")
    f_rms_7 = _extract_cell_painting_features(clip_7x, "patched_rms_only")
    f_pat_1 = _extract_cell_painting_features(clip_1x, "patched_rms_zernike")
    f_pat_7 = _extract_cell_painting_features(clip_7x, "patched_rms_zernike")

    fix_drift = float(np.max(np.abs(f_fix_1 - f_fix_7)))
    rms_drift = float(np.max(np.abs(f_rms_1 - f_rms_7)))
    pat_drift = float(np.max(np.abs(f_pat_1 - f_pat_7)))
    assert fix_drift > 0.5, f"Expected fixed thresholds to drift under 7.5x gain, got {fix_drift}"
    assert rms_drift < 1e-6 and pat_drift < 1e-6, (rms_drift, pat_drift)
    print(
        f"[PASS] test_02_cell_painting_exact_gain_invariance "
        f"(fixed={fix_drift:.3f} vs rms_only={rms_drift:.2e}, full={pat_drift:.2e})"
    )


def test_03_cahn_hilliard_5draw_calibration_and_bracket_json() -> None:
    d = json.loads((THIS_DIR / "cross_domain_results.json").read_text(encoding="utf-8"))
    mat = d["materials_cahn_hilliard"]
    assert mat["n_runs"] == 100 and mat["n_train"] == 60 and mat["n_test"] == 40
    assert mat["min_max_abs_phi_start"] >= 0.85
    assert mat["min_eps_over_dx"] >= 2.4
    assert mat["max_mass_drift"] < 1e-12
    r = mat["results_5draw"]
    # Clean-to-5% transfer: robust_28 stays positive, whereas with_raw_31 and fft_24 collapse
    assert r["robust_28"]["log10_M"]["tr0%_te5%"]["r2"] > 0.55
    assert r["with_raw_31"]["log10_M"]["tr0%_te5%"]["r2"] < -10.0
    assert r["fft_24"]["log10_M"]["tr0%_te5%"]["r2"] < -10.0
    # 5%->0% mismatch collapses fft_24; Bracket(0,5%) rescues both robust_28 and fft_24 through unseen 10%
    assert r["fft_24"]["log10_M"]["tr5%_te0%"]["r2"] < -100.0
    assert r["robust_28"]["log10_M"]["trBracket(0,5%)_te0%"]["r2"] > 0.88
    assert r["robust_28"]["log10_M"]["trBracket(0,5%)_te5%"]["r2"] > 0.82
    assert r["robust_28"]["log10_eps"]["trBracket(0,5%)_te10%"]["r2"] > 0.98
    assert r["fft_24"]["log10_M"]["trBracket(0,5%)_te5%"]["r2"] > 0.90
    print(
        "[PASS] test_03_cahn_hilliard_5draw_calibration_and_bracket_json "
        f"(robust_28 Brk M R2={r['robust_28']['log10_M']['trBracket(0,5%)_te5%']['r2']:.3f}, "
        f"eps@10%={r['robust_28']['log10_eps']['trBracket(0,5%)_te10%']['r2']:.3f}; "
        f"fft_24 0->5={r['fft_24']['log10_M']['tr0%_te5%']['r2']:.1f} -> Brk={r['fft_24']['log10_M']['trBracket(0,5%)_te5%']['r2']:.3f})"
    )


def main() -> int:
    for fn in (
        test_01_cahn_hilliard_genuine_saturation_and_mass_conservation,
        test_02_cell_painting_exact_gain_invariance,
        test_03_cahn_hilliard_5draw_calibration_and_bracket_json,
    ):
        fn()
    print("\nALL 3/3 CROSS-DOMAIN MATERIALS & CELL PAINTING TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

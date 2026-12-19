#!/usr/bin/env python3
"""
test_cross_domain_benchmarks.py
===============================
Unit tests verifying Cahn-Hilliard mass conservation, blind phi-only mobility/interface
held-out recovery (n_train=60 > p=31), and synthetic 5-channel Cell Painting 4-way
illumination-gain ablation (`v2/cross_domain_benchmarks/`).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_cross_domain_benchmarks import (
    _extract_cell_painting_features,
    _synth_cell_painting_field,
    run_cell_painting_benchmark,
    run_materials_benchmark,
    simulate_cahn_hilliard_2d,
)


def test_01_cahn_hilliard_mass_conservation_machine_precision() -> None:
    phi, mu, dx, dt_f, drift = simulate_cahn_hilliard_2d(M=1.0, eps_int=0.04, N=64, seed=11)
    assert phi.shape == (8, 64, 64) and mu.shape == (8, 64, 64)
    assert drift < 1e-12, f"Mass conservation drift too high: {drift}"
    print(f"[PASS] test_01_cahn_hilliard_mass_conservation (drift={drift:.2e})")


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
    assert rms_drift < 1e-5 and pat_drift < 1e-5, (rms_drift, pat_drift)
    print(f"[PASS] test_02_cell_painting_exact_gain_invariance (fixed={fix_drift:.3f} vs rms_only={rms_drift:.2e}, full={pat_drift:.2e})")


def test_03_materials_blind_phi_and_biology_ablation_pass() -> None:
    mat = run_materials_benchmark()
    bio = run_cell_painting_benchmark()
    b = mat["blind_phi_only"]
    assert mat["n_train_alloys"] > mat["blind_phi_feature_dim"], "Must have n_train > p!"
    assert b["mobility_log10_M_clean"]["r2"] > 0.95, b["mobility_log10_M_clean"]
    assert b["mobility_log10_M_clean_to_noise5pct"]["r2"] < 0.75, b["mobility_log10_M_clean_to_noise5pct"]
    assert b["mobility_log10_M_noise5pct"]["r2"] > 0.90, b["mobility_log10_M_noise5pct"]
    assert b["interface_log10_eps_clean_to_noise5pct"]["r2"] > 0.85, b["interface_log10_eps_clean_to_noise5pct"]
    assert b["interface_log10_eps_noise5pct"]["r2"] > 0.90, b["interface_log10_eps_noise5pct"]
    assert bio["cross_plate_gain_shift_accuracy_patched_rms_only"] > bio["cross_plate_gain_shift_accuracy_fixed_thresholds"] + 0.25, bio
    assert bio["cross_plate_gain_shift_accuracy_patched_rms_zernike"] >= 0.90, bio
    print(
        f"[PASS] test_03_materials_blind_phi_and_biology_ablation "
        f"(Blind phi-only M R2={b['mobility_log10_M_noise5pct']['r2']:.3f}, eps R2={b['interface_log10_eps_noise5pct']['r2']:.3f}; "
        f"Cell Painting shift: Fixed={bio['cross_plate_gain_shift_accuracy_fixed_thresholds']*100:.1f}% -> "
        f"RMS-only={bio['cross_plate_gain_shift_accuracy_patched_rms_only']*100:.1f}% -> "
        f"Full={bio['cross_plate_gain_shift_accuracy_patched_rms_zernike']*100:.1f}%)"
    )


def main() -> int:
    for fn in (
        test_01_cahn_hilliard_mass_conservation_machine_precision,
        test_02_cell_painting_exact_gain_invariance,
        test_03_materials_blind_phi_and_biology_ablation_pass,
    ):
        fn()
    print("\nALL 3/3 CROSS-DOMAIN MATERIALS & SYNTHETIC CELL PAINTING TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

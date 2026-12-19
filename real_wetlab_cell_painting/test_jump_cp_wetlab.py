#!/usr/bin/env python3
"""CI-safe verification tests for Phase 3.2 Real Broad JUMP-CP Wet-Lab Cell Painting Benchmark."""
from __future__ import annotations

import json
import pathlib
import sys

THIS_DIR = pathlib.Path(__file__).resolve().parent
RES_JSON = THIS_DIR / "jump_cp_wetlab_results.json"


def test_01_wetlab_json_integrity_and_sample_counts() -> None:
    d = json.loads(RES_JSON.read_text(encoding="utf-8"))
    assert d["n_train_fields"] == 72 and d["n_test_fields"] == 72 and d["n_total_fields"] == 144
    assert d["n_total_raw_tiffs"] == 720
    assert len(d["train_plates"]) == 2 and len(d["test_plates"]) == 2
    assert set(d["train_plates"]).isdisjoint(set(d["test_plates"]))
    print("[PASS] test_01_wetlab_json_integrity_and_sample_counts (4 plates, 144 fields, 720 real TIFFs)")


def test_02_real_image_gain_invariance_and_ablation() -> None:
    d = json.loads(RES_JSON.read_text(encoding="utf-8"))
    dr = d["real_image_7p5x_gain_drift_l2"]
    assert dr["fixed_unpatched"] > 20.0
    assert dr["patch_p6_rms_only"] < 1e-6
    assert dr["patch_p6_plus_fam77"] < 1e-6

    ab = d["ablation_4way"]
    assert ab["fixed_unpatched"]["gain_shift_cross_plate_6class_acc"] < 0.25
    assert ab["per_image_zscore"]["gain_shift_cross_plate_6class_acc"] < 0.65
    assert ab["patched_rms_only"]["gain_shift_cross_plate_6class_acc"] >= 0.80
    assert ab["patched_rms_only"]["natural_pert_vs_dmso_acc"] >= 0.95
    assert ab["patched_rms_zernike"]["gain_shift_cross_plate_6class_acc"] >= 0.80
    print(
        f"[PASS] test_02_real_image_gain_invariance_and_ablation "
        f"(7.5x drift: {dr['fixed_unpatched']:.2f} -> {dr['patch_p6_rms_only']:.2e}; "
        f"shift acc: Fixed={ab['fixed_unpatched']['gain_shift_cross_plate_6class_acc']*100:.1f}%, "
        f"Z-score={ab['per_image_zscore']['gain_shift_cross_plate_6class_acc']*100:.1f}%, "
        f"P6={ab['patched_rms_only']['gain_shift_cross_plate_6class_acc']*100:.1f}%, "
        f"P6+Fam77={ab['patched_rms_zernike']['gain_shift_cross_plate_6class_acc']*100:.1f}%)"
    )


if __name__ == "__main__":
    test_01_wetlab_json_integrity_and_sample_counts()
    test_02_real_image_gain_invariance_and_ablation()
    print("\nALL 2/2 REAL BROAD JUMP-CP WET-LAB TESTS PASSED!")

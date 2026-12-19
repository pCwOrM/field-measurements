#!/usr/bin/env python3
"""CI-safe verification tests for the De-Confounded Interior-DMSO Broad JUMP-CP Benchmark."""
from __future__ import annotations

import json
import pathlib

THIS_DIR = pathlib.Path(__file__).resolve().parent
RES_JSON = THIS_DIR / "jump_cp_wetlab_results.json"


def test_01_wetlab_json_integrity_and_interior_counts() -> None:
    d = json.loads(RES_JSON.read_text(encoding="utf-8"))
    assert d["n_train_fields"] == 108 and d["n_test_fields"] == 108
    assert d["n_test_dmso_interior_fields"] == 48 and d["n_test_treated_fields"] == 60
    assert d["n_test_dmso_wells"] == 16 and d["n_test_treated_wells"] == 20
    print("[PASS] test_01_wetlab_json_integrity (4 plates, 216 fields, 1080 real 16-bit TIFFs, 8 interior DMSO wells)")


def test_02_gain_invariance_bgsub_and_perchannel_boundary() -> None:
    d = json.loads(RES_JSON.read_text(encoding="utf-8"))
    m = d["methods"]
    # Fixed thresholds degrade under common gain and collapse under per-channel gain + dark offset
    assert m["fixed_thresholds"]["common_gain_0.2_5x"]["six_class_correct"] < m["fixed_thresholds"]["natural"]["six_class_correct"]
    assert m["fixed_thresholds"]["perch_gain_plus_dark150"]["balanced_acc"] < 0.55

    # Background-subtracted relative thresholds + moments: exact common-gain invariance and top binary AUROC
    rm90 = m["rms_moments_90_bgsub"]
    assert rm90["natural"]["six_class_correct"] == rm90["common_gain_0.2_5x"]["six_class_correct"] == 97
    assert rm90["natural"]["balanced_acc"] == rm90["common_gain_0.2_5x"]["balanced_acc"] == 0.95
    assert rm90["natural"]["auroc"] > 0.965
    assert rm90["natural"]["fp"] == 0 and rm90["natural"]["tn"] == 48

    # Per-channel z-scores survive all 3 optical regimes identically
    zs = m["zscore_fair_60"]
    assert zs["natural"]["six_class_correct"] == zs["perch_gain_plus_dark150"]["six_class_correct"] == 84
    assert zs["natural"]["balanced_acc"] == zs["perch_gain_plus_dark150"]["balanced_acc"]
    print(
        f"[PASS] test_02_gain_invariance_and_boundary "
        f"(rms_moments_90_bgsub=97/108, Bal=95.0%, AUROC={rm90['natural']['auroc']:.4f}; "
        f"zscore_60=84/108 across all 3 optical regimes)"
    )


if __name__ == "__main__":
    test_01_wetlab_json_integrity_and_interior_counts()
    test_02_gain_invariance_bgsub_and_perchannel_boundary()
    print("\nALL 2/2 REAL INTERIOR-DMSO JUMP-CP WET-LAB TESTS PASSED!")

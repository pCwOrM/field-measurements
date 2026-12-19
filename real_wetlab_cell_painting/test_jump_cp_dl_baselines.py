#!/usr/bin/env python3
"""
test_jump_cp_dl_baselines.py
============================
Verification tests for Stage 2: Real Broad JUMP-CP (`4` plates, `720` raw 16-bit TIFFs)
comparison between Zero-Weight Patch P6 and Frozen Pretrained Deep Vision Backbones
(ResNet50 23.5M & DINOv2 ViT-S/14 22.1M).
"""

from __future__ import annotations

import json
import pathlib
import unittest

THIS_DIR = pathlib.Path(__file__).resolve().parent
RES_JSON = THIS_DIR / "jump_cp_dl_baselines_results.json"
FIG_PNG = THIS_DIR.parent / "figures" / "fields.pdf"


class TestJumpCPDeepLearningBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert RES_JSON.is_file(), f"Missing {RES_JSON}"
        cls.data = json.loads(RES_JSON.read_text(encoding="utf-8"))
        cls.m = cls.data["methods"]

    def test_all_eight_methods_present(self) -> None:
        expected = {
            "fixed_unpatched",
            "per_image_zscore",
            "patched_rms_only",
            "patched_rms_zernike",
            "resnet50_global",
            "resnet50_autocontrast",
            "dinov2_vits14_global",
            "dinov2_vits14_autocontrast",
        }
        self.assertEqual(set(self.m.keys()), expected)

    def test_zero_weight_patch_p6_beats_all_dl_on_pert_vs_dmso(self) -> None:
        p6_nat = self.m["patched_rms_only"]["natural_pert_vs_dmso_acc"]
        p6_shift = self.m["patched_rms_only"]["gain_shift_pert_vs_dmso_acc"]
        self.assertGreaterEqual(p6_nat, 0.98)
        self.assertAlmostEqual(p6_nat, p6_shift, places=4)
        for dl_key in (
            "resnet50_global",
            "resnet50_autocontrast",
            "dinov2_vits14_global",
            "dinov2_vits14_autocontrast",
        ):
            self.assertGreater(p6_nat, self.m[dl_key]["natural_pert_vs_dmso_acc"])
            self.assertGreater(p6_shift, self.m[dl_key]["gain_shift_pert_vs_dmso_acc"])

    def test_patch_p6_beats_global_resnet50_under_exposure_shift(self) -> None:
        self.assertGreater(
            self.m["patched_rms_only"]["gain_shift_6class_acc"],
            self.m["resnet50_global"]["gain_shift_6class_acc"],
        )

    def test_exposure_drift_and_speedup(self) -> None:
        self.assertLess(self.m["patched_rms_only"]["gain_7p5x_drift_rel"], 1e-8)
        self.assertGreater(self.m["resnet50_global"]["gain_7p5x_drift_rel"], 0.5)
        self.assertGreater(self.m["dinov2_vits14_global"]["gain_7p5x_drift_rel"], 0.5)
        self.assertGreaterEqual(self.data["speedup_vs_resnet50"], 50.0)
        self.assertGreaterEqual(self.data["speedup_vs_dinov2"], 30.0)

    def test_figure_generated(self) -> None:
        self.assertTrue(FIG_PNG.is_file())
        self.assertGreater(FIG_PNG.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)

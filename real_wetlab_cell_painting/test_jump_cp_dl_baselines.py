#!/usr/bin/env python3
"""Verification tests for De-Confounded Interior-DMSO Broad JUMP-CP vs. Frozen DL Baselines."""
from __future__ import annotations

import json
import pathlib
import unittest

THIS_DIR = pathlib.Path(__file__).resolve().parent
RES_JSON = THIS_DIR / "jump_cp_dl_baselines_results.json"
FIG_PDF = THIS_DIR.parent / "figures" / "fields.pdf"


class TestJumpCPDeepLearningBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert RES_JSON.is_file(), f"Missing {RES_JSON}"
        cls.data = json.loads(RES_JSON.read_text(encoding="utf-8"))
        cls.m = cls.data["methods"]

    def test_all_eleven_methods_present(self) -> None:
        expected = {
            "fixed_thresholds",
            "zscore_fair_60",
            "zscore_fair_65_crossch",
            "rms_levels_65",
            "rms_levels_65_bgsub",
            "rms_moments_90",
            "rms_moments_90_bgsub",
            "resnet50_global",
            "resnet50_local",
            "dinov2_global",
            "dinov2_local",
        }
        self.assertEqual(set(self.m.keys()), expected)

    def test_weight_free_bgsub_matches_dinov2_balanced_and_leads_auroc(self) -> None:
        rm90 = self.m["rms_moments_90_bgsub"]["common_gain_0.2_5x"]
        dino = self.m["dinov2_local"]["common_gain_0.2_5x"]
        r50 = self.m["resnet50_local"]["common_gain_0.2_5x"]
        self.assertEqual(rm90["balanced_acc"], dino["balanced_acc"])
        self.assertGreater(rm90["auroc"], dino["auroc"])
        self.assertGreater(rm90["six_class_correct"], r50["six_class_correct"])
        # Exact CPU speedup on identical Xeon hardware
        self.assertGreater(self.m["dinov2_local"]["cpu_ms_per_field_xeon"] / self.m["rms_moments_90_bgsub"]["cpu_ms_per_field_xeon"], 20.0)
        self.assertGreater(self.m["resnet50_local"]["cpu_ms_per_field_xeon"] / self.m["rms_levels_65_bgsub"]["cpu_ms_per_field_xeon"], 150.0)

    def test_global_resnet50_degrades_under_gain_shift(self) -> None:
        self.assertLess(
            self.m["resnet50_global"]["common_gain_0.2_5x"]["six_class_correct"],
            self.m["resnet50_global"]["natural"]["six_class_correct"],
        )

    def test_figure_present(self) -> None:
        self.assertTrue(FIG_PDF.is_file())
        self.assertGreater(FIG_PDF.stat().st_size, 5_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""
test_the_well_later_ablation.py
===============================
Verification tests for the axis-corrected 35-regime (105 trajectories) Rayleigh-Benard
benchmark (9 dictionaries, strictly (Ra, Pr)-grouped nested CV, prospective 14-regime
unseen-Ra validation, and 6-readout/clipping ablation).
"""
from __future__ import annotations

import json
import pathlib
import unittest

THIS_DIR = pathlib.Path(__file__).resolve().parent
RES_JSON = THIS_DIR / "the_well_later_programs_ablation.json"
FIG_PDF = THIS_DIR.parent / "figures" / "convection.pdf"


class TestTheWellLaterAblation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert RES_JSON.is_file(), f"Missing {RES_JSON}"
        cls.data = json.loads(RES_JSON.read_text(encoding="utf-8"))
        cls.t1_35 = {r["program"]: r for r in cls.data["table1_9prog"]["35_settings"]}

    def test_all_nine_configurations_present(self) -> None:
        expected = {
            "Base",
            "Polymer",
            "Noise A",
            "Noise B",
            "Reduced",
            "Extension",
            "Base + ext.",
            "Polymer + ext.",
            "Noise B + ext.",
        }
        self.assertEqual(set(self.t1_35.keys()), expected)
        self.assertEqual(self.t1_35["Base"]["K"], 1102)
        self.assertEqual(self.t1_35["Reduced"]["K"], 20)
        self.assertEqual(self.t1_35["Extension"]["K"], 24)
        self.assertEqual(self.t1_35["Noise B + ext."]["K"], 1290)

    def test_calibration_reversal_on_35_regimes(self) -> None:
        red = self.t1_35["Reduced"]
        for prog in ("Base", "Polymer", "Noise A", "Noise B"):
            p = self.t1_35[prog]
            # Clean calibration at 10% test noise: Reduced (20) beats every large program
            self.assertGreater(p["Ra_10"], 3.5 * red["Ra_10"])
            self.assertGreater(p["Pr_10"], 3.5 * red["Pr_10"])
            # Noise-matched calibration at 10% test noise: every large program beats Reduced (20)
            self.assertLess(p["Ra_10m"], 0.5 * red["Ra_10m"])
            self.assertLess(p["Pr_10m"], 0.6 * red["Pr_10m"])
        # Restoring the 4 single-frame noisy diagnostics degrades both Ra and Pr under clean calibration
        self.assertGreater(self.t1_35["Extension"]["Ra_10"], 4.0 * red["Ra_10"])
        self.assertGreater(self.t1_35["Extension"]["Pr_10"], 4.0 * red["Pr_10"])

    def test_prospective_unseen_ra_and_readout_ablation(self) -> None:
        pr = self.data["prospective_14reg"]
        self.assertGreater(pr["Ra_Base"]["clean_to_10pct"], 5.0 * pr["Ra_Reduced"]["clean_to_10pct"])
        self.assertLess(pr["Ra_Base"]["matched_10pct"], 0.35 * pr["Ra_Reduced"]["matched_10pct"])
        self.assertLess(pr["Ra_Base"]["bracket_to_15pct"], 0.15)
        self.assertLess(pr["Pr_Base"]["bracket_to_15pct"], 0.15)

        ro = self.data["readout_ablation"]
        for fam in ("ridge_clip20", "ridge_clip8", "ridge_unclipped", "elasticnet", "huber", "mlp"):
            self.assertGreater(ro["Ra_Base"][fam]["clean_to_10"], ro["Ra_Reduced"][fam]["clean_to_10"])
            self.assertLess(ro["Ra_Base"][fam]["matched_10"], ro["Ra_Reduced"][fam]["matched_10"])
            self.assertGreater(ro["Pr_Base"][fam]["clean_to_10"], ro["Pr_Reduced"][fam]["clean_to_10"])
            self.assertLess(ro["Pr_Base"][fam]["matched_10"], ro["Pr_Reduced"][fam]["matched_10"])

    def test_figure_generated(self) -> None:
        self.assertTrue(FIG_PDF.is_file())
        self.assertGreater(FIG_PDF.stat().st_size, 5_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)

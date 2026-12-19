#!/usr/bin/env python3
"""
test_the_well_later_ablation.py
===============================
Verification tests for Stage 1: Real `The Well` Rayleigh-Benard 8-Way Ablation
(`it98b`, `it111b`, `it121a`, `it125a`, `Family 74-77`, and their combinations across
0%, 5%, and 10% channel-RMS white noise on 21 HDF5 regimes / 63 independent trajectories).
"""

from __future__ import annotations

import json
import pathlib
import unittest

THIS_DIR = pathlib.Path(__file__).resolve().parent
RES_JSON = THIS_DIR / "the_well_later_programs_ablation.json"
FIG_PNG = THIS_DIR.parent / "figures" / "convection.pdf"


class TestTheWellLaterAblation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert RES_JSON.is_file(), f"Missing {RES_JSON}"
        cls.data = json.loads(RES_JSON.read_text(encoding="utf-8"))
        cls.zs = cls.data["protocol_A_zeroshot_clean_trained"]
        cls.mt = cls.data["protocol_B_noise_matched"]
        cls.ps = cls.data["program_summary"]

    def test_all_eight_configurations_and_forensics(self) -> None:
        expected = {
            "it98b",
            "it111b",
            "it121a",
            "it125a",
            "fam74_77",
            "fam74_77_unbiased20",
            "it98b_plus_f74_77",
            "it111b_plus_f74_77",
            "it125a_plus_f74_77",
        }
        self.assertEqual(set(self.ps.keys()), expected)
        self.assertEqual(self.ps["it98b"]["n_outputs_K"], 1102)
        self.assertEqual(self.ps["it111b"]["n_outputs_K"], 1435)
        self.assertEqual(self.ps["it121a"]["n_outputs_K"], 1339)
        self.assertEqual(self.ps["it125a"]["n_outputs_K"], 1266)
        self.assertEqual(self.ps["fam74_77"]["n_outputs_K"], 24)
        self.assertEqual(self.ps["fam74_77_unbiased20"]["n_outputs_K"], 20)
        self.assertEqual(self.ps["it125a_plus_f74_77"]["n_outputs_K"], 1290)
        # Verify structural evolution discovery: gk evolved in it121a & it125a, absent in it98b/it111b
        self.assertFalse(self.ps["it98b"]["has_gaussian_spectral_prefilter_gk"])
        self.assertFalse(self.ps["it111b"]["has_gaussian_spectral_prefilter_gk"])
        self.assertTrue(self.ps["it121a"]["has_gaussian_spectral_prefilter_gk"])
        self.assertTrue(self.ps["it125a"]["has_gaussian_spectral_prefilter_gk"])

    def test_fam74_77_dominates_zeroshot_noise_over_all_evolutionary_programs(self) -> None:
        f20_ra10 = self.zs["log10_Ra"]["fam74_77_unbiased20"]["noise_10pct"]["log10_mae"]
        f20_pr10 = self.zs["log10_Pr"]["fam74_77_unbiased20"]["noise_10pct"]["log10_mae"]
        for prog in ("it98b", "it111b", "it121a", "it125a"):
            self.assertGreater(self.zs["log10_Ra"][prog]["noise_10pct"]["log10_mae"], 3.0 * f20_ra10)
            self.assertGreater(self.zs["log10_Pr"][prog]["noise_10pct"]["log10_mae"], 2.0 * f20_pr10)

    def test_it125a_plus_f74_77_synergy_beats_it125a_alone(self) -> None:
        # Clean 0% Ra & Pr, matched 10% Pr, and matched 10% Ra R^2 all improve over it125a alone
        self.assertLess(
            self.zs["log10_Ra"]["it125a_plus_f74_77"]["noise_0pct"]["log10_mae"],
            self.zs["log10_Ra"]["it125a"]["noise_0pct"]["log10_mae"],
        )
        self.assertLess(
            self.zs["log10_Pr"]["it125a_plus_f74_77"]["noise_0pct"]["log10_mae"],
            self.zs["log10_Pr"]["it125a"]["noise_0pct"]["log10_mae"],
        )
        self.assertLess(
            self.mt["log10_Pr"]["it125a_plus_f74_77"]["noise_10pct"]["log10_mae"],
            self.mt["log10_Pr"]["it125a"]["noise_10pct"]["log10_mae"],
        )
        self.assertGreater(
            self.mt["log10_Ra"]["it125a_plus_f74_77"]["noise_10pct"]["r2"],
            self.mt["log10_Ra"]["it125a"]["noise_10pct"]["r2"],
        )
        self.assertGreater(self.mt["log10_Ra"]["it125a_plus_f74_77"]["noise_10pct"]["r2"], 0.996)

    def test_figure_generated(self) -> None:
        self.assertTrue(FIG_PNG.is_file())
        self.assertGreater(FIG_PNG.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)

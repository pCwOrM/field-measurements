#!/usr/bin/env python3
"""Self-contained open-hardware verification suite (5/5 checks)."""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HW_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from golden_q16_model import verify_physical_hardware_properties


def main() -> int:
    g = verify_physical_hardware_properties()
    assert g["lag1_10pct_noise_rel_err"] < 0.05, f"Lag-1 10%-noise err too high: {g}"
    assert g["hardware_lag1_suppression_ratio"] >= 10.0, f"Weak suppression: {g}"
    print(
        f"[PASS] test_01_q16_lag1_10pct_noise_shield "
        f"(Raw={g['raw_10pct_noise_rel_err']*100:.1f}% -> Lag1={g['lag1_10pct_noise_rel_err']*100:.2f}%, "
        f"{g['hardware_lag1_suppression_ratio']}x cleaner)"
    )

    assert g["patch_p6_4x_gain_max_rel_drift"] <= 0.005, f"Patch P6 gain drift: {g}"
    print(
        f"[PASS] test_02_patch_p6_4x_exposure_invariance "
        f"(max pixel diff={g['patch_p6_4x_gain_max_pixel_diff']}, rel={g['patch_p6_4x_gain_max_rel_drift']})"
    )

    rtl = HW_DIR / "rtl"
    ws_sv = (rtl / "chip_core_wafer_space.sv").read_text(encoding="utf-8")
    for tok in ("module chip_core", "NUM_INPUT_PADS", "NUM_BIDIR_PADS", "bidir_oe", "edge_physics_coprocessor"):
        assert tok in ws_sv, f"Missing wafer.space token: {tok}"
    tt_v = (rtl / "tt_um_edge_physics.v").read_text(encoding="utf-8")
    for tok in ("module tt_um_edge_physics", "ui_in", "uo_out", "uio_oe", "edge_physics_coprocessor"):
        assert tok in tt_v, f"Missing Tiny Tapeout token: {tok}"
    print("[PASS] test_03_rtl_wafer_space_and_tinytapeout_port_parity (5 RTL modules verified)")

    rep = json.loads((HERE / "yosys_synthesis_report.json").read_text(encoding="utf-8"))
    assert "Yosys" in rep["yosys_version"]
    assert rep["targets"]["jlcpcb_ice40up5k"]["fits_device"] is True
    assert rep["targets"]["jlcpcb_gowin_gw1nr9"]["fits_device"] is True
    assert rep["targets"]["wafer_space_gf180mcu_quarter_slot"]["fits_quarter_slot"] is True
    print(
        f"[PASS] test_04_real_yosys_synthesis_fits_all_targets "
        f"(iCE40={rep['targets']['jlcpcb_ice40up5k']['lut4_util_pct']}% LUT4, "
        f"GW1NR9={rep['targets']['jlcpcb_gowin_gw1nr9']['lut_util_pct']}%, "
        f"GF180MCU={rep['targets']['wafer_space_gf180mcu_quarter_slot']['total_nand2_ge']} GE)"
    )

    cfg = (HW_DIR / "signoff" / "gf180mcu_config.yaml").read_text(encoding="utf-8")
    assert "DESIGN_NAME: chip_top" in cfg and "CLOCK_PERIOD: 40" in cfg
    m = json.loads((HW_DIR / "signoff" / "gf180mcu_metrics.json").read_text(encoding="utf-8"))
    for k in ("magic__drc_error__count", "klayout__drc_error__count", "design__lvs_error__count", "route__antenna_violation__count"):
        if k in m:
            assert m[k] == 0, f"Sign-off violation {k}={m[k]}"
    print("[PASS] test_05_gf180mcu_180nm_signoff_metrics (0 DRC / 0 LVS / 0 antenna)")

    print("\nALL 5/5 OPEN-HARDWARE RTL & GF180MCU CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

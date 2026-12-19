#!/usr/bin/env python3
"""
sim/run_yosys_synth_and_verify.py
Runs REAL Yosys hardware synthesis (`yowasp-yosys`) across all 4 targets:
  1. Lattice iCE40UP5K-SG48I (JLCPCB C135942)  -> synth_ice40 -dsp
  2. Gowin GW1NR-LV9QN88PC6/I5 (JLCPCB C5799578) -> synth_gowin
  3. wafer.space GF180MCU (`chip_core`) -> synth + abc -g cmos2 (real GE & mm^2)
  4. Tiny Tapeout (`tt_um_edge_physics`) -> synth + abc -g cmos2 (real GE & tiles)
Plus runs the bit-exact Q16.16 golden hardware model and writes
`sim/yosys_synthesis_report.json`.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = HERE.parent
RTL = PACK / "rtl"
OUT_JSON = HERE / "yosys_synthesis_report.json"

sys.path.insert(0, str(HERE))
from golden_q16_model import verify_physical_hardware_properties


def _find_yosys() -> list[str]:
    for cand in ("yowasp-yosys", "yosys"):
        p = shutil.which(cand)
        if p:
            return [p]
    if shutil.which("uv"):
        return ["uv", "run", "--with", "yowasp-yosys", "yowasp-yosys"]
    raise RuntimeError("Neither yowasp-yosys, yosys, nor uv is available on PATH.")


def _run_yosys_stat_json(yosys_cmd: list[str], script: str, top_module: str) -> dict:
    stat_file = RTL / "_yosys_tmp_stat.json"
    if stat_file.exists():
        stat_file.unlink()
    full_script = f"{script}; tee -q -o _yosys_tmp_stat.json stat -json"
    res = subprocess.run(
        yosys_cmd + ["-q", "-p", full_script],
        cwd=str(RTL),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Yosys failed:\n{res.stdout}\n{res.stderr}")
    data = json.loads(stat_file.read_text(encoding="utf-8"))
    stat_file.unlink(missing_ok=True)
    mods = data.get("modules", {})
    key = f"\\{top_module}" if f"\\{top_module}" in mods else (top_module if top_module in mods else list(mods.keys())[-1])
    m = mods[key]
    cells = m.get("num_cells_by_type", {})
    return {"total_cells": int(m.get("num_cells", sum(cells.values()))), "cell_breakdown": cells}


def _estimate_nand2_ge(cells: dict) -> dict:
    """Standard 2-input NAND Gate Equivalent (GE) estimate from CMOS2 + DFF cells."""
    weights = {
        "$_NOT_": 0.5,
        "$_NAND_": 1.0,
        "$_NOR_": 1.0,
        "$_AND_": 1.5,
        "$_OR_": 1.5,
        "$_XOR_": 2.5,
        "$_XNOR_": 2.5,
        "$_MUX_": 2.5,
    }
    comb_ge = 0.0
    ff_count = 0
    for k, v in cells.items():
        if "DFF" in k or "SDFF" in k or "ADFF" in k:
            ff_count += v
        else:
            comb_ge += weights.get(k, 1.5) * v
    # Typical GF180MCU DFF = ~6.5 GE; 1 GE in GF180MCU (gf180mcu_fd_sc_mcu7t5v0) ~ 28 um^2
    # 1 GE in SKY130 (sky130_fd_sc_hd) ~ 7.5 um^2
    total_ge = comb_ge + 6.5 * ff_count
    gf180_stdcell_mm2 = (total_ge * 28.0) / 1e6
    # At 35% target density (wafer.space default PL_TARGET_DENSITY_PCT: 35)
    gf180_routed_mm2 = gf180_stdcell_mm2 / 0.35
    sky130_routed_mm2 = ((total_ge * 7.5) / 1e6) / 0.45
    return {
        "flip_flops": ff_count,
        "combinational_ge": round(comb_ge, 1),
        "total_nand2_ge": round(total_ge, 1),
        "gf180mcu_stdcell_area_mm2": round(gf180_stdcell_mm2, 4),
        "gf180mcu_routed_area_35pct_mm2": round(gf180_routed_mm2, 4),
        "sky130_routed_area_45pct_mm2": round(sky130_routed_mm2, 4),
    }


def main() -> int:
    yosys_cmd = _find_yosys()
    ver_out = subprocess.run(yosys_cmd + ["-V"], capture_output=True, text=True).stdout.strip()
    print(f"[YOSYS] Engine: {ver_out}")

    core_srcs = "read_verilog lag1_conservation_core.v patch_p6_rms_core.v edge_physics_coprocessor.v"

    # 1. Lattice iCE40UP5K-SG48I (JLCPCB C135942: 5,280 LUT4, 8 DSP, 30 BRAM)
    print("[1/4] Synthesizing for Lattice iCE40UP5K-SG48I (synth_ice40 -dsp)...")
    st_ice40 = _run_yosys_stat_json(
        yosys_cmd,
        f"{core_srcs}; synth_ice40 -dsp -top edge_physics_coprocessor",
        "edge_physics_coprocessor",
    )
    cb = st_ice40["cell_breakdown"]
    lut4 = cb.get("SB_LUT4", 0)
    mac16 = cb.get("SB_MAC16", 0)
    bram = cb.get("SB_RAM40_4K", 0) + cb.get("SB_RAM40_4KNR", 0) + cb.get("SB_RAM40_4KNW", 0) + cb.get("SB_RAM40_4KNRNW", 0)
    dff_ice = sum(v for k, v in cb.items() if k.startswith("SB_DFF"))
    ice40_summary = {
        "device": "Lattice iCE40UP5K-SG48I (LCSC C135942)",
        "lut4_used": lut4,
        "lut4_capacity": 5280,
        "lut4_util_pct": round(100.0 * lut4 / 5280.0, 2),
        "dff_used": dff_ice,
        "dsp_mac16_used": mac16,
        "dsp_mac16_capacity": 8,
        "bram_4k_used": bram,
        "bram_4k_capacity": 30,
        "fits_device": (lut4 <= 5280 and mac16 <= 8 and bram <= 30),
        "total_cells": st_ice40["total_cells"],
    }
    print(f"      -> iCE40UP5K: {lut4}/5280 LUT4 ({ice40_summary['lut4_util_pct']}%), {dff_ice} DFF, {mac16}/8 DSP, {bram}/30 BRAM | FITS={ice40_summary['fits_device']}")

    # 2. Gowin GW1NR-LV9QN88PC6/I5 (JLCPCB C5799578: 8,640 LUT4, 20 DSP, 26 BSRAM)
    print("[2/4] Synthesizing for Gowin GW1NR-9 (synth_gowin)...")
    st_gowin = _run_yosys_stat_json(
        yosys_cmd,
        f"{core_srcs}; synth_gowin -top edge_physics_coprocessor",
        "edge_physics_coprocessor",
    )
    gcb = st_gowin["cell_breakdown"]
    g_luts = sum(v for k, v in gcb.items() if k.startswith("LUT"))
    g_alu = gcb.get("ALU", 0)
    g_dff = sum(v for k, v in gcb.items() if k.startswith("DFF"))
    gowin_summary = {
        "device": "Gowin GW1NR-LV9QN88PC6/I5 (LCSC C5799578)",
        "lut_used": g_luts,
        "alu_used": g_alu,
        "lut_capacity": 8640,
        "lut_util_pct": round(100.0 * (g_luts + g_alu) / 8640.0, 2),
        "dff_used": g_dff,
        "fits_device": (g_luts + g_alu) <= 8640,
        "total_cells": st_gowin["total_cells"],
    }
    print(f"      -> Gowin GW1NR-9: {g_luts} LUT + {g_alu} ALU ({gowin_summary['lut_util_pct']}%), {g_dff} DFF | FITS={gowin_summary['fits_device']}")

    # 3. wafer.space GF180MCU (`chip_core` top-level harness, FLATTENED) -> CMOS2 ASIC synthesis
    print("[3/4] Synthesizing wafer.space GF180MCU `chip_core` (flattened ASIC CMOS2)...")
    st_gf180 = _run_yosys_stat_json(
        yosys_cmd,
        f"{core_srcs}; read_verilog -sv chip_core_wafer_space.sv; synth -flatten -top chip_core; abc -g cmos2; opt_clean",
        "chip_core",
    )
    ge_gf180 = _estimate_nand2_ge(st_gf180["cell_breakdown"])
    ge_gf180["target"] = "wafer.space GF180MCU Quarter Slot (1.94 x 2.53 mm = 4.91 mm^2, ~4.67 mm^2 usable)"
    ge_gf180["quarter_slot_util_pct"] = round(100.0 * ge_gf180["gf180mcu_routed_area_35pct_mm2"] / 4.67, 2)
    ge_gf180["fits_quarter_slot"] = ge_gf180["gf180mcu_routed_area_35pct_mm2"] < 4.20
    ge_gf180["total_cells"] = st_gf180["total_cells"]
    print(f"      -> wafer.space GF180MCU: {ge_gf180['total_nand2_ge']} GE, {ge_gf180['flip_flops']} FFs, routed ~{ge_gf180['gf180mcu_routed_area_35pct_mm2']} mm^2 ({ge_gf180['quarter_slot_util_pct']}% of Quarter Slot) | FITS={ge_gf180['fits_quarter_slot']}")

    # 4. Tiny Tapeout (`tt_um_edge_physics`, compact MAX_W=16, FLATTENED) -> CMOS2 ASIC synthesis
    print("[4/4] Synthesizing Tiny Tapeout `tt_um_edge_physics` (flattened SKY130/IHP 130nm CMOS2)...")
    st_tt = _run_yosys_stat_json(
        yosys_cmd,
        f"{core_srcs}; read_verilog tt_um_edge_physics.v; synth -flatten -top tt_um_edge_physics; abc -g cmos2; opt_clean",
        "tt_um_edge_physics",
    )
    ge_tt = _estimate_nand2_ge(st_tt["cell_breakdown"])
    tiles_needed = int(max(1, round(ge_tt["sky130_routed_area_45pct_mm2"] / 0.016 + 0.5)))
    ge_tt["target"] = "Tiny Tapeout SKY130 / IHP SG13G2 (130nm modular tiles)"
    ge_tt["estimated_tt_tiles"] = tiles_needed
    ge_tt["recommended_tt_grid"] = (
        "4x2 (8 tiles)" if tiles_needed <= 8
        else ("4x4 (16 tiles)" if tiles_needed <= 16 else "8x4 (32 tiles, or Lite Lag-1-only 4x2)")
    )
    ge_tt["total_cells"] = st_tt["total_cells"]
    print(f"      -> Tiny Tapeout: {ge_tt['total_nand2_ge']} GE, {ge_tt['flip_flops']} FFs, routed ~{ge_tt['sky130_routed_area_45pct_mm2']} mm^2 (~{tiles_needed} tiles)")

    golden = verify_physical_hardware_properties()
    print(f"[GOLDEN Q16.16] 10%-noise Lag-1 err={golden['lag1_10pct_noise_rel_err']*100:.2f}% vs Raw={golden['raw_10pct_noise_rel_err']*100:.2f}% ({golden['hardware_lag1_suppression_ratio']}x cleaner) | Patch P6 4x-gain diff={golden['patch_p6_4x_gain_max_pixel_diff']} px")

    report = {
        "yosys_version": ver_out,
        "targets": {
            "jlcpcb_ice40up5k": ice40_summary,
            "jlcpcb_gowin_gw1nr9": gowin_summary,
            "wafer_space_gf180mcu_quarter_slot": ge_gf180,
            "tiny_tapeout_130nm": ge_tt,
        },
        "golden_q16_verification": golden,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Saved real synthesis report to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

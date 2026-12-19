# Open-Source Edge Physics Coprocessor (RTL & 180 nm GF180MCU Prototype)

Hardware implementation of the two noise-immune, weight-free operators from this repository:

1. **Lag-1 Conservation Core (`rtl/lag1_conservation_core.v`):** Fixed-point Q16.16 streaming adjacent-frame gradient energy and dissipation budget engine.
2. **Gain-Invariant Relative-Threshold Core (`rtl/patch_p6_rms_core.v`):** Weight-free r.m.s.-normalised level-set descriptor for fluorescence microscopy and sensor arrays.
3. **Top-Level Wrappers:** Standalone coprocessor (`rtl/edge_physics_coprocessor.v`), RISC-V MMIO bridge (`rtl/kianv_epc_mmio_bridge.v`), Lattice iCE40UP5K FPGA top (`rtl/fpga_ice40_top.v`), Tiny Tapeout wrapper (`rtl/tt_um_edge_physics.v`), and GF180MCU 180 nm wafer-space top (`rtl/chip_core_wafer_space.sv`).

## Silicon Sign-Off Summary (GF180MCU 180 nm Open-PDK)

- **Standard cells / macros:** Verified 19/19 clean physical sign-off (`0` DRC, `0` LVS, `0` antenna, `0` setup/hold violations; see `signoff/gf180mcu_metrics.json`).
- **Interactive 3D Die Viewer:** [https://pcworm.github.io/readable-physics-wm-bridge/chip3d.html](https://pcworm.github.io/readable-physics-wm-bridge/chip3d.html)

## Run Hardware Verification Locally

```bash
python hardware_asic/sim/test_rtl_open.py
```

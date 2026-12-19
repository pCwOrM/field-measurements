# Field Measurements

[![Verify Science, Figures & Lean 4](https://github.com/pCwOrM/field-measurements/actions/workflows/verify.yml/badge.svg)](https://github.com/pCwOrM/field-measurements/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Preprint DOI](https://img.shields.io/badge/Preprint-10.21203%2Frs.3.rs--12154003%2Fv1-teal.svg)](https://doi.org/10.21203/rs.3.rs-12154003/v1)

**Readable, weight-free Python measurement programs, source data tables, static AST/Lean 4.21.0 verification checks, and figure-reproduction scripts accompanying:**

> **Readable programs for noisy physical inference and foundation-model probing**  
> **Kamer Ali Yuksel**, **Volkan Dagli**, and **Daghan Dagli**  
> Preprint (CC BY 4.0): [https://doi.org/10.21203/rs.3.rs-12154003/v1](https://doi.org/10.21203/rs.3.rs-12154003/v1)

---

## System Requirements

- **Operating systems tested:** Ubuntu Linux 24.04 LTS (x86\_64, GitHub Actions CI & Dual Xeon evaluation host) and Windows 11 (x86\_64, Python 3.11); compatible with macOS 13+.
- **Core offline software dependencies (`requirements.txt`):** Python 3.11--3.13, `numpy >= 1.26`, `scipy >= 1.11`, `matplotlib >= 3.8`, `scikit-learn >= 1.3`. No GPU or non-standard hardware is required for offline verification or figure generation.
- **Optional full-benchmark dependencies (`pip install -e ".[full]"`):** `torch >= 2.2`, `torchvision >= 0.17`, `timm >= 1.0`, `h5py >= 3.10`, `requests >= 2.31`, `Pillow >= 10.0` (only needed to re-stream The Well HDF5 trajectories or re-run frozen ResNet50 / DINOv2 microscopy baselines on CPU/GPU).
- **Optional formal verification dependency:** Lean 4.21.0 (`leanprover/lean4:v4.21.0`, pinned in `lean-toolchain`; zero Mathlib dependencies).

## Installation Guide

Typical installation time on a standard desktop computer: **20--45 seconds** for the offline verification stack (`requirements.txt`), or **2--4 minutes** when adding optional PyTorch/HDF5 extras (`pip install -e ".[full]"`).

```bash
git clone https://github.com/pCwOrM/field-measurements.git
cd field-measurements
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Demo (Offline Verification in ~20 Seconds)

Run the end-to-end offline verification suite on a standard desktop CPU (typical runtime: **15--25 seconds**):

```bash
python verify_offline.py
```

**Expected output:** All 13 checks exit with status `0` and print `ALL 13 OFFLINE VERIFICATION CHECKS PASSED`:
1. Plug-and-play API smoke check verifying common `5x` gain invariance (`max drift < 1e-12`).
2. `analysis/check_decay.py`: reproduces all 45 synthetic decay means across 375 evaluations (`max diff < 5e-6`).
3. `analysis/motion.py --check`: verifies the 256-pair translating-sinusoid crossover (`d = 2.33 px` at `r = 0`, `0.034%` cancellation at `r = 0.75, d = 2 px`).
4. `physics_extension/run_spacing_check.py --check`: reproduces all 100 rows of the 4:1 anisotropic grid check (`max diff = 0.00e+00`).
5. `analysis/convection_checks/mismatched_noise.py --verify-csv`: validates all 128 rows of the 5-draw strictly `(Ra, Pr)`-grouped nested-CV mismatched-noise matrix.
6. `analysis/figures.py`: regenerates all **6 publication-ready vector PDF figures** into `figures/`.
7. Unit tests for conservation budgets (`7/7`), static AST screener (`5/5`, 120-function unit-test suite), genuine $N=96$ Cahn--Hilliard phase separation (`3/3`), interior-DMSO Broad JUMP-CP microscopy (`6/6`), and 35-regime Rayleigh--Bénard 5-draw / LOO / prospective / 6-readout checks (`7/7`).

### Minimal Python Usage Example

```python
import numpy as np
from field_measurements import extract_gain_invariant_microscopy

# 5-channel fluorescence microscopy field (C, H, W)
field = np.random.default_rng(0).uniform(0.1, 10.0, size=(5, 128, 128))
desc_1x = extract_gain_invariant_microscopy(field, subtract_bg=True)          # shape: (65,)
desc_5x = extract_gain_invariant_microscopy(field * 5.0, subtract_bg=True)    # 5x common exposure shift
assert np.allclose(desc_1x, desc_5x, atol=1e-9)
```

---

## Instructions for Use & Reproducing Manuscript Results

| Manuscript Section / Artifact | Reproduction Command | Scope & Notes |
| :--- | :--- | :--- |
| **Figures 1--6 (Vector PDFs)** | `python analysis/figures.py` | Regenerates all 6 figures deterministically from `analysis/*.csv` (`< 5 s`). |
| **Rayleigh--Bénard 35-Regime Noise & LOO** | `python real_pde_the_well_eval/run_the_well_35regime_master.py` | Streams all 35 validation HDF5 regimes of The Well (`105` trajectories, `~840 MiB`) by HTTP byte-range, evaluates native `(x, y)` features with non-periodic vertical wall stencils and strictly `(Ra, Pr)`-grouped nested CV across 5 draws, LOO, prospective `{1e7, 1e9}` split, and 6 read-out families. |
| **Cahn--Hilliard Phase Separation ($N=96$)** | `python cross_domain_benchmarks/run_cross_domain_benchmarks.py` | Runs 100 genuinely phase-separated Shen & Yang (2010) spectral trajectories across 5 noise seeds (`robust_28`, `with_raw_31`, `fft_24`, `joint_mu_30`). |
| **Broad JUMP-CP Interior-DMSO Microscopy** | `python real_wetlab_cell_painting/run_jump_cp_dl_baselines.py` | Downloads 1,080 raw 16-bit TIFFs (216 fields, 8 strictly interior DMSO wells `D14..M17`) from Broad S3 and benchmarks algebraic descriptors vs. frozen ResNet50 and DINOv2 under 3 optical regimes. |
| **Lean 4.21.0 Algebraic Checks** | `for f in formal_lean4/*.lean; do lean "$f"; done && python formal_lean4/verify_negative_controls.py` | Verifies 4 zero-`sorry` Lean 4.21.0 modules, 6 lowered `DimExpr` certificates (`ast_proof_gate/generated_ast_certificates/`), and 8 kernel-rejected negative controls. |

**Code Scope Note:** This repository contains all fixed measurement programs (`unified_formula_wm/` and `real_pde_the_well_eval/later_programs/`), analysis tables (`analysis/`), figure code, static AST checker, Lean 4.21.0 modules, and full end-to-end evaluation pipelines for the convection, decay, motion, anisotropic-grid, Cahn--Hilliard, and Broad JUMP-CP experiments. The upstream LLM program-evolution loop (`EvoForest`) and Walrus 1.3B checkpoint weights are hosted separately by their respective authors; the frozen Walrus probing summaries (`analysis/dense.csv`, `analysis/sparse.csv`) and clean-field bootstrap summaries (`analysis/parameter_errors.csv`, `analysis/gas.csv`) are bundled here for figure verification.

---

## Key Verified Results

- **Rayleigh--Bénard Calibration Reversal & 0--10% Bracket Across All 35 Validation Regimes (`105` trajectories, native `(x, y)` axes, strictly `(Ra, Pr)`-grouped nested CV):** At 10% noise after clean calibration, 20 noise-robust observables beat the 1,102-output base program (`0.367` vs. `2.592` $\log_{10}\mathrm{Ra}$ MAE; `0.171` vs. `0.654` $\log_{10}\mathrm{Pr}$ MAE). Matching 10% noise reverses the ranking (`0.098` vs. `0.257` on $\mathrm{Ra}$; `0.068` vs. `0.162` on $\mathrm{Pr}$), holding across 5 draws, leave-one-pair, leave-one-Prandtl, **5-decade leave-one-Rayleigh-out** (`2.598` vs. `0.619` clean -> `0.173` vs. `0.530` matched), prospective unseen-$\mathrm{Ra}$ validation on `{1e7, 1e9}` (`n = 42`: `2.537` vs. `0.486` clean -> `0.105` vs. `0.392` matched), and all 6 read-out families (clipped/unclipped Ridge, ElasticNet, Huber, MLP). A 0--10% multi-noise calibration bracket eliminates single-level mismatch fragility from 0% through unseen 15% noise (`0.098--0.143` $\log_{10}\mathrm{Ra}$, `0.067--0.103` $\log_{10}\mathrm{Pr}$, 5-draw mean).
- **Exact Motion vs. Correlated-Noise Crossover (`bias = C - D`):** Analytical and 256-pair verification (`d < 2.33 px` for independent noise; `0.034%` hidden cancellation at `r = 0.75, d = 2 px`).
- **Named-Dictionary Probing of Frozen Walrus 1.3B (`31x--33x` Faster GPU Feature Extraction):** Explains `61%`, `93%`, and `98%` of leading block-40 variance (12/12 single-formula wins over random convolutions) in `16 ms` vs. `493--533 ms` per clip on RTX 3090 (feature extraction only, without forecasting).
- **Cross-Domain Transfer:**
  - *Cahn--Hilliard ($N=96$ genuine phase separation, 5 draws):* Removing single-frame noisy diagnostics prevents clean-to-5% collapse (`R² = 0.617` vs. `-18.78` with raw diagnostics and `-24.68` for 2D radial FFT), while a 0--5% bracket rescues both readable observables (`R² = 0.906 / 0.851 / 0.669` on $\log_{10}M$ and `0.997 / 0.997 / 0.989` on $\log_{10}\epsilon$ across `0% / 5% / unseen 10%`) and the FFT baseline (`0.936 / 0.930 / 0.877`).
  - *Broad JUMP-CP Microscopy (1,080 raw 16-bit TIFFs, 8 strictly interior DMSO wells `D14..M17`, 108 test fields across 36 wells):* Subtracting the 1st-percentile dark pedestal lifts 65 relative-threshold scalars from `64/108` (`74.2%` bal.) to `84/108` (`90.0%` bal., `AUROC 0.950`), and adding 25 Fourier--Zernike moments reaches **`97/108` (`89.8%` six-class), `95.0%` balanced binary accuracy (`0/48` false positives), `94.4%` well-level six-class accuracy, and `AUROC = 0.971`** (leading all 11 methods, including locally rescaled DINOv2 `100/108, 95.0%, AUROC 0.962` and ResNet50 `92/108, 94.2%, AUROC 0.930`) with exact invariance under `0.2x--5x` common gain and `26x--33x` lower CPU latency (`13.6 ms` vs. `353--445 ms/field` on Dual Xeon), while per-channel z-scores (`84/108, 89.8%`) and locally rescaled DINOv2 survive independent per-channel gain + dark-offset shifts.

---

## Optional Companion Artifact (Outside Manuscript Scope)

- `hardware_asic/`: Open-source Q16.16 Verilog RTL prototypes (`lag1_conservation_core.v`, `patch_p6_rms_core.v`) and GF180MCU 180 nm sign-off metrics (`python hardware_asic/sim/test_rtl_open.py`). Tested in an optional workflow (`.github/workflows/optional-rtl.yml`) separate from the scientific manuscript CI.

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff). Upstream datasets (The Well, RealPDEBench, Broad Cell Painting Gallery) and pretrained baselines (Walrus, ResNet50, DINOv2) retain their original licences.

# Field Measurements

[![Verify Science, Figures, Lean 4 & Open RTL](https://github.com/pCwOrM/field-measurements/actions/workflows/verify.yml/badge.svg)](https://github.com/pCwOrM/field-measurements/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Preprint DOI](https://img.shields.io/badge/Preprint-10.21203%2Frs.3.rs--12154003%2Fv1-teal.svg)](https://doi.org/10.21203/rs.3.rs-12154003/v1)

**Readable, weight-free Python measurement programs, source data tables, static AST/Lean 4.21.0 verification checks, and figure-reproduction scripts accompanying:**

> **Readable programs for noisy physical inference and foundation-model probing**  
> **Kamer Ali Yuksel**, **Volkan Dagli**, and **Daghan Dagli**  
> Preprint (CC BY 4.0): [https://doi.org/10.21203/rs.3.rs-12154003/v1](https://doi.org/10.21203/rs.3.rs-12154003/v1)  
> Interactive 3D Showcase & Live WebGL Sandbox: [https://pcworm.github.io/readable-physics-wm-bridge/](https://pcworm.github.io/readable-physics-wm-bridge/)

---

## Key Results Verified in This Repository

- **Calibration Noise-Matching Reversal & Multi-Noise Bracket Protocol (The Well Rayleigh-Benard, 21 settings, 63 trajectories):** Under clean calibration at 10% test noise, 20 noise-robust observables beat the 1,102-output evolved base program (`0.369` vs. `2.389` MAE in `log10 Ra`). Under noise-matched calibration on the same 21 test trajectories, the ranking reverses (`0.108` vs. `0.361`), holding across 5 repeated draws, leave-one-pair / leave-one-Prandtl splits, and strictly parameter-grouped nested inner CV (`2.496 -> 0.097` vs. `0.362 -> 0.361`). Single-level noise calibration of the base program is brittle in both directions (e.g., 10%-to-clean error rises to `2.766`), whereas pooling `0%, 5%, 10%` training clips into a multi-noise calibration bracket keeps base errors low from clean fields to fresh unseen 15% noise (seed `202699`: `0.082-0.146` in `log10 Ra`, `0.073-0.120` in `log10 Pr`; strictly grouped nested CV `0.073-0.103` in `log10 Ra`, `0.074-0.106` in `log10 Pr`; `analysis/mismatched_noise.csv`).
- **Exact Motion vs. Correlated-Noise Crossover (`bias = C - D`):** Analytical and Monte Carlo verification over 256 noise pairs showing when pairing adjacent frames reduces gradient-energy bias (`d < 2.33 px` for independent noise; `d < 3.09 px` at correlation `r = 0.75`) and how motion can cancel correlated noise at a single exposure interval.
- **Named-Dictionary Probing of Frozen Walrus 1.3B (`31x-33x` Faster GPU Feature Extraction):** Explaining `61%`, `93%`, and `98%` of leading block-40 variance (12/12 single-formula wins over random convolutions) while running in `16 ms` vs. `493-533 ms` per clip on one NVIDIA RTX 3090 GPU (representation extraction only, without reproducing Walrus forecasts).
- **Pre-Execution Static AST Gate & Lean 4.21.0 Algebraic Checks:** Constructed 120-function unit-test suite (60 valid, 60 defective across 8 defect classes; separated in `0.68 ms/function`), 4 standalone zero-`sorry` Lean 4.21.0 algebraic modules, 6 lowered dimension expressions, and 8 kernel-rejected negative controls.
- **Cross-Domain Transfer:** Cahn-Hilliard phase separation (mobility `R²` dropping from `0.979` clean to `0.692` under clean-to-5% transfer and recovering to `0.958` under noise-matched calibration; interface width `0.958 -> 0.913 -> 0.968`) and Broad Institute JUMP-CP fluorescence microscopy (720 raw 16-bit TIFFs under `0.2x-5x` gain shifts: `60/72` six-class accuracy vs. `62-63/72` for locally scaled ResNet50 / DINOv2, and `95.8%-96.7%` balanced binary accuracy vs. `84.2%-92.5%` using 65 weight-free scalars in `21.23 ms/field` on CPU).

---

## Quickstart (30-Second Offline Verification)

```bash
git clone https://github.com/pCwOrM/field-measurements.git
cd field-measurements
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python verify_offline.py
```

`verify_offline.py` runs the plug-and-play API smoke check (`5x` gain drift `< 1e-15`), verifies all 45 analytical decay means (`375` evaluations), verifies the 256-pair motion/correlated-noise crossover, regenerates all **6 vector PDF figures** into `figures/`, executes the **120-mutation AST gate**, and runs the unit test suites.

### Minimal Python Usage Example

```python
import numpy as np
from field_measurements import extract_gain_invariant_microscopy

# 5-channel fluorescence microscopy field (C, H, W)
field = np.random.default_rng(0).uniform(0.1, 10.0, size=(5, 128, 128))
desc_1x = extract_gain_invariant_microscopy(field)          # shape: (65,)
desc_5x = extract_gain_invariant_microscopy(field * 5.0)    # 5x exposure shift
assert np.allclose(desc_1x, desc_5x, atol=1e-9)
```

---

## Repository Structure

| Directory | Contents |
| :--- | :--- |
| `field_measurements/` | Plug-and-play Python entry points (`pyproject.toml` installable) |
| `analysis/` | 14 source CSV tables (including `mismatched_noise.csv`), `figures.py`, `motion.py`, `check_decay.py`, and 5-draw / LOO `convection_checks/` |
| `unified_formula_wm/` | 73-family (1,102-output) and 77-family (1,126-output) readable continuum encoders |
| `physics_extension/` | Lag-1 conservation budgets, synthetic decay sweeps, and anisotropic grid-spacing checks |
| `ast_proof_gate/` | Pre-execution Python AST dimensional/defect screener (120-mutation benchmark) and 6 Lean 4 certificates |
| `formal_lean4/` | 4 standalone zero-`sorry` Lean 4.21.0 algebraic modules and 8 kernel-rejected negative controls (`NC01`--`NC08`) |
| `cross_domain_benchmarks/` | Cahn-Hilliard alloy phase separation benchmark and unit tests |
| `real_wetlab_cell_painting/` | Broad JUMP-CP (`cpg0000-jump-pilot`) cross-plate wet-lab benchmark vs. frozen ResNet50 and DINOv2 |
| `real_pde_the_well_eval/` | The Well Rayleigh-Benard 21-regime noise evaluation, evolved programs (`it111b`, `it121a`, `it125a`), and 5-draw LOO |

---

## Lean 4 Verification (Optional)

With Lean 4.21.0 (`lean-toolchain`, zero Mathlib dependencies):

```bash
for f in formal_lean4/*.lean; do lean "$f"; done
for f in ast_proof_gate/generated_ast_certificates/ASTCert_cand_*.lean; do lean "$f"; done
python formal_lean4/verify_negative_controls.py
```

Lean certifies the stated mathematical identities and lowered dimension expressions; it does not verify the Python-to-Lean translator, floating-point arithmetic, or empirical dataset scores.

---

## Optional Companion Artifact (Outside Manuscript Scope)

- `hardware_asic/`: Open-source Q16.16 Verilog RTL prototypes (`lag1_conservation_core.v`, `patch_p6_rms_core.v`) and GF180MCU 180 nm sign-off metrics (`python hardware_asic/sim/test_rtl_open.py`), accompanied by an interactive 3D die viewer at [chip3d.html](https://pcworm.github.io/readable-physics-wm-bridge/chip3d.html). This open-hardware exploration is separate from and outside the scope of the accompanying scientific manuscript.

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff). Upstream datasets (The Well, RealPDEBench, Broad Cell Painting Gallery) and pretrained baselines (Walrus, ResNet50, DINOv2) retain their original licences.

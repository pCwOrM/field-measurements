# Data behind the figures

Run `python analysis/figures.py` from the repository root with Python 3, NumPy and Matplotlib to regenerate the six vector PDF figures into `figures/`.

| Data | Observation and source |
| --- | --- |
| `convection.csv` | Nine dictionaries on all 35 Rayleigh--Bénard validation settings (105 trajectories, native `(x, y)` axes, non-periodic wall stencils, strictly `(Ra, Pr)`-grouped nested CV; Extended Data Table 1). |
| `mismatched_noise.csv` | Five-draw 4x4 mismatched-noise and 0--10% multi-noise bracket matrix across 0%, 5% (seeds 202651--55), 10% (seeds 202611--15) and unseen 15% (seeds 202691--95) test noise for both 35-setting and 21-setting splits under strictly `(Ra, Pr)`-grouped nested CV (Extended Data Table 3). |
| `convection_checks/summary.csv` | Five-draw repeated and leave-one-out (`pair`, `Prandtl`, `Rayleigh`) summaries on both 35-setting (5 Rayleigh decades) and 21-setting (3 Rayleigh decades) splits (Extended Data Table 2). |
| `cahn_hilliard.csv` | Five-draw calibration-mismatch and 0--5% bracket results on 100 genuinely phase-separated $N=96$ Shen & Yang (2010) Cahn--Hilliard alloys (`robust_28`, `with_raw_31`, `fft_24` radial FFT baseline, `joint_mu_30`). |
| `fields.csv` | De-confounded interior-DMSO Broad JUMP-CP cross-plate benchmark (216 fields, 1,080 raw 16-bit TIFFs; 8 strictly interior DMSO wells `D14..M17`; 108 train / 108 test = 48 interior DMSO + 60 treated across 36 wells; well-grouped 4-fold inner CV; 3 optical regimes including independent per-channel gains + 150 ADU dark offset). |
| `motion.csv` | Signed errors and means over 256 noise pairs reused across shifts and correlations (`python analysis/motion.py --check`). |
| `spacing.csv` | Four combinations of derivative units and boundary mask over 25 polytropic exponents on a $128\times 128$ 4:1 anisotropic grid (`python physics_extension/run_spacing_check.py --check`). |
| `decay.csv` and `anisotropy.csv` | Synthetic decay sweeps (375 evaluations; `python analysis/check_decay.py`) and 25-case unequal-spacing gas benchmark. |
| `parameter_errors.csv` and `gas.csv` | Paired trajectory bootstrap summaries from the frozen and starting programs and direct adiabatic-index extrapolation. |
| `sparse.csv` and `dense.csv` | Frozen Walrus 1.3B block-40 activation probe summaries (dense 16-PC variance and 1-scalar orthogonal forward selection). |

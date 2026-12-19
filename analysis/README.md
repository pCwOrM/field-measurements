# Data behind the figures

Run `python analysis/figures.py` from the extracted archive root with Python 3, NumPy and Matplotlib to regenerate the six vector figures. Compile `main.tex` with a current TeX distribution and BibTeX. A compiled bibliography is included. The optional code link is configured in `code_url.tex`.

| Data | Observation and source |
| --- | --- |
| convection.csv | Nine dictionaries on the same 21 held-out convection trajectories, trained clean or with matched noise. SE refers to absolute errors across settings. The periodic coordinate is first for the extension. |
| convection_checks/ | Predictions, per-draw errors and summaries for the repeated 10% noise draws and withheld Rayleigh--Prandtl pairs, Prandtl numbers and Rayleigh numbers (Extended Data Table 2), with the scripts that produce them. |
| motion.csv | Signed errors and means over 256 noise pairs reused across shifts and correlations. Run `python analysis/motion.py` to regenerate the table. |
| spacing.csv | Four combinations of derivative units and boundary mask at fixed slope cutoffs over 25 exponents. The validation repository includes the numerical routines and `spacing.py`. |
| parameter_errors.csv | Paired trajectory bootstrap summaries from the frozen and starting programs. |
| decay.csv and anisotropy.csv | Synthetic decay sweeps and the 25-case unequal-spacing gas benchmark. |
| gas.csv | Direct and fitted estimates by split. Count trajectories as clusters. |
| sparse.csv and dense.csv | Walrus component scores and dense read-out summaries. The basis uses all analysed clips. |
| fields.csv | Held-out counts reconstructed from six-class accuracy, binary accuracy and control recall. Balanced accuracy averages rates on 12 controls and 60 treated fields. The two test plates limit generalisation. |

The CSVs are reduced experimental summaries. The validation code generates the underlying results from analytic fields or separately obtained data. Run `python analysis/check_decay.py` for an independent NumPy reconstruction of all 45 mean errors over 375 synthetic evaluations. It checks rounding to five decimal places.

**Convection checks.** `convection_checks/` reuses the 63 clips (21 settings, three trajectories) and two fixed measurement sets, the 1,102-quantity base program and the 20 retained measurements. Use Python 3 with NumPy, h5py and requests, and a checkout of the validation repository. `fetch.py` reads frames 120-127 of each trajectory from The Well by byte-range requests (about 504 MiB). `extract.py` computes both sets of measurements on the clean clips and on five new noise draws (seeds 202611-202615) as well as the original draw (202610), taking about 3.5 minutes with four workers. `evaluate.py` fits the ridge read-outs and writes `predictions.csv` (every held-out prediction), `by_draw.csv` and `summary.csv`. `by_draw.csv` and `summary.csv` are means of the absolute errors in `predictions.csv`. By default `evaluate.py` uses the NumPy dual-form solver in `dual.py`, which matched the original solver's predictions to within 1e-12 on the original draw. Pass `--repo` to use the original solver instead. On our macOS system the original solver printed floating-point warnings from matrix multiplication, although its predictions were finite. The recomputed errors agree with `convection.csv` to four decimal places except for the base program's clean-calibration Prandtl error at 10% noise (0.5089 recomputed, 0.5090 stored).

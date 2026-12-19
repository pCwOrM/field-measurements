"""Evaluate and verify the 5-draw 4x4 mismatched-noise and multi-noise bracket matrix.

Verifies the 128-row ``analysis/mismatched_noise.csv`` table covering both the
primary 35-setting Rayleigh--Bénard validation suite (105 trajectories across
Ra in {1e6..1e10} x 7 Pr) and the 21-setting 3-Rayleigh-decade subset under
strictly (Ra, Pr)-grouped 5-fold inner cross-validation across 5 independent
noise draws at 5%, 10%, and unseen 15% noise.

Usage:
  Offline verification of the bundled CSV (default):
      python analysis/convection_checks/mismatched_noise.py --verify-csv

  Full recomputation from The Well validation HDF5 streams:
      python analysis/convection_checks/mismatched_noise.py --run
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np


DEFAULT_ALPHAS = np.logspace(-2, 6, 17)


def fit_grouped_nested_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    alphas: np.ndarray = DEFAULT_ALPHAS,
):
    """Strictly parameter-grouped 5-fold inner CV with per-fold standardisation."""
    uniq_g = np.unique(groups_tr)
    rng = np.random.default_rng(12345)
    g_folds = np.array_split(rng.permutation(uniq_g), 5)

    best_a, best_mse = float(alphas[0]), float("inf")
    for a in alphas:
        sq_errs = []
        for f in range(5):
            va_mask = np.isin(groups_tr, g_folds[f])
            tr_mask = ~va_mask
            mu_f = np.mean(X_tr[tr_mask], axis=0)
            sd_f = np.std(X_tr[tr_mask], axis=0)
            sd_f = np.where(sd_f < 1e-8, 1.0, sd_f)
            Z_tr = np.clip((X_tr[tr_mask] - mu_f) / sd_f, -20.0, 20.0)
            Z_va = np.clip((X_tr[va_mask] - mu_f) / sd_f, -20.0, 20.0)
            ym_f = float(np.mean(y_tr[tr_mask]))
            K = Z_tr @ Z_tr.T + float(a) * np.eye(Z_tr.shape[0])
            w = Z_tr.T @ np.linalg.solve(K, y_tr[tr_mask] - ym_f)
            sq_errs.extend(((ym_f + Z_va @ w - y_tr[va_mask]) ** 2).tolist())
        mse = float(np.mean(sq_errs))
        if mse < best_mse:
            best_mse, best_a = mse, float(a)

    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = np.clip((X_tr - mu) / sd, -20.0, 20.0)
    ym = float(np.mean(y_tr))
    K = Z @ Z.T + best_a * np.eye(Z.shape[0])
    w = Z.T @ np.linalg.solve(K, y_tr - ym)
    return w, mu, sd, ym, best_a


def run_mismatched_matrix(out_csv: Path) -> Path:
    """Recompute the full 5-draw 35-setting and 21-setting mismatched-noise table.

    Delegates to ``real_pde_the_well_eval/run_the_well_35regime_master.py``,
    which streams all 35 Rayleigh--Bénard validation regimes from The Well and
    writes the 128-row table to ``analysis/mismatched_noise.csv``.
    """
    repo_root = Path(__file__).resolve().parents[2]
    runner = repo_root / "real_pde_the_well_eval" / "run_the_well_35regime_master.py"
    if not runner.is_file():
        raise FileNotFoundError(
            f"Master 35-regime runner not found at {runner}. "
            "Run from a full checkout of the companion repository."
        )
    subprocess.run([sys.executable, str(runner)], cwd=str(repo_root), check=True)
    generated = repo_root / "analysis" / "mismatched_noise.csv"
    if out_csv.resolve() != generated.resolve():
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(generated, out_csv)
    return out_csv


def verify_stored_table(csv_path: Path) -> None:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 128, f"Expected 128 rows, got {len(rows)}"
    lookup = {
        (
            r["subset"],
            r["target"],
            r["train_regime"],
            r["program"],
            int(r["test_noise_pct"]),
        ): float(r["log10_mae"])
        for r in rows
    }
    # Verify exact 5-draw strictly grouped nested CV bounds on 35_settings and 21_settings
    assert abs(lookup[("35_settings", "Ra", "0%", "base", 10)] - 2.5927) < 1e-4
    assert abs(lookup[("35_settings", "Ra", "0%", "reduced", 10)] - 0.3542) < 1e-4
    assert abs(lookup[("35_settings", "Ra", "10%", "base", 10)] - 0.1048) < 1e-4
    assert abs(lookup[("35_settings", "Ra", "10%", "base", 0)] - 1.5583) < 1e-4
    assert abs(lookup[("35_settings", "Ra", "Bracket(0,5,10%)", "base", 0)] - 0.0979) < 1e-4
    assert abs(lookup[("35_settings", "Ra", "Bracket(0,5,10%)", "base", 15)] - 0.1432) < 1e-4
    assert abs(lookup[("35_settings", "Pr", "Bracket(0,5,10%)", "base", 15)] - 0.1030) < 1e-4
    assert abs(lookup[("21_settings", "Ra", "Bracket(0,5,10%)", "base", 15)] - 0.1093) < 1e-4
    print(
        "mismatched_noise.csv verified: 128 rows (35-setting & 21-setting 5-draw strictly grouped nested CV), reversal and 0-10% bracket bounds OK."
    )


def main() -> None:
    default_csv = Path(__file__).resolve().parents[1] / "mismatched_noise.csv"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-csv",
        nargs="?",
        const=default_csv,
        type=Path,
        help="Verify stored mismatched_noise.csv table offline",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Recompute mismatched_noise.csv via real_pde_the_well_eval/run_the_well_35regime_master.py",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_csv,
        help="Output CSV path when using --run",
    )
    args = parser.parse_args()

    if args.run:
        written = run_mismatched_matrix(args.out)
        verify_stored_table(written)
    else:
        verify_stored_table(args.verify_csv or default_csv)


if __name__ == "__main__":
    main()

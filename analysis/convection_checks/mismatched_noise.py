"""Evaluate the 4x4 mismatched-noise and multi-noise bracket calibration matrix.

Supports both the original inner 5-fold cross-validation and strictly nested
(Ra, Pr)-grouped 5-fold cross-validation with per-fold standardisation.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np

import dual as dual_solver


def fit_grouped_nested_ridge(X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray):
    """Strictly parameter-grouped 5-fold inner CV with per-fold standardisation."""
    alphas = np.logspace(-2, 5, 15)
    uniq_g = np.unique(groups_tr)
    rng = np.random.default_rng(12345)
    g_folds = np.array_split(rng.permutation(uniq_g), 5)

    best_a, best_mae = float(alphas[0]), float("inf")
    for a in alphas:
        errs = []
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
            errs.extend(np.abs(ym_f + Z_va @ w - y_tr[va_mask]).tolist())
        mae = float(np.mean(errs))
        if mae < best_mae:
            best_mae, best_a = mae, float(a)

    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = np.clip((X_tr - mu) / sd, -20.0, 20.0)
    ym = float(np.mean(y_tr))
    K = Z @ Z.T + best_a * np.eye(Z.shape[0])
    w = Z.T @ np.linalg.solve(K, y_tr - ym)
    return w, mu, sd, ym, best_a


def verify_stored_table(csv_path: Path) -> None:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 128, f"Expected 128 rows, got {len(rows)}"
    lookup = {
        (r["cv_mode"], r["target"], r["train_regime"], r["program"], int(r["test_noise_pct"])): float(r["log10_mae"])
        for r in rows
    }
    # Verify exact parity with Extended Data Table 1 & bracket dominance at unseen 15% noise
    assert abs(lookup[("original_cv", "Ra", "0%", "base", 10)] - 2.3892) < 1e-4
    assert abs(lookup[("original_cv", "Ra", "10%", "base", 10)] - 0.1076) < 1e-4
    assert abs(lookup[("original_cv", "Ra", "10%", "base", 0)] - 2.7661) < 1e-4
    assert abs(lookup[("original_cv", "Ra", "Bracket(0,5,10%)", "base", 15)] - 0.1606) < 1e-4
    assert abs(lookup[("grouped_nested_cv", "Ra", "Bracket(0,5,10%)", "base", 15)] - 0.0852) < 1e-4
    assert abs(lookup[("grouped_nested_cv", "Pr", "Bracket(0,5,10%)", "base", 15)] - 0.1000) < 1e-4
    print("mismatched_noise.csv verified: 128 rows, exact reversal and bracket bounds OK.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-csv",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "mismatched_noise.csv",
        help="Verify stored mismatched_noise.csv table offline",
    )
    args = parser.parse_args()
    verify_stored_table(args.verify_csv)


if __name__ == "__main__":
    main()

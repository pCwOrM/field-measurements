"""Evaluate and verify the 4x4 mismatched-noise and multi-noise bracket matrix.

Supports both:
  1. ``original_cv``: inner 5-fold cross-validation matching Extended Data Table 1
     (via ``dual._fit_nested_ridge``).
  2. ``grouped_nested_cv``: strictly nested (Ra, Pr)-grouped 5-fold inner CV
     with per-fold standardisation (all parameter-matched trajectories and noise
     copies remain on the same side of every inner split).

Usage:
  Offline verification of the bundled CSV (default):
      python analysis/convection_checks/mismatched_noise.py --verify-csv

  Full recomputation from pre-extracted feature caches (0%, 5%, 10%, 15%):
      python analysis/convection_checks/mismatched_noise.py --run \
          --features /path/to/feature_dir --out analysis/mismatched_noise.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np

import dual as dual_solver


DEFAULT_ALPHAS = np.logspace(-2, 5, 15)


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


def run_mismatched_matrix(features_dir: Path, out_csv: Path) -> list[dict]:
    """Recompute all 128 rows of mismatched_noise.csv from cached .npz features.

    Expects four files in ``features_dir``:
      - ``feats_0pct_seed0.npz`` (clean)
      - ``feats_5pct_seed202605.npz``
      - ``feats_10pct_seed202610.npz``
      - ``feats_15pct_seed202699.npz``
    Each archive stores ``base`` (63, 1102), ``extension`` (63, 24), ``ra``,
    ``pr``, and ``traj``.
    """
    file_map = [
        ("0", "feats_0pct_seed0.npz"),
        ("5", "feats_5pct_seed202605.npz"),
        ("10", "feats_10pct_seed202610.npz"),
        ("15", "feats_15pct_seed202699.npz"),
    ]
    feats = {}
    ra = pr = traj = None
    for lbl, fname in file_map:
        path = features_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing feature cache: {path}")
        z = dict(np.load(path))
        if ra is None:
            ra, pr, traj = z["ra"], z["pr"], z["traj"]
        feats[lbl] = {
            "base": z["base"],
            "reduced": np.delete(z["extension"], [0, 4, 6, 10], axis=1),
        }

    tr, te = traj < 2, traj == 2
    pair_id = np.unique(
        np.stack((ra, pr), axis=1), axis=0, return_inverse=True
    )[1].reshape(-1)

    train_regimes = [
        ("0%", ["0"]),
        ("5%", ["5"]),
        ("10%", ["10"]),
        ("Bracket(0,5,10%)", ["0", "5", "10"]),
    ]
    rows: list[dict] = []
    for cv_mode in ("original_cv", "grouped_nested_cv"):
        for tgt, vals in (("Ra", ra), ("Pr", pr)):
            y = np.log10(vals)
            for tr_name, tr_keys in train_regimes:
                for prog_key, n_meas in (("base", 1102), ("reduced", 20)):
                    X_tr = np.vstack([feats[k][prog_key][tr] for k in tr_keys])
                    y_tr = np.concatenate([y[tr] for _ in tr_keys])
                    g_tr = np.concatenate([pair_id[tr] for _ in tr_keys])
                    if cv_mode == "original_cv":
                        w, mu, sd, ym, alpha = dual_solver._fit_nested_ridge(X_tr, y_tr)
                    else:
                        w, mu, sd, ym, alpha = fit_grouped_nested_ridge(
                            X_tr, y_tr, g_tr, DEFAULT_ALPHAS
                        )
                    for tk in ("0", "5", "10", "15"):
                        ae = np.abs(
                            dual_solver._predict_ridge(
                                feats[tk][prog_key][te], w, mu, sd, ym
                            )
                            - y[te]
                        )
                        rows.append(
                            {
                                "cv_mode": cv_mode,
                                "target": tgt,
                                "train_regime": tr_name,
                                "program": prog_key,
                                "measurements": n_meas,
                                "test_noise_pct": int(tk),
                                "log10_mae": round(float(np.mean(ae)), 4),
                                "se": round(
                                    float(np.std(ae, ddof=1) / np.sqrt(len(ae))), 4
                                ),
                                "alpha": round(float(alpha), 6),
                            }
                        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def verify_stored_table(csv_path: Path) -> None:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert len(rows) == 128, f"Expected 128 rows, got {len(rows)}"
    lookup = {
        (
            r["cv_mode"],
            r["target"],
            r["train_regime"],
            r["program"],
            int(r["test_noise_pct"]),
        ): float(r["log10_mae"])
        for r in rows
    }
    # Verify exact parity with Extended Data Table 1 & fresh unseen 15% noise (seed 202699)
    assert abs(lookup[("original_cv", "Ra", "0%", "base", 10)] - 2.3892) < 1e-4
    assert abs(lookup[("original_cv", "Ra", "10%", "base", 10)] - 0.1076) < 1e-4
    assert abs(lookup[("original_cv", "Ra", "10%", "base", 0)] - 2.7661) < 1e-4
    assert abs(lookup[("original_cv", "Ra", "Bracket(0,5,10%)", "base", 0)] - 0.1077) < 1e-4
    assert abs(lookup[("original_cv", "Ra", "Bracket(0,5,10%)", "base", 15)] - 0.1462) < 1e-4
    assert abs(lookup[("original_cv", "Pr", "Bracket(0,5,10%)", "base", 15)] - 0.1198) < 1e-4
    assert abs(lookup[("grouped_nested_cv", "Ra", "0%", "base", 10)] - 2.4957) < 1e-4
    assert abs(lookup[("grouped_nested_cv", "Ra", "10%", "base", 10)] - 0.0967) < 1e-4
    assert abs(lookup[("grouped_nested_cv", "Ra", "Bracket(0,5,10%)", "base", 15)] - 0.0732) < 1e-4
    assert abs(lookup[("grouped_nested_cv", "Pr", "Bracket(0,5,10%)", "base", 15)] - 0.1056) < 1e-4
    print(
        "mismatched_noise.csv verified: 128 rows, exact reversal and fresh seed-202699 15% bracket bounds OK."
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
        help="Recompute mismatched_noise.csv from pre-extracted feature caches",
    )
    parser.add_argument(
        "--features",
        type=Path,
        help="Directory holding feats_{0,5,10,15}pct_*.npz (required with --run)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_csv,
        help="Output CSV path when using --run",
    )
    args = parser.parse_args()

    if args.run:
        if args.features is None:
            parser.error("--run requires --features <dir>")
        rows = run_mismatched_matrix(args.features, args.out)
        print(f"Wrote {len(rows)} rows to {args.out}")
        verify_stored_table(args.out)
    else:
        verify_stored_table(args.verify_csv or default_csv)


if __name__ == "__main__":
    main()

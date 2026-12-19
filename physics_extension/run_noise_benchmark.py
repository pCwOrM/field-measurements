#!/usr/bin/env python3
"""
run_noise_benchmark.py
======================
Reproducible Phase 2.2 multi-PDE stress benchmark quantifying the exact noise immunity,
partial-observation stability, and anisotropic grid accuracy of:
  1. Pointwise 2nd-order Laplacian OLS baseline (mirroring `it98b.py` `_feat_4`),
  2. Raw 1st-order integral conservation budgets (Reynolds-Orr / Batchelor-Yaglom / Shraiman-Siggia),
  3. Lag-1 Unbiased 1st-Order Integral Budgets (`Family 74..76`, zero noise-floor bias),
  4. Anisotropic `dx/dy`-scaled Compressible Euler gamma (`Patch P4` vs unscaled pixel `fd`).

Evaluated across 4 continuum PDE parameter sweeps (25 clips each = 100 clips per condition):
  - Sweep A: 2D Decaying Navier-Stokes / Shear Flow (`Re = 1/nu` across 1.5 decades)
  - Sweep B: Multi-Scale Passive Scalar Advection-Diffusion (`Sc = nu/D`, scale separation k_u != k_s)
  - Sweep C: Multi-Scale Thermal-Kinetic Convection (`Pr = nu/kappa`, scale separation k_u != k_s)
  - Sweep D: Anisotropic 4:1 Baroclinic Compressible Euler (`gamma in [1.10, 1.80]`, 25 unseen gases)

Outputs:
  - `benchmark_results.json`
  - `benchmark_summary.csv`
  - `figures/fig1_noise_robustness_3methods.png` (300 DPI)
  - `figures/fig2_prandtl_and_euler_anisotropy.png` (300 DPI)
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
CODE_AUDIT_DIR = REPO_ROOT / "unified_formula_wm"
if str(CODE_AUDIT_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_AUDIT_DIR))

from families_74_77 import (
    compute_families_74_77_single,
    estimate_pointwise_laplacian_baseline,
)
from it98b_patch_primitives import estimate_polytropic_gamma


def _make_multiscale_clip(
    nu: float,
    diffusivity: float,
    k_u: int,
    k_s: int,
    T: int = 8,
    H: int = 128,
    W: int = 128,
    dt: float = 0.01,
    noise_frac: float = 0.0,
    partial_crop: bool = False,
    seed: int = 0,
) -> Tuple[np.ndarray, float, float, float]:
    """Generate analytical 2D decaying Navier-Stokes + multi-scale scalar/thermal clip."""
    Lx = 2.0 * math.pi
    Ly = 2.0 * math.pi
    dx = Lx / H
    dy = Ly / W
    XX, YY = np.meshgrid(np.arange(H) * dx, np.arange(W) * dy, indexing="ij")

    clip = np.zeros((T, 12, H, W), dtype=np.float64)
    for ti in range(T):
        t = ti * dt
        du = math.exp(-2.0 * nu * (k_u ** 2) * t)
        ds = math.exp(-2.0 * diffusivity * (k_s ** 2) * t)
        ux = np.sin(k_u * XX) * np.cos(k_u * YY) * du
        uy = -np.cos(k_u * XX) * np.sin(k_u * YY) * du
        s = np.sin(k_s * XX) * np.sin(k_s * YY) * ds
        p = -0.25 * (np.cos(2.0 * k_u * XX) + np.cos(2.0 * k_u * YY)) * (du ** 2)
        clip[ti, 0] = s
        clip[ti, 1] = p
        clip[ti, 2] = ux
        clip[ti, 3] = uy

    if noise_frac > 0.0:
        rng = np.random.default_rng(seed)
        for c in (0, 1, 2, 3):
            rms = float(np.sqrt(np.mean(clip[:, c] ** 2))) + 1e-12
            clip[:, c] += rng.normal(0.0, noise_frac * rms, size=clip[:, c].shape)

    if partial_crop:
        # Central 50% observation window (64x64 out of 128x128)
        h0, h1 = H // 4, 3 * H // 4
        w0, w1 = W // 4, 3 * W // 4
        clip = clip[:, :, h0:h1, w0:w1].copy()

    return clip, dx, dy, dt


def run_diffusion_sweeps() -> Dict[str, object]:
    """Run Re, Sc, and Pr sweeps across 0%, 1%, 5%, 10% noise + 50% partial crop."""
    n_clips = 25
    conditions = [
        ("clean_0pct", 0.00, False),
        ("noise_1pct", 0.01, False),
        ("noise_5pct", 0.05, False),
        ("noise_10pct", 0.10, False),
        ("partial_50pct_noise_5pct", 0.05, True),
    ]

    # Deterministic parameter grids spanning realistic physical ranges
    nu_grid = np.geomspace(0.015, 0.25, n_clips)
    sc_grid = np.geomspace(0.25, 16.0, n_clips)
    pr_grid = np.geomspace(0.20, 20.0, n_clips)

    summary_rows: List[Dict[str, object]] = []
    pr_scatter_5pct: Dict[str, List[float]] = {
        "log10_pr_true": [],
        "log10_pr_lap2": [],
        "log10_pr_raw1": [],
        "log10_pr_lag1": [],
    }

    for cond_name, noise_frac, partial_crop in conditions:
        err_re = {"lap2": [], "raw1": [], "lag1": []}
        err_sc = {"lap2": [], "raw1": [], "lag1": []}
        err_pr = {"lap2": [], "raw1": [], "lag1": []}

        for idx in range(n_clips):
            # --- Sweep A: Reynolds (nu = 1/Re) ---
            nu = float(nu_grid[idx])
            re_true = 1.0 / nu
            clip, dx, dy, dt = _make_multiscale_clip(
                nu=nu, diffusivity=nu, k_u=2, k_s=2,
                noise_frac=noise_frac, partial_crop=partial_crop, seed=1000 + idx,
            )
            f24 = compute_families_74_77_single(clip, dx, dy, dt)
            base = estimate_pointwise_laplacian_baseline(clip, dx, dy, dt)

            re_lap2 = 1.0 / max(base["nu_lap2_ols"], 1e-10)
            re_raw1 = 1.0 / max(math.exp(f24[0]), 1e-10)
            # On non-periodic partial crops, use the 2-axis wall-trimmed interior slot (f24[5])
            re_lag1 = (1.0 / max(math.exp(f24[5]), 1e-10)) if partial_crop else math.exp(f24[2])

            err_re["lap2"].append(abs(math.log10(re_lap2) - math.log10(re_true)))
            err_re["raw1"].append(abs(math.log10(re_raw1) - math.log10(re_true)))
            err_re["lag1"].append(abs(math.log10(re_lag1) - math.log10(re_true)))

            # --- Sweep B: Schmidt (Sc = nu / D, k_u=1, k_s=3) ---
            sc_true = float(sc_grid[idx])
            nu_b = 0.08
            D_true = nu_b / sc_true
            clip_b, dx, dy, dt = _make_multiscale_clip(
                nu=nu_b, diffusivity=D_true, k_u=1, k_s=3,
                noise_frac=noise_frac, partial_crop=partial_crop, seed=2000 + idx,
            )
            f24_b = compute_families_74_77_single(clip_b, dx, dy, dt)
            base_b = estimate_pointwise_laplacian_baseline(clip_b, dx, dy, dt)

            sc_lap2 = base_b["sc_lap2_ols"]
            sc_raw1 = math.exp(f24_b[0] - f24_b[6])
            sc_lag1 = math.exp(f24_b[5] - f24_b[11]) if partial_crop else math.exp(f24_b[8])

            err_sc["lap2"].append(abs(math.log10(sc_lap2) - math.log10(sc_true)))
            err_sc["raw1"].append(abs(math.log10(sc_raw1) - math.log10(sc_true)))
            err_sc["lag1"].append(abs(math.log10(sc_lag1) - math.log10(sc_true)))

            # --- Sweep C: Prandtl (Pr = nu / kappa, k_u=1, k_s=3) ---
            pr_true = float(pr_grid[idx])
            nu_c = 0.10
            kap_true = nu_c / pr_true
            clip_c, dx, dy, dt = _make_multiscale_clip(
                nu=nu_c, diffusivity=kap_true, k_u=1, k_s=3,
                noise_frac=noise_frac, partial_crop=partial_crop, seed=3000 + idx,
            )
            f24_c = compute_families_74_77_single(clip_c, dx, dy, dt)
            base_c = estimate_pointwise_laplacian_baseline(clip_c, dx, dy, dt)

            pr_lap2 = base_c["pr_lap2_ols"]
            pr_raw1 = math.exp(f24_c[0] - f24_c[6])
            pr_lag1 = math.exp(f24_c[16]) if partial_crop else math.exp(f24_c[13])  # 2-axis interior on partial crop

            err_pr["lap2"].append(abs(math.log10(pr_lap2) - math.log10(pr_true)))
            err_pr["raw1"].append(abs(math.log10(pr_raw1) - math.log10(pr_true)))
            err_pr["lag1"].append(abs(math.log10(pr_lag1) - math.log10(pr_true)))

            if cond_name == "noise_5pct":
                pr_scatter_5pct["log10_pr_true"].append(math.log10(pr_true))
                pr_scatter_5pct["log10_pr_lap2"].append(math.log10(pr_lap2))
                pr_scatter_5pct["log10_pr_raw1"].append(math.log10(pr_raw1))
                pr_scatter_5pct["log10_pr_lag1"].append(math.log10(pr_lag1))

        for param, errs in [("Re", err_re), ("Sc", err_sc), ("Pr", err_pr)]:
            m_lap2 = float(np.mean(errs["lap2"]))
            m_raw1 = float(np.mean(errs["raw1"]))
            m_lag1 = float(np.mean(errs["lag1"]))
            summary_rows.append(
                {
                    "condition": cond_name,
                    "noise_pct": noise_frac * 100.0,
                    "partial_crop": partial_crop,
                    "parameter": param,
                    "n_clips": n_clips,
                    "log10_mae_lap2_baseline": round(m_lap2, 5),
                    "log10_mae_raw_1st_order": round(m_raw1, 5),
                    "log10_mae_lag1_f74_76": round(m_lag1, 5),
                    "improvement_vs_lap2_x": round(m_lap2 / max(m_lag1, 1e-6), 2),
                    "improvement_vs_raw1_x": round(m_raw1 / max(m_lag1, 1e-6), 2),
                }
            )

    return {"summary_rows": summary_rows, "pr_scatter_5pct": pr_scatter_5pct}


def run_euler_anisotropic_sweep() -> Dict[str, object]:
    """Sweep D: 25 unseen polytropic gases gamma in [1.10, 2.05] on a 4:1 anisotropic grid
    with a coarse-axis baroclinic entropy layer (matching CompressibleEulerGamma.lean Theorem 5)."""
    gammas = np.linspace(1.10, 2.05, 25)
    H, W = 128, 128
    Lx, Ly = 4.0, 1.0
    dx, dy = Lx / H, Ly / W  # 4:1 anisotropic grid
    x = np.linspace(0.0, Lx, H, endpoint=False)[:, None]
    y = np.linspace(0.0, Ly, W, endpoint=False)[None, :]
    rho = 1.5 + 0.35 * np.sin(2.0 * math.pi * x / Lx) + 0.10 * np.cos(2.0 * math.pi * y / Ly)
    baro = y < 0.70 * Ly
    baro_factor = np.where(baro, np.exp(0.45 * 0.35 * np.sin(2.0 * math.pi * x / Lx) / 1.5), 1.0)

    unscaled_preds = []
    unscaled_wide_preds = []
    patched_preds = []
    for g_true in gammas:
        p = 0.8 * (rho ** float(g_true)) * baro_factor
        g_unscaled = estimate_polytropic_gamma(
            rho, p, dx=dx, dy=dy, use_physical_spacing=False, mask_both_axes=False, q_min=1.0, q_max=2.0
        )["gamma_median"]
        g_unscaled_wide = estimate_polytropic_gamma(
            rho, p, dx=dx, dy=dy, use_physical_spacing=False, mask_both_axes=False, q_min=0.9, q_max=2.5
        )["gamma_median"]
        g_patched = estimate_polytropic_gamma(
            rho, p, dx=dx, dy=dy, use_physical_spacing=True, mask_both_axes=True, q_min=0.9, q_max=2.5
        )["gamma_median"]
        unscaled_preds.append(float(g_unscaled))
        unscaled_wide_preds.append(float(g_unscaled_wide))
        patched_preds.append(float(g_patched))

    mae_unscaled = float(np.mean(np.abs(np.array(unscaled_preds) - gammas)))
    mae_unscaled_wide = float(np.mean(np.abs(np.array(unscaled_wide_preds) - gammas)))
    mae_patched = float(np.mean(np.abs(np.array(patched_preds) - gammas)))
    return {
        "n_gases": len(gammas),
        "grid_aspect_ratio": dx / dy,
        "gamma_true": [round(float(v), 4) for v in gammas],
        "gamma_unscaled_fd": [round(v, 4) for v in unscaled_preds],
        "gamma_unscaled_fd_wide": [round(v, 4) for v in unscaled_wide_preds],
        "gamma_patched_dxdy": [round(v, 4) for v in patched_preds],
        "mae_unscaled_fd": round(mae_unscaled, 5),
        "mae_unscaled_fd_wide": round(mae_unscaled_wide, 5),
        "mae_patched_dxdy": round(mae_patched, 5),
        "error_reduction_x": round(mae_unscaled / max(mae_patched, 1e-6), 2),
        "error_reduction_vs_wide_x": round(mae_unscaled_wide / max(mae_patched, 1e-6), 2),
    }


def make_figures(diff_res: Dict[str, object], euler_res: Dict[str, object]) -> None:
    """Generate two 300 DPI publication-grade diagnostic figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = THIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = diff_res["summary_rows"]
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # ------------------------------------------------------------------
    # Figure 1: 3-Panel Noise & Partial-Observation Log-MAE (Re, Sc, Pr)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=300)
    cond_order = ["clean_0pct", "noise_1pct", "noise_5pct", "noise_10pct", "partial_50pct_noise_5pct"]
    cond_labels = ["Clean\n0%", "Noise\n1%", "Noise\n5%", "Noise\n10%", "Crop 50%\n+ 5%"]
    x_pos = np.arange(len(cond_order))

    titles = {
        "Re": "Reynolds Scaling (1/nu)\nDecaying Taylor-Green Vortex",
        "Sc": "Schmidt Ratio (nu/D)\nMulti-Scale Eigenmode Decay",
        "Pr": "Prandtl Ratio (nu/kappa)\nMulti-Scale Thermal Decay",
    }
    panel_tags = ["a", "b", "c"]

    for ax, param, ptag in zip(axes, ["Re", "Sc", "Pr"], panel_tags):
        sub = {r["condition"]: r for r in rows if r["parameter"] == param}
        y_lap2 = [max(sub[c]["log10_mae_lap2_baseline"], 1e-4) for c in cond_order]
        y_raw1 = [max(sub[c]["log10_mae_raw_1st_order"], 1e-4) for c in cond_order]
        y_lag1 = [max(sub[c]["log10_mae_lag1_f74_76"], 1e-4) for c in cond_order]

        ax.plot(x_pos, y_lap2, "o--", color="#c0392b", lw=2.0, ms=6, label="2nd-Order Laplacian OLS (Baseline)")
        ax.plot(x_pos, y_raw1, "s-.", color="#d68910", lw=1.8, ms=5.5, label="Raw 1st-Order Integral Budget")
        ax.plot(x_pos, y_lag1, "^-", color="#117864", lw=2.4, ms=7, label="Lag-1 Unbiased 1st-Order (Fam 74-76)")

        ax.set_yscale("log")
        ax.set_ylim(2e-4, 15.0)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(cond_labels)
        ax.set_title(titles[param], fontweight="bold")
        ax.text(-0.14, 1.09, ptag, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")
        if param == "Re":
            ax.set_ylabel("Mean |log10(pred) - log10(true)|  (lower is better)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3,
        frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, -0.06), fontsize=9.5,
    )
    fig.suptitle(
        "Multi-Scale Eigenmode Noise & Partial-Observation Stress Benchmark (128x128, 25 Clips / Regime)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.98])
    fig1_path = fig_dir / "fig1_noise_robustness_3methods.png"
    fig.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Prandtl 5% Noise Scatter + 4:1 Anisotropic Euler Gamma
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=300)

    sc = diff_res["pr_scatter_5pct"]
    yt = np.array(sc["log10_pr_true"])
    ax1.plot([-0.8, 1.4], [-0.8, 1.4], "k--", lw=1.2, alpha=0.6, label="Exact diagonal (y = x)")
    ax1.scatter(yt, sc["log10_pr_lap2"], c="#c0392b", marker="x", s=45, alpha=0.85, label="2nd-Order Laplacian OLS")
    ax1.scatter(yt, sc["log10_pr_raw1"], c="#d68910", marker="s", s=34, alpha=0.80, label="Raw 1st-Order Integral")
    ax1.scatter(yt, sc["log10_pr_lag1"], c="#117864", marker="^", s=52, alpha=0.95, label="Lag-1 Unbiased Weak-Form (Fam 76)")
    ax1.set_xlabel("True log10(Pr)")
    ax1.set_ylabel("Estimated log10(Pr)")
    ax1.set_ylim(-9.5, 2.2)
    ax1.set_title("Multi-Scale Prandtl Recovery at 5% Gaussian Noise", fontweight="bold")
    ax1.text(-0.12, 1.07, "a", transform=ax1.transAxes, fontsize=13, fontweight="bold", va="top")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=True, framealpha=0.95, fontsize=8.0)

    gt = np.array(euler_res["gamma_true"])
    ax2.plot([1.05, 2.10], [1.05, 2.10], "k--", lw=1.2, alpha=0.6, label="Exact diagonal (y = x)")
    ax2.scatter(
        gt, euler_res["gamma_unscaled_fd_wide"], c="#c0392b", marker="o", s=40, alpha=0.82,
        label=f"Unscaled pixel fd [0.9, 2.5] (MAE = {euler_res['mae_unscaled_fd_wide']:.4f})",
    )
    ax2.scatter(
        gt, euler_res["gamma_unscaled_fd"], c="#d68910", marker="s", s=28, alpha=0.72,
        label=f"Unscaled legacy [1.0, 2.0] (MAE = {euler_res['mae_unscaled_fd']:.4f})",
    )
    ax2.scatter(
        gt, euler_res["gamma_patched_dxdy"], c="#1f618d", marker="^", s=52, alpha=0.95,
        label=f"Patched dx/dy [0.9, 2.5] (MAE = {euler_res['mae_patched_dxdy']:.4f})",
    )
    ax2.set_xlabel("True Adiabatic Index gamma (25 Unseen Gases)")
    ax2.set_ylabel("Zero-Fit Estimated gamma")
    ax2.set_ylim(1.0, 2.58)
    ax2.set_title(
        f"4:1 Anisotropic Baroclinic Compressible Euler\n(Patch P4 Cuts Unclipped Error by {euler_res['error_reduction_vs_wide_x']}x)",
        fontweight="bold",
    )
    ax2.text(-0.12, 1.07, "b", transform=ax2.transAxes, fontsize=13, fontweight="bold", va="top")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    fig2_path = fig_dir / "fig2_prandtl_and_euler_anisotropy.png"
    fig.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved 300 DPI figures:\n     {fig1_path}\n     {fig2_path}")


def main() -> int:
    diff_res = run_diffusion_sweeps()
    euler_res = run_euler_anisotropic_sweep()

    out_json = THIS_DIR / "benchmark_results.json"
    out_csv = THIS_DIR / "benchmark_summary.csv"

    payload = {
        "schema_version": "werr.v2_phase22_noise_benchmark.v1",
        "diffusion_sweeps": diff_res,
        "euler_anisotropic_sweep": euler_res,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = diff_res["summary_rows"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("=== Phase 2.2 Multi-PDE Noise Stress Benchmark Summary ===")
    for r in rows:
        print(
            f"  {r['condition']:26s} | {r['parameter']:2s} | "
            f"Lap2={r['log10_mae_lap2_baseline']:.4f} | "
            f"Raw1={r['log10_mae_raw_1st_order']:.4f} | "
            f"Lag1={r['log10_mae_lag1_f74_76']:.4f} | "
            f"Gain vs Lap2: {r['improvement_vs_lap2_x']:6.1f}x"
        )
    print(
        f"  {'anisotropic_4to1_euler':26s} | ga | "
        f"Unscaled={euler_res['mae_unscaled_fd']:.4f} | "
        f"Patched_dxdy={euler_res['mae_patched_dxdy']:.4f} | "
        f"Reduction: {euler_res['error_reduction_x']}x"
    )

    try:
        make_figures(diff_res, euler_res)
    except ImportError as exc:
        print(f"[WARN] matplotlib unavailable ({exc}); skipped PNG plots.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

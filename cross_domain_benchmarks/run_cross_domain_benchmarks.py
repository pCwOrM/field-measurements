#!/usr/bin/env python3
"""
run_cross_domain_benchmarks.py
==============================
Cross-disciplinary zero-weight-training benchmarks (`v2/cross_domain_benchmarks/`):
Tests whether patched readable physical-program primitives (`Patch P6` RMS-normalized
level sets + `Family 74..77` lag-1 1st-order budgets & DC-centered Fourier Zernike
moments, Sariyanidi et al., IEEE ICIP 2012) generalize beyond 2D fluid dynamics into
materials science and synthetic multiplexed fluorescence microscopy:

  1. Materials Science -- 2D Cahn-Hilliard Spinodal Decomposition (N = 100 alloys,
     60 train / 40 strictly held-out test, nested inner 5-fold CV for alpha selection):
       d(phi)/dt = M * nabla^2 (phi^3 - phi - eps^2 * nabla^2 phi)
     Primary evaluation is **BLIND phi-ONLY** (ZERO ground-truth chemical potential mu
     provided to the estimator, matching real microscopy where only the order parameter
     phi is observed). A secondary ablation reports joint (phi, mu) simulation-field
     recovery via the exact Lag-1 2nd-Law Lyapunov dissipation budget.

  2. Synthetic Biology -- 5-Channel Cell Painting High-Content Microscopy Benchmark
     (modeled on Broad JUMP-CP / Bray et al., Nature Protocols 2016; 252 total synthetic
     fields: 108 train Plate A + 72 same-plate test + 72 unseen cross-plate 0.2x-5.0x
     gain shift test, all at 5% noise):
       ch0=DNA, ch1=ER, ch2=RNA, ch3=AGP (Actin), ch4=Mito
     Runs a controlled 4-way apples-to-apples ablation:
       (i)   Unpatched fixed dimensional `10^(0.5k)` thresholds (70 dims)
       (ii)  Per-image z-scored baseline + fixed thresholds (70 dims)
       (iii) Patch P6 RMS-normalized thresholds ONLY (65 dims, pure threshold swap)
       (iv)  Patch P6 RMS + Family 77 DC-centered Fourier Zernike + lag-1 scale (90 dims)

Outputs:
  - `cross_domain_results.json`
  - `figures/fig4_materials_and_cell_painting.png` (300 DPI)
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Dict, List, Tuple

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
PHYS_EXT_DIR = REPO_ROOT / "physics_extension"
CODE_AUDIT_DIR = REPO_ROOT / "unified_formula_wm"
for d in (PHYS_EXT_DIR, CODE_AUDIT_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from families_74_77 import compute_families_74_77_single
from it98b_patch_primitives import (
    dimensionless_exceedance_shares,
    fixed_threshold_exceedance_shares,
)


# =============================================================================
# Utility: Strictly Held-Out Ridge Regression with Nested Inner 5-Fold CV Alpha
# =============================================================================
def _ridge_fit_predict(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 1e-2
) -> np.ndarray:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    ones_tr = np.ones((Z_tr.shape[0], 1))
    ones_te = np.ones((Z_te.shape[0], 1))
    A = np.hstack([Z_tr, ones_tr])
    B = np.hstack([Z_te, ones_te])
    reg = alpha * np.eye(A.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(A.T @ A + reg, A.T @ y_tr)
    return B @ w


def _nested_holdout_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0),
) -> Tuple[np.ndarray, float, float, float, float]:
    """Select ridge alpha strictly via inner 5-fold CV on X_tr, then evaluate ONCE on held-out X_te."""
    n_tr = len(y_tr)
    order = np.arange(n_tr)
    best_alpha = alphas[0]
    best_inner_mae = 1e18
    for alpha in alphas:
        oof = np.zeros_like(y_tr)
        for fold in range(5):
            va_m = (order % 5) == fold
            tr_m = ~va_m
            oof[va_m] = _ridge_fit_predict(X_tr[tr_m], y_tr[tr_m], X_tr[va_m], alpha=alpha)
        mae = float(np.mean(np.abs(oof - y_tr)))
        if mae < best_inner_mae:
            best_inner_mae = mae
            best_alpha = alpha

    preds_te = _ridge_fit_predict(X_tr, y_tr, X_te, alpha=best_alpha)
    abs_err = np.abs(preds_te - y_te)
    mae_te = float(np.mean(abs_err))
    se_mae = float(np.std(abs_err, ddof=1) / math.sqrt(len(abs_err)))
    ss_res = float(np.sum((y_te - preds_te) ** 2))
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2)) + 1e-12
    r2_te = 1.0 - ss_res / ss_tot
    return preds_te, mae_te, se_mae, r2_te, best_alpha


def _ridge_multiclass_accuracy(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, n_classes: int, alpha: float = 0.5
) -> Tuple[float, np.ndarray]:
    """One-vs-rest standardized ridge linear classifier."""
    Y_oh = np.eye(n_classes, dtype=np.float64)[y_tr]
    scores = _ridge_fit_predict(X_tr, Y_oh, X_te, alpha=alpha)
    preds = np.argmax(scores, axis=1)
    acc = float(np.mean(preds == y_te))
    return acc, preds


# =============================================================================
# Benchmark A: Materials Science -- 2D Cahn-Hilliard Spinodal Decomposition
# =============================================================================
def simulate_cahn_hilliard_2d(
    M: float,
    eps_int: float,
    N: int = 64,
    L: float = 1.0,
    n_steps: int = 240,
    dt_sim: float = 1e-4,
    n_frames: int = 8,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Semi-implicit Eyre-stabilized spectral solver for 2D Cahn-Hilliard PDE:
      d(phi)/dt = M * nabla^2 (phi^3 - phi - eps^2 * nabla^2 phi)
    Smaller dt_sim=1e-4 minimizes Eyre stabilization bias even at M=4.0.
    Returns `(phi_frames, mu_frames, dx, dt_frame, mass_drift)`.
    """
    rng = np.random.default_rng(seed)
    dx = L / N
    kx = 2.0 * math.pi * np.fft.fftfreq(N, d=dx)
    ky = 2.0 * math.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX * KX + KY * KY
    K4 = K2 * K2

    phi = rng.normal(0.0, 0.15, size=(N, N))
    phi -= np.mean(phi)
    mass0 = float(np.mean(phi))

    S_stab = 2.0
    denom = 1.0 + dt_sim * M * (S_stab * K2 + (eps_int ** 2) * K4)

    burn_in = 60
    stride = max(1, (n_steps - burn_in) // n_frames)
    phi_frames: List[np.ndarray] = []
    mu_frames: List[np.ndarray] = []

    for step in range(n_steps):
        phi_hat = np.fft.fft2(phi)
        nonlin = (phi ** 3) - (1.0 + S_stab) * phi
        nonlin_hat = np.fft.fft2(nonlin)
        phi_hat_new = (phi_hat - dt_sim * M * K2 * nonlin_hat) / denom
        phi = np.fft.ifft2(phi_hat_new).real

        if step >= burn_in and ((step - burn_in) % stride == 0) and len(phi_frames) < n_frames:
            lap_phi = np.fft.ifft2(-K2 * phi_hat_new).real
            mu = (phi ** 3) - phi - (eps_int ** 2) * lap_phi
            phi_frames.append(phi.copy())
            mu_frames.append(mu.copy())

    mass_drift = abs(float(np.mean(phi)) - mass0)
    return (
        np.stack(phi_frames, axis=0),
        np.stack(mu_frames, axis=0),
        dx,
        dt_sim * stride,
        mass_drift,
    )


def extract_materials_blind_phi_features(
    phi_frames: np.ndarray,
    dx: float,
    dt_frame: float,
    eps: float = 1e-10,
) -> np.ndarray:
    """
    STRICTLY BLIND phi-only readable descriptor (ZERO chemical potential mu input,
    ZERO knowledge of true eps or M; 31 scalar features, n_train=60 > p=31).
    Combines:
      - Lag-1 1st-order gradient & variance dynamics on phi (Batchelor-Yaglom + LSW coarsening)
      - Interfacial gradient crest & RMS-normalized level sets (Patch P6)
      - Radial Fourier spectral slope & peak wavenumber (encodes interface width eps directly)
      - Shift/rotation-invariant DC-centered Fourier Zernike moments (Family 77)
    """
    T, H, W = phi_frames.shape
    clip = np.zeros((T, 12, H, W), dtype=np.float64)
    clip[:, 0] = phi_frames
    f24 = compute_families_74_77_single(clip, dx, dx, dt_frame)
    # Use ONLY scalar-derived Family 75 (idx 6..11) and Fourier Zernike Family 77 (idx 18..21)
    f_scalar_zernike = np.concatenate([f24[6:12], f24[18:22]])  # 10 features

    # 1st-order spatial gradients of phi only
    dphi_dx = (np.roll(phi_frames, -1, axis=-2) - np.roll(phi_frames, 1, axis=-2)) / (2.0 * dx)
    dphi_dy = (np.roll(phi_frames, -1, axis=-1) - np.roll(phi_frames, 1, axis=-1)) / (2.0 * dx)
    g2_lag1_t = np.maximum(
        np.mean(dphi_dx[:-1] * dphi_dx[1:] + dphi_dy[:-1] * dphi_dy[1:], axis=(-2, -1)), eps
    )
    var_lag1_t = np.maximum(np.mean(phi_frames[:-1] * phi_frames[1:], axis=(-2, -1)), eps)
    L_t = np.sqrt(var_lag1_t / g2_lag1_t)

    log_L_mean = float(np.mean(np.log(L_t + eps)))
    t_axis = np.arange(len(L_t), dtype=np.float64) * dt_frame
    tc = t_axis - np.mean(t_axis)
    denom_t = float(np.sum(tc * tc)) + eps
    dlogL_dt = float(np.sum(tc * (np.log(L_t + eps) - log_L_mean)) / denom_t)
    dL3_dt = float(np.sum(tc * ((L_t ** 3) - np.mean(L_t ** 3))) / denom_t)

    # Frame-to-frame temporal kinetic rate on low-pass smoothed phi (noise-suppressed without mu!)
    kx = np.fft.fftfreq(H, d=dx)
    ky = np.fft.fftfreq(W, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K_mag = np.sqrt(KX * KX + KY * KY)
    lp_mask = K_mag <= (0.25 / dx)
    phi_lp = np.fft.ifft2(np.fft.fft2(phi_frames, axes=(-2, -1)) * lp_mask[None, :, :], axes=(-2, -1)).real
    dphi_lp_dt = (phi_lp[1:] - phi_lp[:-1]) / dt_frame
    log_rate_lp = math.log(float(np.mean(dphi_lp_dt ** 2)) + eps)

    # Low-pass interfacial gradient quantiles (directly encodes tanh(x / (sqrt(2)*eps)) interface slope!)
    g_lp_x = (np.roll(phi_lp, -1, axis=-2) - np.roll(phi_lp, 1, axis=-2)) / (2.0 * dx)
    g_lp_y = (np.roll(phi_lp, -1, axis=-1) - np.roll(phi_lp, 1, axis=-1)) / (2.0 * dx)
    g_lp_mag = np.sqrt(g_lp_x ** 2 + g_lp_y ** 2)
    rms_lp = float(np.sqrt(np.mean(phi_lp ** 2))) + eps
    q95_grad = math.log(float(np.percentile(g_lp_mag, 95)) / rms_lp + eps)
    q99_grad = math.log(float(np.percentile(g_lp_mag, 99)) / rms_lp + eps)

    # 3 radial Fourier spectral bands (low / mid / high-k power share)
    psd = np.mean(np.abs(np.fft.fft2(phi_frames, axes=(-2, -1))) ** 2, axis=0)
    k_max = 0.5 / dx
    e_low = float(np.mean(psd[(K_mag > 0) & (K_mag <= 0.12 * k_max)])) + eps
    e_mid = float(np.mean(psd[(K_mag > 0.12 * k_max) & (K_mag <= 0.30 * k_max)])) + eps
    e_hi = float(np.mean(psd[(K_mag > 0.30 * k_max) & (K_mag <= 0.55 * k_max)])) + eps
    spec_ratios = [math.log(e_mid / e_low), math.log(e_hi / e_mid)]

    # Dimensionless RMS-normalized level sets (Patch P6, 12 shares + log_rms)
    dim_shares, log_rms_phi = dimensionless_exceedance_shares(phi_lp)

    extra = np.array(
        [log_L_mean, dlogL_dt, math.log(max(dL3_dt, eps)), log_rms_phi, log_rate_lp, q95_grad, q99_grad] + spec_ratios,
        dtype=np.float64,
    )
    return np.concatenate([f_scalar_zernike, extra, dim_shares])  # 10 + 9 + 12 = 31 features


def extract_materials_joint_phi_mu_features(
    phi_frames: np.ndarray,
    mu_frames: np.ndarray,
    dx: float,
    dt_frame: float,
    eps: float = 1e-10,
) -> np.ndarray:
    """
    Secondary simulation-field ablation where BOTH (phi, mu) are observed:
    appends the exact Lag-1 2nd-Law Lyapunov Free-Energy Dissipation Budget
      M_CH_lag1 = -<mu_mid * dphi/dt> / <grad mu_t . grad mu_{t+1}>
    to the blind phi-only feature vector (31 + 2 = 33 features).
    """
    base = extract_materials_blind_phi_features(phi_frames, dx, dt_frame, eps=eps)
    dmu_dx = (np.roll(mu_frames, -1, axis=-2) - np.roll(mu_frames, 1, axis=-2)) / (2.0 * dx)
    dmu_dy = (np.roll(mu_frames, -1, axis=-1) - np.roll(mu_frames, 1, axis=-1)) / (2.0 * dx)
    dphi_dt = (phi_frames[1:] - phi_frames[:-1]) / dt_frame
    mu_mid = 0.5 * (mu_frames[1:] + mu_frames[:-1])
    dF_dt = float(np.mean(mu_mid * dphi_dt))
    grad_mu_lag1 = float(np.mean(dmu_dx[:-1] * dmu_dx[1:] + dmu_dy[:-1] * dmu_dy[1:]))
    M_fe_lag1 = max(-dF_dt / max(grad_mu_lag1, eps), eps)
    rate_proxy = math.log(float(np.mean(dphi_dt ** 2)) + eps) - math.log(max(grad_mu_lag1, eps))
    return np.concatenate([base, np.array([math.log(M_fe_lag1), rate_proxy], dtype=np.float64)])


def run_materials_benchmark() -> Dict[str, object]:
    """100 Cahn-Hilliard alloys (60 train / 40 held-out test, nested inner CV):
    Primary = BLIND phi-only (zero mu input); Secondary ablation = Joint (phi, mu)."""
    rng = np.random.default_rng(2026)
    n_runs = 100
    n_train = 60
    # Independent random log-uniform draws over (M, eps) with exact 60/40 holdout split
    Ms = 10.0 ** rng.uniform(math.log10(0.25), math.log10(4.0), size=n_runs)
    eps_vals = 10.0 ** rng.uniform(math.log10(0.025), math.log10(0.075), size=n_runs)

    Xb_c, Xb_n = [], []
    Xj_c, Xj_n = [], []
    y_logM, y_logEps = [], []
    max_mass_drift = 0.0

    for i in range(n_runs):
        phi, mu, dx, dt_f, m_drift = simulate_cahn_hilliard_2d(
            M=float(Ms[i]), eps_int=float(eps_vals[i]), N=64, seed=500 + i
        )
        max_mass_drift = max(max_mass_drift, m_drift)
        Xb_c.append(extract_materials_blind_phi_features(phi, dx, dt_f))
        Xj_c.append(extract_materials_joint_phi_mu_features(phi, mu, dx, dt_f))

        nrng = np.random.default_rng(700 + i)
        phi_n = phi + nrng.normal(0.0, 0.05 * float(np.std(phi) + 1e-8), size=phi.shape)
        mu_n = mu + nrng.normal(0.0, 0.05 * float(np.std(mu) + 1e-8), size=mu.shape)
        Xb_n.append(extract_materials_blind_phi_features(phi_n, dx, dt_f))
        Xj_n.append(extract_materials_joint_phi_mu_features(phi_n, mu_n, dx, dt_f))

        y_logM.append(math.log10(float(Ms[i])))
        y_logEps.append(math.log10(float(eps_vals[i])))

    Xb_c_a, Xb_n_a = np.vstack(Xb_c), np.vstack(Xb_n)
    Xj_c_a, Xj_n_a = np.vstack(Xj_c), np.vstack(Xj_n)
    y_M = np.array(y_logM)
    y_E = np.array(y_logEps)

    # Strictly held-out evaluation on alloys [60:100] (40 unseen alloys!)
    pM_bc, maeM_bc, seM_bc, r2M_bc, _ = _nested_holdout_ridge(Xb_c_a[:n_train], y_M[:n_train], Xb_c_a[n_train:], y_M[n_train:])
    pM_bcn, maeM_bcn, seM_bcn, r2M_bcn, _ = _nested_holdout_ridge(Xb_c_a[:n_train], y_M[:n_train], Xb_n_a[n_train:], y_M[n_train:])
    pM_bn, maeM_bn, seM_bn, r2M_bn, _ = _nested_holdout_ridge(Xb_n_a[:n_train], y_M[:n_train], Xb_n_a[n_train:], y_M[n_train:])
    pE_bc, maeE_bc, seE_bc, r2E_bc, _ = _nested_holdout_ridge(Xb_c_a[:n_train], y_E[:n_train], Xb_c_a[n_train:], y_E[n_train:])
    pE_bcn, maeE_bcn, seE_bcn, r2E_bcn, _ = _nested_holdout_ridge(Xb_c_a[:n_train], y_E[:n_train], Xb_n_a[n_train:], y_E[n_train:])
    pE_bn, maeE_bn, seE_bn, r2E_bn, _ = _nested_holdout_ridge(Xb_n_a[:n_train], y_E[:n_train], Xb_n_a[n_train:], y_E[n_train:])

    # Secondary ablation: joint (phi, mu) simulation-field observation
    _, maeM_jc, seM_jc, r2M_jc, _ = _nested_holdout_ridge(Xj_c_a[:n_train], y_M[:n_train], Xj_c_a[n_train:], y_M[n_train:])
    _, maeM_jn, seM_jn, r2M_jn, _ = _nested_holdout_ridge(Xj_n_a[:n_train], y_M[:n_train], Xj_n_a[n_train:], y_M[n_train:])

    return {
        "n_alloys_total": n_runs,
        "n_train_alloys": n_train,
        "n_heldout_test_alloys": n_runs - n_train,
        "blind_phi_feature_dim": int(Xb_c_a.shape[1]),
        "joint_phi_mu_feature_dim": int(Xj_c_a.shape[1]),
        "max_mass_conservation_drift": max_mass_drift,
        "blind_phi_only": {
            "mobility_log10_M_clean": {"mae": round(maeM_bc, 4), "se": round(seM_bc, 4), "r2": round(r2M_bc, 4)},
            "mobility_log10_M_clean_to_noise5pct": {"mae": round(maeM_bcn, 4), "se": round(seM_bcn, 4), "r2": round(r2M_bcn, 4)},
            "mobility_log10_M_noise5pct": {"mae": round(maeM_bn, 4), "se": round(seM_bn, 4), "r2": round(r2M_bn, 4)},
            "interface_log10_eps_clean": {"mae": round(maeE_bc, 4), "se": round(seE_bc, 4), "r2": round(r2E_bc, 4)},
            "interface_log10_eps_clean_to_noise5pct": {"mae": round(maeE_bcn, 4), "se": round(seE_bcn, 4), "r2": round(r2E_bcn, 4)},
            "interface_log10_eps_noise5pct": {"mae": round(maeE_bn, 4), "se": round(seE_bn, 4), "r2": round(r2E_bn, 4)},
        },
        "joint_phi_mu_simulation_ablation": {
            "mobility_log10_M_clean": {"mae": round(maeM_jc, 4), "se": round(seM_jc, 4), "r2": round(r2M_jc, 4)},
            "mobility_log10_M_noise5pct": {"mae": round(maeM_jn, 4), "se": round(seM_jn, 4), "r2": round(r2M_jn, 4)},
        },
        "scatter_blind_M_noise5pct": {
            "true": [round(float(v), 4) for v in y_M[n_train:]],
            "pred": [round(float(v), 4) for v in pM_bn],
        },
        "scatter_blind_eps_noise5pct": {
            "true": [round(float(v), 4) for v in y_E[n_train:]],
            "pred": [round(float(v), 4) for v in pE_bn],
        },
    }


# =============================================================================
# Benchmark B: Synthetic Biology -- 5-Channel Cell Painting Morphology Ablation
# =============================================================================
PHENOTYPES = [
    "DMSO_Control",
    "Mitotic_Arrest",
    "Actin_Depolym",
    "ER_Stress",
    "Mito_Frag",
    "Cytoskel_Bundle",
]


def _synth_cell_painting_field(
    phenotype_idx: int,
    illumination_gain: float = 1.0,
    noise_frac: float = 0.05,
    H: int = 64,
    W: int = 64,
    T: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """
    Synthesize a 5-channel multiplexed fluorescence microscopy field (modeled on
    Cell Painting, Bray et al. 2016) embedded into channels 0..4 of a `(T, 12, H, W)` tensor.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    clip = np.zeros((T, 12, H, W), dtype=np.float64)

    n_cells = 6
    centers = rng.uniform(-0.62, 0.62, size=(n_cells, 2))
    theta_dom = rng.uniform(0.0, math.pi)

    dna = np.zeros((H, W), dtype=np.float64)
    er = np.zeros((H, W), dtype=np.float64)
    rna = np.zeros((H, W), dtype=np.float64)
    agp = np.zeros((H, W), dtype=np.float64)
    mito = np.zeros((H, W), dtype=np.float64)

    for cx, cy in centers:
        dx = xx - cx
        dy = yy - cy
        r2 = dx * dx + dy * dy
        r = np.sqrt(r2 + 1e-8)
        ang = rng.uniform(0.0, math.pi) if phenotype_idx != 5 else theta_dom + rng.normal(0, 0.12)
        u_rot = dx * math.cos(ang) + dy * math.sin(ang)
        v_rot = -dx * math.sin(ang) + dy * math.cos(ang)

        if phenotype_idx == 0:
            dna += np.exp(-r2 / 0.018)
            er += np.exp(-((r - 0.18) ** 2) / 0.008)
            rna += np.exp(-r2 / 0.032)
            agp += np.exp(-((u_rot / 0.28) ** 2 + (v_rot / 0.16) ** 2)) * (0.6 + 0.4 * np.cos(18.0 * v_rot))
            mito += np.exp(-((r - 0.19) ** 2) / 0.010) * (0.6 + 0.4 * np.cos(14.0 * u_rot))
        elif phenotype_idx == 1:
            dna += 2.2 * np.exp(-r2 / 0.005)
            er += 0.7 * np.exp(-((r - 0.13) ** 2) / 0.006)
            rna += 1.2 * np.exp(-r2 / 0.018)
            agp += np.exp(-((r - 0.16) ** 2) / 0.004)
            mito += 0.8 * np.exp(-((r - 0.14) ** 2) / 0.006)
        elif phenotype_idx == 2:
            dna += np.exp(-r2 / 0.018)
            er += np.exp(-((r - 0.17) ** 2) / 0.009)
            rna += np.exp(-r2 / 0.028)
            agp += 0.35 * np.exp(-r2 / 0.012) * (0.5 + 0.5 * np.sin(36.0 * dx) * np.sin(36.0 * dy))
            mito += np.exp(-((r - 0.18) ** 2) / 0.010)
        elif phenotype_idx == 3:
            dna += np.exp(-r2 / 0.016)
            er += 2.0 * np.exp(-((r - 0.25) ** 2) / 0.018)
            rna += 1.4 * np.exp(-r2 / 0.045)
            agp += 0.9 * np.exp(-((u_rot / 0.26) ** 2 + (v_rot / 0.18) ** 2))
            mito += 0.85 * np.exp(-((r - 0.21) ** 2) / 0.012)
        elif phenotype_idx == 4:
            dna += np.exp(-r2 / 0.018)
            er += np.exp(-((r - 0.18) ** 2) / 0.008)
            rna += np.exp(-r2 / 0.030)
            agp += np.exp(-((u_rot / 0.27) ** 2 + (v_rot / 0.16) ** 2))
            mito += 1.6 * np.exp(-r2 / 0.045) * (np.sin(42.0 * dx) ** 2) * (np.sin(42.0 * dy) ** 2)
        else:
            dna += np.exp(-r2 / 0.017)
            er += np.exp(-((r - 0.19) ** 2) / 0.008)
            rna += np.exp(-r2 / 0.030)
            agp += 1.9 * np.exp(-((u_rot / 0.42) ** 2 + (v_rot / 0.09) ** 2)) * (0.5 + 0.5 * np.cos(34.0 * v_rot))
            mito += np.exp(-((u_rot / 0.34) ** 2 + (v_rot / 0.10) ** 2))

    base_5ch = np.stack([dna, er, rna, agp, mito], axis=0)
    for ti in range(T):
        frame = illumination_gain * base_5ch * (1.0 + 0.02 * math.sin(0.5 * ti))
        for c in range(5):
            rms = float(np.sqrt(np.mean(frame[c] ** 2))) + 1e-8
            frame[c] += rng.normal(0.0, noise_frac * rms, size=(H, W))
            clip[ti, c] = np.maximum(frame[c], 0.0)
    return clip


def _extract_cell_painting_features(clip: np.ndarray, mode: str) -> np.ndarray:
    """
    4-way apples-to-apples feature extraction on synthetic 5-channel microscopy clips:
      - `fixed_unpatched`     (70 dims): raw `10^(0.5k)` thresholds + mean/log-var
      - `per_image_zscore`    (70 dims): standard per-channel z-scoring + fixed thresholds
      - `patched_rms_only`    (65 dims): Patch P6 RMS-normalized thresholds + relative cross-channel ratios ONLY
      - `patched_rms_zernike` (90 dims): Patch P6 + Family 77 DC-centered Fourier Zernike + lag-1 inverse scales
    """
    T, _, H, W = clip.shape
    eps = 1e-8

    if mode == "fixed_unpatched":
        feats = []
        for c in range(5):
            ch = clip[:, c]
            feats.append(fixed_threshold_exceedance_shares(ch))
            feats.append(np.array([float(np.mean(ch)), math.log(float(np.var(ch)) + eps)]))
        return np.concatenate(feats)

    if mode == "per_image_zscore":
        feats = []
        for c in range(5):
            ch = clip[:, c]
            ch_z = (ch - float(np.mean(ch))) / (float(np.std(ch)) + eps)
            feats.append(fixed_threshold_exceedance_shares(ch_z))
            feats.append(np.array([float(np.mean(np.abs(ch_z))), math.log(float(np.mean(ch_z ** 4)) + eps)]))
        return np.concatenate(feats)

    # Relative cross-channel log-energy ratios (cancel plate-wide gain g identically)
    ch_rms = np.array([float(np.sqrt(np.mean(clip[:, c] ** 2))) + eps for c in range(5)])
    mean_log_rms = float(np.mean(np.log(ch_rms)))
    rel_ratios = np.log(ch_rms) - mean_log_rms

    if mode == "patched_rms_only":
        feats = [rel_ratios]
        for c in range(5):
            dim_sh, _ = dimensionless_exceedance_shares(clip[:, c])
            feats.append(dim_sh)
        return np.concatenate(feats)

    # Full Patch P6 + Family 77 (DC-centered Fourier Zernike + lag-1 inverse length scales)
    feats = [rel_ratios]
    for c in range(5):
        ch = clip[:, c]
        dim_sh, _ = dimensionless_exceedance_shares(ch)
        gx = 0.5 * (np.roll(ch, -1, axis=-2) - np.roll(ch, 1, axis=-2))
        gy = 0.5 * (np.roll(ch, -1, axis=-1) - np.roll(ch, 1, axis=-1))
        g_lag1 = float(np.mean(gx[:-1] * gx[1:] + gy[:-1] * gy[1:]))
        v_lag1 = float(np.mean((ch[:-1] - ch[:-1].mean((-2, -1), keepdims=True)) * (ch[1:] - ch[1:].mean((-2, -1), keepdims=True))))
        inv_len = math.log(max(g_lag1, eps) / (max(v_lag1, eps)))
        sub_clip = np.zeros((T, 12, H, W), dtype=np.float64)
        sub_clip[:, 0] = ch
        f24 = compute_families_74_77_single(sub_clip, 1.0 / H, 1.0 / W, 1.0)
        lzm4 = f24[18:22]  # (2,0), (2,2), (4,0), (4,2) DC-centered Fourier Zernike
        feats.append(np.concatenate([dim_sh, np.array([inv_len]), lzm4]))
    return np.concatenate(feats)


def run_cell_painting_benchmark() -> Dict[str, object]:
    """Train on Plate A (108 fields, gain=1.0), test zero-shot on Plate A test (72 fields)
    and Plate B shifted gain [0.2x, 5.0x] (72 fields) = 252 synthetic fields total."""
    n_classes = len(PHENOTYPES)
    n_train_per_cls = 18
    n_test_per_cls = 12
    modes = ("fixed_unpatched", "per_image_zscore", "patched_rms_only", "patched_rms_zernike")

    X_tr = {m: [] for m in modes}
    X_te_same = {m: [] for m in modes}
    X_te_shift = {m: [] for m in modes}
    y_tr, y_te = [], []
    rng_gain = np.random.default_rng(4242)

    for cls_idx in range(n_classes):
        for k in range(n_train_per_cls):
            clip = _synth_cell_painting_field(cls_idx, illumination_gain=1.0, noise_frac=0.05, seed=10000 + cls_idx * 100 + k)
            for m in modes:
                X_tr[m].append(_extract_cell_painting_features(clip, m))
            y_tr.append(cls_idx)

        for k in range(n_test_per_cls):
            clip_same = _synth_cell_painting_field(cls_idx, illumination_gain=1.0, noise_frac=0.05, seed=20000 + cls_idx * 100 + k)
            gain = float(10.0 ** rng_gain.uniform(math.log10(0.2), math.log10(5.0)))
            clip_shift = _synth_cell_painting_field(cls_idx, illumination_gain=gain, noise_frac=0.05, seed=30000 + cls_idx * 100 + k)
            for m in modes:
                X_te_same[m].append(_extract_cell_painting_features(clip_same, m))
                X_te_shift[m].append(_extract_cell_painting_features(clip_shift, m))
            y_te.append(cls_idx)

    y_tr_arr = np.array(y_tr)
    y_te_arr = np.array(y_te)

    # Exact clean 7.5x gain drift check logged directly into JSON
    c_ref = _synth_cell_painting_field(3, illumination_gain=1.0, noise_frac=0.0, seed=77)
    drift_7_5x = {}
    for m in modes:
        f1 = _extract_cell_painting_features(c_ref, m)
        f7 = _extract_cell_painting_features(c_ref * 7.5, m)
        drift_7_5x[m] = float(np.max(np.abs(f1 - f7)))

    ablation: Dict[str, Dict[str, object]] = {}
    for m in modes:
        Xtr_a = np.vstack(X_tr[m])
        acc_same, _ = _ridge_multiclass_accuracy(Xtr_a, y_tr_arr, np.vstack(X_te_same[m]), y_te_arr, n_classes)
        acc_shift, _ = _ridge_multiclass_accuracy(Xtr_a, y_tr_arr, np.vstack(X_te_shift[m]), y_te_arr, n_classes)
        ablation[m] = {
            "feature_dim": int(Xtr_a.shape[1]),
            "same_plate_acc": round(acc_same, 4),
            "cross_plate_shift_acc": round(acc_shift, 4),
            "clean_7_5x_gain_max_drift": drift_7_5x[m],
        }

    return {
        "benchmark_type": "synthetic_5ch_fluorescence_microscopy",
        "n_phenotypes": n_classes,
        "phenotypes": PHENOTYPES,
        "n_total_fields": len(y_tr) + 2 * len(y_te),
        "n_train_fields": len(y_tr),
        "n_test_fields_per_eval": len(y_te),
        "same_plate_accuracy_fixed_thresholds": ablation["fixed_unpatched"]["same_plate_acc"],
        "same_plate_accuracy_patched_rms_zernike": ablation["patched_rms_zernike"]["same_plate_acc"],
        "cross_plate_gain_shift_accuracy_fixed_thresholds": ablation["fixed_unpatched"]["cross_plate_shift_acc"],
        "cross_plate_gain_shift_accuracy_per_image_zscore": ablation["per_image_zscore"]["cross_plate_shift_acc"],
        "cross_plate_gain_shift_accuracy_patched_rms_only": ablation["patched_rms_only"]["cross_plate_shift_acc"],
        "cross_plate_gain_shift_accuracy_patched_rms_zernike": ablation["patched_rms_zernike"]["cross_plate_shift_acc"],
        "cross_plate_gain_advantage_pct_pts": round(
            (ablation["patched_rms_zernike"]["cross_plate_shift_acc"] - ablation["fixed_unpatched"]["cross_plate_shift_acc"]) * 100.0,
            1,
        ),
        "ablation_table": ablation,
    }


def make_cross_domain_figure(mat_res: Dict[str, object], bio_res: Dict[str, object]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig_dir = THIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    # Panel a: Blind phi-only 2D Cahn-Hilliard (40 strictly held-out alloys, 5% noise, ZERO mu input!)
    scM = mat_res["scatter_blind_M_noise5pct"]
    yt = np.array(scM["true"])
    yp = np.array(scM["pred"])
    bM = mat_res["blind_phi_only"]["mobility_log10_M_noise5pct"]
    bE = mat_res["blind_phi_only"]["interface_log10_eps_noise5pct"]
    ax1.plot([-0.65, 0.65], [-0.65, 0.65], "k--", lw=1.2, alpha=0.65, label="Exact diagonal (y = x)")
    ax1.scatter(
        yt, yp, c="#1f618d", marker="^", s=46, alpha=0.90,
        label=f"Blind phi-only log10(M): R2={bM['r2']:.3f}, MAE={bM['mae']:.3f}\n(Blind log10(eps): R2={bE['r2']:.3f}, MAE={bE['mae']:.3f})",
    )
    ax1.set_xlabel("True Cahn-Hilliard Mobility log10(M) (40 Held-Out Alloys)")
    ax1.set_ylabel("Predicted log10(M) (Blind phi-Only, Zero Weights)")
    ax1.set_title("Materials Science: 2D Cahn-Hilliard Alloys\n(Blind phi-Only, 5% Noise, Zero mu Input)", fontweight="bold")
    ax1.text(-0.14, 1.08, "a", transform=ax1.transAxes, fontsize=13, fontweight="bold", va="top")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.0)
    ax1.grid(alpha=0.25)

    # Panel b: Synthetic 5-Channel Cell Painting 4-Way Apples-to-Apples Ablation
    ab = bio_res["ablation_table"]
    labels = [
        "Fixed 10^(0.5k)\nUnpatched\n(70 dims)",
        "Per-Image\nZ-Score\n(70 dims)",
        "Patch P6\nRMS Only\n(65 dims)",
        "Patch P6 +\nFam 77\n(90 dims)",
    ]
    keys = ["fixed_unpatched", "per_image_zscore", "patched_rms_only", "patched_rms_zernike"]
    same_vals = [ab[k]["same_plate_acc"] * 100.0 for k in keys]
    shift_vals = [ab[k]["cross_plate_shift_acc"] * 100.0 for k in keys]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax2.bar(x - w / 2 - 0.02, same_vals, width=w, color="#5d6d7e", edgecolor="#1c2833", label="Same Plate (Gain = 1.0x, 5% Noise)")
    b2 = ax2.bar(x + w / 2 + 0.02, shift_vals, width=w, color=["#c0392b", "#d68910", "#2e86c1", "#117864"], edgecolor="#1c2833", label="Unseen Plate Gain Shift (0.2x-5.0x, 5% Noise)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=7.5)
    ax2.set_ylim(0, 118)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("6-Phenotype Linear Classification Accuracy (%)")
    ax2.set_title("Synthetic 5-Channel Cell Painting Ablation\n(252 Fields; Zero-Shot Cross-Plate Gain Shift)", fontweight="bold")
    ax2.text(-0.13, 1.08, "b", transform=ax2.transAxes, fontsize=13, fontweight="bold", va="top")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png = fig_dir / "fig4_materials_and_cell_painting.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved 300 DPI cross-domain figure: {out_png}")


def main() -> int:
    mat_res = run_materials_benchmark()
    bio_res = run_cell_painting_benchmark()
    payload = {
        "schema_version": "werr.v2_phase24_cross_domain.v2",
        "materials_cahn_hilliard": mat_res,
        "biology_cell_painting": bio_res,
    }
    out_json = THIS_DIR / "cross_domain_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    b = mat_res["blind_phi_only"]
    j = mat_res["joint_phi_mu_simulation_ablation"]
    print("=== Cross-Disciplinary Benchmarks (Materials Blind phi-Only + Synthetic Cell Painting) ===")
    print(
        f"  [Materials: Cahn-Hilliard] N={mat_res['n_alloys_total']} alloys ({mat_res['n_train_alloys']} train / {mat_res['n_heldout_test_alloys']} held-out test) | "
        f"max mass drift={mat_res['max_mass_conservation_drift']:.2e}\n"
        f"    BLIND phi-only (p={mat_res['blind_phi_feature_dim']}):\n"
        f"      log10(M)   clean: MAE={b['mobility_log10_M_clean']['mae']:.4f} +- {b['mobility_log10_M_clean']['se']:.4f} (R2={b['mobility_log10_M_clean']['r2']:.4f}) | "
        f"5% noise: MAE={b['mobility_log10_M_noise5pct']['mae']:.4f} +- {b['mobility_log10_M_noise5pct']['se']:.4f} (R2={b['mobility_log10_M_noise5pct']['r2']:.4f})\n"
        f"      log10(eps) clean: MAE={b['interface_log10_eps_clean']['mae']:.4f} +- {b['interface_log10_eps_clean']['se']:.4f} (R2={b['interface_log10_eps_clean']['r2']:.4f}) | "
        f"5% noise: MAE={b['interface_log10_eps_noise5pct']['mae']:.4f} +- {b['interface_log10_eps_noise5pct']['se']:.4f} (R2={b['interface_log10_eps_noise5pct']['r2']:.4f})\n"
        f"    Joint (phi, mu) ablation log10(M) 5% noise: MAE={j['mobility_log10_M_noise5pct']['mae']:.4f} (R2={j['mobility_log10_M_noise5pct']['r2']:.4f})"
    )
    print(
        f"  [Synthetic Biology: 5-Ch Cell Painting] {bio_res['n_total_fields']} total fields ({bio_res['n_train_fields']} train / {bio_res['n_test_fields_per_eval']} same / {bio_res['n_test_fields_per_eval']} shift)\n"
        f"    Cross-Plate Shift (0.2x-5.0x, 5% noise): Fixed={bio_res['cross_plate_gain_shift_accuracy_fixed_thresholds']*100:.1f}% | "
        f"Z-Score={bio_res['cross_plate_gain_shift_accuracy_per_image_zscore']*100:.1f}% | "
        f"Patch P6 RMS Only={bio_res['cross_plate_gain_shift_accuracy_patched_rms_only']*100:.1f}% | "
        f"Patch P6 + Fam 77={bio_res['cross_plate_gain_shift_accuracy_patched_rms_zernike']*100:.1f}%"
    )

    make_cross_domain_figure(mat_res, bio_res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

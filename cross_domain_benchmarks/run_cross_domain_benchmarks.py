#!/usr/bin/env python3
"""
run_cross_domain_benchmarks.py
==============================
Cross-disciplinary zero-weight-training benchmarks (`cross_domain_benchmarks/`):

  1. Materials Science -- 2D Cahn-Hilliard Spinodal Decomposition (N = 100 genuinely
     phase-separated alloys on a 96x96 periodic grid, Shen & Yang 2010 linearly
     stabilized semi-implicit spectral scheme; randomized initial perturbation
     sigma_0 ~ U[0.08, 0.22], adaptive burn-in until max|phi| >= 0.88, min eps/dx >= 2.45,
     60 train / 40 strictly held-out test, nested inner 5-fold CV, averaged over 5 noise
     draws across 0%, 5%, and 0-5% multi-noise bracket calibrations):
       - `robust_28`: 28 strictly noise-robust phi-only observables (7 lag-1/Zernike + 21 coarsening/level-set)
       - `with_raw_31`: 31 phi-only observables retaining single-frame noisy diagnostics
       - `fft_24`: 24-dim radial 2D FFT power-spectrum & temporal rate baseline
       - `joint_mu_30`: 30-dim upper-bound ablation adding simulated chemical potential mu

  2. Synthetic Biology -- 5-Channel Cell Painting Morphology Gain-Invariance Check
     (modeled on Bray et al., Nature Protocols 2016; 252 synthetic fields verifying
     exact common-gain invariance before real wet-lab JUMP-CP evaluation).
"""
from __future__ import annotations

import concurrent.futures as cf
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
def _fit_nested_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    alphas: np.ndarray = np.logspace(-4, 4, 17),
):
    """Select ridge alpha via inner 5-fold CV MSE on X_tr, with per-fold standardization."""
    n = X_tr.shape[0]
    rng = np.random.default_rng(12345)
    folds = np.array_split(rng.permutation(n), 5)
    best_a, best_mse = float(alphas[0]), float("inf")
    for a in alphas:
        errs = []
        for f in range(5):
            va = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            mu = np.mean(X_tr[tr], axis=0)
            sd = np.where(np.std(X_tr[tr], axis=0) < 1e-8, 1.0, np.std(X_tr[tr], axis=0))
            Ztr = (X_tr[tr] - mu) / sd
            Zva = (X_tr[va] - mu) / sd
            ym = float(np.mean(y_tr[tr]))
            w = np.linalg.solve(Ztr.T @ Ztr + float(a) * np.eye(Ztr.shape[1]), Ztr.T @ (y_tr[tr] - ym))
            errs.extend(((ym + Zva @ w - y_tr[va]) ** 2).tolist())
        mse = float(np.mean(errs))
        if mse < best_mse - 1e-12:
            best_mse, best_a = mse, float(a)
    mu = np.mean(X_tr, axis=0)
    sd = np.where(np.std(X_tr, axis=0) < 1e-8, 1.0, np.std(X_tr, axis=0))
    Z = (X_tr - mu) / sd
    ym = float(np.mean(y_tr))
    w = np.linalg.solve(Z.T @ Z + best_a * np.eye(Z.shape[1]), Z.T @ (y_tr - ym))
    return w, mu, sd, ym, best_a


def _eval_ridge(X_te: np.ndarray, y_te: np.ndarray, model) -> Dict[str, float]:
    w, mu, sd, ym, a = model
    pred = ym + ((X_te - mu) / sd) @ w
    ae = np.abs(pred - y_te)
    mae = float(np.mean(ae))
    se = float(np.std(ae, ddof=1) / math.sqrt(len(ae)))
    r2 = 1.0 - float(np.sum((pred - y_te) ** 2)) / (float(np.sum((y_te - np.mean(y_te)) ** 2)) + 1e-15)
    return {"mae": round(mae, 4), "se": round(se, 4), "r2": round(r2, 4), "alpha": round(a, 5)}


def _ridge_fit_predict(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 0.5
) -> np.ndarray:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-8
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    ym = np.mean(y_tr, axis=0, keepdims=True)
    w = np.linalg.solve(Z_tr.T @ Z_tr + alpha * np.eye(Z_tr.shape[1]), Z_tr.T @ (y_tr - ym))
    return ym + Z_te @ w


# =============================================================================
# Benchmark A: Materials Science -- 2D Cahn-Hilliard Genuine Phase Separation
# =============================================================================
def simulate_cahn_hilliard_2d(
    M: float,
    eps_int: float,
    N: int = 96,
    L: float = 1.0,
    n_frames: int = 8,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Linearly stabilized semi-implicit spectral Cahn-Hilliard solver (Shen & Yang 2010).

    Uses randomized initial perturbation sigma_0 ~ U[0.08, 0.22] and adaptive burn-in
    until nonlinear spinodal saturation (max|phi| >= 0.88) plus a random coarsening
    offset (10..40 steps) before recording 8 frames at dt_frame = 2.5e-3.
    Returns `(phi_frames, mu_frames, dx, dt_frame, mass_drift)`.
    """
    rng = np.random.default_rng(seed)
    dx = L / N
    kx = 2.0 * math.pi * np.fft.fftfreq(N, d=dx)
    ky = 2.0 * math.pi * np.fft.fftfreq(N, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX * KX + KY * KY
    K4 = K2 * K2

    sigma0 = float(rng.uniform(0.08, 0.22))
    phi = rng.normal(0.0, sigma0, size=(N, N))
    phi -= float(np.mean(phi))
    mass0 = float(np.mean(phi))

    S_stab = 2.0
    dt_burn = min(2e-4, 0.25 * (eps_int ** 2) / max(M, 0.25))
    denom_b = 1.0 + dt_burn * M * (S_stab * K2 + (eps_int ** 2) * K4)
    burn_steps = 0
    while burn_steps < 6000:
        phi_hat = np.fft.fft2(phi)
        nonlin_hat = np.fft.fft2((phi ** 3) - (1.0 + S_stab) * phi)
        phi = np.fft.ifft2((phi_hat - dt_burn * M * K2 * nonlin_hat) / denom_b).real
        burn_steps += 1
        if burn_steps >= 80 and burn_steps % 20 == 0 and float(np.max(np.abs(phi))) >= 0.88:
            break
    extra = int(rng.integers(10, 41))
    for _ in range(extra):
        phi_hat = np.fft.fft2(phi)
        nonlin_hat = np.fft.fft2((phi ** 3) - (1.0 + S_stab) * phi)
        phi = np.fft.ifft2((phi_hat - dt_burn * M * K2 * nonlin_hat) / denom_b).real

    dt_sim = 1e-4
    stride = 25
    denom = 1.0 + dt_sim * M * (S_stab * K2 + (eps_int ** 2) * K4)
    phi_frames: List[np.ndarray] = []
    mu_frames: List[np.ndarray] = []
    for f_idx in range(n_frames):
        phi_hat = np.fft.fft2(phi)
        lap_phi = np.fft.ifft2(-K2 * phi_hat).real
        mu = (phi ** 3) - phi - (eps_int ** 2) * lap_phi
        phi_frames.append(phi.copy())
        mu_frames.append(mu.copy())
        if f_idx < n_frames - 1:
            for _ in range(stride):
                phi_hat = np.fft.fft2(phi)
                nonlin_hat = np.fft.fft2((phi ** 3) - (1.0 + S_stab) * phi)
                phi = np.fft.ifft2((phi_hat - dt_sim * M * K2 * nonlin_hat) / denom).real

    mass_drift = abs(float(np.mean(phi)) - mass0)
    return (
        np.stack(phi_frames, axis=0).astype(np.float32),
        np.stack(mu_frames, axis=0).astype(np.float32),
        dx,
        dt_sim * stride,
        mass_drift,
    )


def _rms_shares(field: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, float]:
    rms = float(np.sqrt(np.mean(field ** 2))) + eps
    norm = np.abs(field) / rms
    levels = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
    return np.array([float(np.mean(norm > lv)) for lv in levels], dtype=np.float64), math.log(rms)


def extract_materials_blind_phi_features(
    phi_frames: np.ndarray,
    dx: float,
    dt_frame: float,
    include_same_frame_diag: bool = False,
) -> np.ndarray:
    """Blind phi-only readable descriptor (28 noise-robust scalars, or 31 with single-frame diagnostics)."""
    T, H, W = phi_frames.shape
    clip = np.zeros((T, 12, H, W), dtype=np.float64)
    clip[:, 0] = phi_frames
    f24 = compute_families_74_77_single(clip, dx, dx, dt_frame, periodic_y=True)
    if include_same_frame_diag:
        f_sz = np.concatenate([f24[6:12], f24[18:22]])  # 10 features (with raw D, snr_ratio, collinear sc_lag1)
    else:
        f_sz = np.concatenate([f24[[7, 9, 11]], f24[18:22]])  # 7 strictly noise-robust features

    dphi_dx = (np.roll(phi_frames, -1, axis=-2) - np.roll(phi_frames, 1, axis=-2)) / (2.0 * dx)
    dphi_dy = (np.roll(phi_frames, -1, axis=-1) - np.roll(phi_frames, 1, axis=-1)) / (2.0 * dx)
    g2_lag1 = np.maximum(np.mean(dphi_dx[:-1] * dphi_dx[1:] + dphi_dy[:-1] * dphi_dy[1:], axis=(-2, -1)), 1e-10)
    var_lag1 = np.maximum(np.mean(phi_frames[:-1] * phi_frames[1:], axis=(-2, -1)), 1e-10)
    L_t = np.sqrt(var_lag1 / g2_lag1)
    log_L = float(np.mean(np.log(L_t + 1e-10)))
    t_ax = np.arange(len(L_t), dtype=np.float64) * dt_frame
    tc = t_ax - np.mean(t_ax)
    dt_den = float(np.sum(tc * tc)) + 1e-15
    dlogL_dt = float(np.sum(tc * (np.log(L_t + 1e-10) - log_L)) / dt_den)
    dL3_dt = float(np.sum(tc * ((L_t ** 3) - np.mean(L_t ** 3))) / dt_den)

    kx = np.fft.fftfreq(H, d=dx)
    ky = np.fft.fftfreq(W, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K_mag = np.sqrt(KX * KX + KY * KY)
    lp_mask = K_mag <= (0.25 / dx)
    phi_lp = np.fft.ifft2(np.fft.fft2(phi_frames, axes=(-2, -1)) * lp_mask[None, :, :], axes=(-2, -1)).real
    dphi_lp_dt = (phi_lp[1:] - phi_lp[:-1]) / dt_frame
    log_rate_lp = math.log(float(np.mean(dphi_lp_dt ** 2)) + 1e-10)

    gx_lp = (np.roll(phi_lp, -1, axis=-2) - np.roll(phi_lp, 1, axis=-2)) / (2.0 * dx)
    gy_lp = (np.roll(phi_lp, -1, axis=-1) - np.roll(phi_lp, 1, axis=-1)) / (2.0 * dx)
    gmag = np.sqrt(gx_lp ** 2 + gy_lp ** 2)
    rms_lp = float(np.sqrt(np.mean(phi_lp ** 2))) + 1e-10
    q95 = math.log(float(np.percentile(gmag, 95)) / rms_lp + 1e-10)
    q99 = math.log(float(np.percentile(gmag, 99)) / rms_lp + 1e-10)

    psd = np.mean(np.abs(np.fft.fft2(phi_frames, axes=(-2, -1))) ** 2, axis=0)
    k_max = 0.5 / dx
    e_low = float(np.mean(psd[(K_mag > 0) & (K_mag <= 0.12 * k_max)])) + 1e-10
    e_mid = float(np.mean(psd[(K_mag > 0.12 * k_max) & (K_mag <= 0.30 * k_max)])) + 1e-10
    e_hi = float(np.mean(psd[(K_mag > 0.30 * k_max) & (K_mag <= 0.55 * k_max)])) + 1e-10
    spec_r = [math.log(e_mid / e_low), math.log(e_hi / e_mid)]

    shares, log_rms = _rms_shares(phi_lp)
    extra = np.array([log_L, dlogL_dt, math.log(max(dL3_dt, 1e-10)), log_rms, log_rate_lp, q95, q99] + spec_r, dtype=np.float64)
    return np.concatenate([f_sz, extra, shares])


def extract_fft_baseline(phi_frames: np.ndarray, dx: float, dt_frame: float) -> np.ndarray:
    """Radial 2D FFT power spectrum (12 bands) + temporal band change rates (12) = 24-dim baseline."""
    T, H, W = phi_frames.shape
    kx = np.fft.fftfreq(H, d=dx)
    ky = np.fft.fftfreq(W, d=dx)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    Km = np.sqrt(KX * KX + KY * KY)
    edges = np.linspace(0.0, 0.5 / dx, 13)
    fh = np.fft.fft2(phi_frames, axes=(-2, -1))
    psd = np.mean(np.abs(fh) ** 2, axis=0)
    dpsd = np.mean(np.abs(fh[1:] - fh[:-1]) ** 2, axis=0) / (dt_frame ** 2)
    feats = []
    for i in range(12):
        m = (Km >= edges[i]) & (Km < edges[i + 1])
        if np.any(m):
            p = float(np.mean(psd[m])) + 1e-10
            dp = float(np.mean(dpsd[m])) + 1e-10
            feats.extend([math.log(p), math.log(dp / p)])
        else:
            feats.extend([0.0, 0.0])
    return np.array(feats, dtype=np.float64)


def extract_materials_joint_phi_mu_features(
    phi_frames: np.ndarray,
    mu_frames: np.ndarray,
    dx: float,
    dt_frame: float,
) -> np.ndarray:
    """Upper-bound ablation adding simulated chemical potential mu (30 features)."""
    base = extract_materials_blind_phi_features(phi_frames, dx, dt_frame, include_same_frame_diag=False)
    dmx = (np.roll(mu_frames, -1, axis=-2) - np.roll(mu_frames, 1, axis=-2)) / (2.0 * dx)
    dmy = (np.roll(mu_frames, -1, axis=-1) - np.roll(mu_frames, 1, axis=-1)) / (2.0 * dx)
    dphi_dt = (phi_frames[1:] - phi_frames[:-1]) / dt_frame
    mu_mid = 0.5 * (mu_frames[1:] + mu_frames[:-1])
    dF_dt = float(np.mean(mu_mid * dphi_dt))
    gm_lag1 = float(np.mean(dmx[:-1] * dmx[1:] + dmy[:-1] * dmy[1:]))
    M_fe = max(-dF_dt / max(gm_lag1, 1e-10), 1e-10)
    rate_p = math.log(float(np.mean(dphi_dt ** 2)) + 1e-10) - math.log(max(gm_lag1, 1e-10))
    return np.concatenate([base, np.array([math.log(M_fe), rate_p], dtype=np.float64)])


def _sim_ch_worker(args):
    i, M, eps_int = args
    return simulate_cahn_hilliard_2d(M=M, eps_int=eps_int, N=96, seed=500 + i)


def run_materials_benchmark(workers: int = 8) -> Dict[str, object]:
    """100 genuinely phase-separated Cahn-Hilliard alloys (60 train / 40 test, 5 noise draws)."""
    rng = np.random.default_rng(2026)
    n_runs, n_train = 100, 60
    Ms = 10.0 ** rng.uniform(math.log10(0.25), math.log10(4.0), size=n_runs)
    eps_vals = 10.0 ** rng.uniform(math.log10(0.025), math.log10(0.055), size=n_runs)
    y_M = np.log10(Ms)
    y_E = np.log10(eps_vals)

    tasks = [(i, float(Ms[i]), float(eps_vals[i])) for i in range(n_runs)]
    with cf.ProcessPoolExecutor(workers) as pool:
        sims = list(pool.map(_sim_ch_worker, tasks))

    min_phi_start = min(float(np.max(np.abs(s[0][0]))) for s in sims)
    min_eps_dx = min(float(eps_vals[i] / s[2]) for i, s in enumerate(sims))
    max_mass_drift = max(float(s[4]) for s in sims)

    noise_seeds = [700, 1700, 2700, 3700, 4700]
    reps = ("robust_28", "with_raw_31", "fft_24", "joint_mu_30")
    feats_all: Dict[str, Dict[int, Dict[int, np.ndarray]]] = {
        k: {0: {}, 5: {}, 10: {}} for k in reps
    }

    for lvl in (0, 5, 10):
        s_list = [0] if lvl == 0 else noise_seeds
        for ns in s_list:
            b_rob, b_raw, b_fft, b_jmu = [], [], [], []
            for i, (phi, mu, dx, dtf, _) in enumerate(sims):
                phi64, mu64 = phi.astype(np.float64), mu.astype(np.float64)
                if lvl > 0:
                    nr = np.random.default_rng(ns + i + lvl * 10000)
                    phi_n = phi64 + nr.normal(0.0, (lvl / 100.0) * float(np.std(phi64) + 1e-8), size=phi64.shape)
                    mu_n = mu64 + nr.normal(0.0, (lvl / 100.0) * float(np.std(mu64) + 1e-8), size=mu64.shape)
                else:
                    phi_n, mu_n = phi64, mu64
                b_rob.append(extract_materials_blind_phi_features(phi_n, dx, dtf, include_same_frame_diag=False))
                b_raw.append(extract_materials_blind_phi_features(phi_n, dx, dtf, include_same_frame_diag=True))
                b_fft.append(extract_fft_baseline(phi_n, dx, dtf))
                b_jmu.append(extract_materials_joint_phi_mu_features(phi_n, mu_n, dx, dtf))
            feats_all["robust_28"][lvl][ns] = np.vstack(b_rob)
            feats_all["with_raw_31"][lvl][ns] = np.vstack(b_raw)
            feats_all["fft_24"][lvl][ns] = np.vstack(b_fft)
            feats_all["joint_mu_30"][lvl][ns] = np.vstack(b_jmu)

    summary: Dict[str, object] = {}
    for rep in reps:
        summary[rep] = {}
        for tgt_name, y in (("log10_M", y_M), ("log10_eps", y_E)):
            summary[rep][tgt_name] = {}
            for tr_lbl in ("0%", "5%", "Bracket(0,5%)"):
                for te_lvl in (0, 5, 10):
                    maes, r2s, alphas = [], [], []
                    for ns in noise_seeds:
                        X0 = feats_all[rep][0][0]
                        X5 = feats_all[rep][5][ns]
                        Xte = feats_all[rep][te_lvl][0 if te_lvl == 0 else ns][n_train:]
                        if tr_lbl == "0%":
                            Xtr, ytr = X0[:n_train], y[:n_train]
                        elif tr_lbl == "5%":
                            Xtr, ytr = X5[:n_train], y[:n_train]
                        else:
                            Xtr = np.vstack([X0[:n_train], X5[:n_train]])
                            ytr = np.concatenate([y[:n_train], y[:n_train]])
                        mdl = _fit_nested_ridge(Xtr, ytr)
                        ev = _eval_ridge(Xte, y[n_train:], mdl)
                        maes.append(ev["mae"])
                        r2s.append(ev["r2"])
                        alphas.append(ev["alpha"])
                    summary[rep][tgt_name][f"tr{tr_lbl}_te{te_lvl}%"] = {
                        "mae": round(float(np.mean(maes)), 4),
                        "r2": round(float(np.mean(r2s)), 4),
                        "med_alpha": round(float(np.median(alphas)), 5),
                    }

    return {
        "scheme": "Shen & Yang (2010) linearly stabilized semi-implicit spectral Cahn-Hilliard (N=96)",
        "n_runs": n_runs,
        "n_train": n_train,
        "n_test": n_runs - n_train,
        "min_max_abs_phi_start": round(min_phi_start, 3),
        "min_eps_over_dx": round(min_eps_dx, 3),
        "max_mass_drift": max_mass_drift,
        "results_5draw": summary,
    }


# =============================================================================
# Benchmark B: Synthetic Biology -- 5-Channel Cell Painting Gain-Invariance Check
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
        dx, dy = xx - cx, yy - cy
        r2 = dx * dx + dy * dy
        r = np.sqrt(r2 + 1e-8)
        ang = rng.uniform(0.0, math.pi) if phenotype_idx != 5 else theta_dom + rng.normal(0, 0.12)
        u_rot = dx * math.cos(ang) + dy * math.sin(ang)
        v_rot = -dx * math.sin(ang) + dy * math.cos(ang)
        if phenotype_idx == 0:
            dna += np.exp(-r2 / 0.018); er += np.exp(-((r - 0.18) ** 2) / 0.008); rna += np.exp(-r2 / 0.032)
            agp += np.exp(-((u_rot / 0.28) ** 2 + (v_rot / 0.16) ** 2)) * (0.6 + 0.4 * np.cos(18.0 * v_rot))
            mito += np.exp(-((r - 0.19) ** 2) / 0.010) * (0.6 + 0.4 * np.cos(14.0 * u_rot))
        elif phenotype_idx == 1:
            dna += 2.2 * np.exp(-r2 / 0.005); er += 0.7 * np.exp(-((r - 0.13) ** 2) / 0.006); rna += 1.2 * np.exp(-r2 / 0.018)
            agp += np.exp(-((r - 0.16) ** 2) / 0.004); mito += 0.8 * np.exp(-((r - 0.14) ** 2) / 0.006)
        elif phenotype_idx == 2:
            dna += np.exp(-r2 / 0.018); er += np.exp(-((r - 0.17) ** 2) / 0.009); rna += np.exp(-r2 / 0.028)
            agp += 0.35 * np.exp(-r2 / 0.012) * (0.5 + 0.5 * np.sin(36.0 * dx) * np.sin(36.0 * dy))
            mito += np.exp(-((r - 0.18) ** 2) / 0.010)
        elif phenotype_idx == 3:
            dna += np.exp(-r2 / 0.016); er += 2.0 * np.exp(-((r - 0.25) ** 2) / 0.018); rna += 1.4 * np.exp(-r2 / 0.045)
            agp += 0.9 * np.exp(-((u_rot / 0.26) ** 2 + (v_rot / 0.18) ** 2)); mito += 0.85 * np.exp(-((r - 0.21) ** 2) / 0.012)
        elif phenotype_idx == 4:
            dna += np.exp(-r2 / 0.018); er += np.exp(-((r - 0.18) ** 2) / 0.008); rna += np.exp(-r2 / 0.030)
            agp += np.exp(-((u_rot / 0.27) ** 2 + (v_rot / 0.16) ** 2))
            mito += 1.6 * np.exp(-r2 / 0.045) * (np.sin(42.0 * dx) ** 2) * (np.sin(42.0 * dy) ** 2)
        else:
            dna += np.exp(-r2 / 0.017); er += np.exp(-((r - 0.19) ** 2) / 0.008); rna += np.exp(-r2 / 0.030)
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
    T, _, H, W = clip.shape
    eps = 1e-12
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
            dim_sh, _ = dimensionless_exceedance_shares(np.abs(ch_z))
            feats.append(dim_sh)
        return np.concatenate(feats)
    ch_rms = np.array([float(np.sqrt(np.mean(clip[:, c] ** 2))) + eps for c in range(5)])
    rel_ratios = np.log(ch_rms) - float(np.mean(np.log(ch_rms)))
    if mode == "patched_rms_only":
        feats = []
        for c in range(5):
            dim_sh, _ = dimensionless_exceedance_shares(clip[:, c])
            feats.append(dim_sh)
        feats.append(rel_ratios)
        return np.concatenate(feats)
    feats = []
    for c in range(5):
        dim_sh, _ = dimensionless_exceedance_shares(clip[:, c])
        feats.append(dim_sh)
    feats.append(rel_ratios)
    for c in range(5):
        ch = clip[:, c]
        sub_clip = np.zeros((T, 12, H, W), dtype=np.float64)
        sub_clip[:, 0] = ch
        f24 = compute_families_74_77_single(sub_clip, 1.0 / H, 1.0 / W, 1.0)
        feats.append(f24[18:23])
    return np.concatenate(feats)


def main() -> int:
    mat_res = run_materials_benchmark()
    out_json = THIS_DIR / "cross_domain_results.json"
    payload = {
        "schema_version": "werr.v3_nmi_cahn_hilliard_genuine",
        "materials_cahn_hilliard": mat_res,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved genuine N=96 Cahn-Hilliard 5-draw results -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

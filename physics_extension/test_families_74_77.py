#!/usr/bin/env python3
"""
test_families_74_77.py
======================
Analytical, invariance, and noise-suppression unit tests for Phase 2.2
`v2/physics_extension/families_74_77.py` (`Family 74..77`, 24 scalar outputs).
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from families_74_77 import (
    FEATURE_NAMES_74_77,
    compute_families_74_77_numpy,
    compute_families_74_77_single,
    estimate_pointwise_laplacian_baseline,
)


def _make_taylor_green_and_scalar(
    nu: float,
    kappa: float,
    T: int = 8,
    H: int = 64,
    W: int = 64,
    dt: float = 0.02,
    k_u: int = 2,
    k_s: int = 2,
    noise_frac: float = 0.0,
    seed: int = 123,
) -> dict:
    """
    Exact analytical solution to 2D decaying Navier-Stokes (Taylor-Green vortex at wavenumber k_u)
    coupled with a decaying thermal/passive scalar mode at wavenumber k_s:
      ux(x,y,t) =  sin(k_u x) cos(k_u y) exp(-2 nu k_u^2 t)
      uy(x,y,t) = -cos(k_u x) sin(k_u y) exp(-2 nu k_u^2 t)
      s(x,y,t)  =  sin(k_s x) sin(k_s y) exp(-2 kappa k_s^2 t)
    Setting k_u != k_s reflects physical scale separation in convection / high-Pr flows
    (large convection rolls vs finer thermal plumes).
    """
    Lx = 2.0 * math.pi
    Ly = 2.0 * math.pi
    dx = Lx / H
    dy = Ly / W
    x_grid = np.arange(H) * dx
    y_grid = np.arange(W) * dy
    XX, YY = np.meshgrid(x_grid, y_grid, indexing="ij")

    clip = np.zeros((T, 12, H, W), dtype=np.float64)
    for t_idx in range(T):
        t = t_idx * dt
        dec_u = math.exp(-2.0 * nu * (k_u ** 2) * t)
        dec_s = math.exp(-2.0 * kappa * (k_s ** 2) * t)
        ux = np.sin(k_u * XX) * np.cos(k_u * YY) * dec_u
        uy = -np.cos(k_u * XX) * np.sin(k_u * YY) * dec_u
        s = np.sin(k_s * XX) * np.sin(k_s * YY) * dec_s
        p = -0.25 * (np.cos(2.0 * k_u * XX) + np.cos(2.0 * k_u * YY)) * (dec_u ** 2)
        clip[t_idx, 0] = s
        clip[t_idx, 1] = p
        clip[t_idx, 2] = ux
        clip[t_idx, 3] = uy

    if noise_frac > 0.0:
        rng = np.random.default_rng(seed)
        for c in (0, 1, 2, 3):
            rms = float(np.sqrt(np.mean(clip[:, c] ** 2)))
            clip[:, c] += rng.normal(0.0, noise_frac * rms, size=clip[:, c].shape)

    return {
        "x": clip[None, ...],
        "dx": np.array([dx], dtype=np.float64),
        "dy": np.array([dy], dtype=np.float64),
        "dt": np.array([dt], dtype=np.float64),
    }


def test_01_output_shape_and_names() -> None:
    assert len(FEATURE_NAMES_74_77) == 24
    inp = _make_taylor_green_and_scalar(nu=0.05, kappa=0.025, H=64, W=64)
    out = compute_families_74_77_numpy(inp)
    assert out.shape == (1, 24), out.shape
    assert np.all(np.isfinite(out))
    print("[PASS] test_01_output_shape_and_names (shape=(1, 24), all finite)")


def test_02_exact_clean_nu_kappa_pr_recovery() -> None:
    nu_true = 0.06
    kappa_true = 0.015
    pr_true = nu_true / kappa_true  # 4.0
    inp = _make_taylor_green_and_scalar(nu=nu_true, kappa=kappa_true, T=8, H=128, W=128, dt=0.01)
    out = compute_families_74_77_numpy(inp)[0]
    nu_est = math.exp(out[1])       # f74_log_nu_ro_lag1_unbiased
    D_est = math.exp(out[7])        # f75_log_D_by_lag1_unbiased
    pr_est = math.exp(out[13])      # f76_log_pr_lag1_unbiased
    assert abs(nu_est - nu_true) / nu_true < 0.02, (nu_est, nu_true)
    assert abs(D_est - kappa_true) / kappa_true < 0.02, (D_est, kappa_true)
    assert abs(pr_est - pr_true) / pr_true < 0.03, (pr_est, pr_true)
    print(f"[PASS] test_02_exact_clean_nu_kappa_pr_recovery (nu={nu_est:.4f}/{nu_true}, D={D_est:.4f}/{kappa_true}, Pr={pr_est:.3f}/{pr_true})")


def test_03_noise_5pct_prandtl_suppression_vs_lap2() -> None:
    """Core verification of noise-immune budget fix: under 5% Gaussian noise on 128x128
    with realistic scale separation (velocity roll k_u=1, thermal plume k_s=3),
    pointwise 2nd-order Laplacian attenuation scales as k^4 and blows up Prandtl by
    nearly two orders of magnitude, whereas lag-1 1st-order integral budgets stay unbiased!"""
    nu_true = 0.08
    kappa_true = 0.02
    pr_true = nu_true / kappa_true  # 4.0
    inp_noisy = _make_taylor_green_and_scalar(
        nu=nu_true, kappa=kappa_true, T=8, H=128, W=128, dt=0.01, k_u=1, k_s=3, noise_frac=0.05, seed=7
    )
    out = compute_families_74_77_numpy(inp_noisy)[0]
    base = estimate_pointwise_laplacian_baseline(
        inp_noisy["x"][0], float(inp_noisy["dx"][0]), float(inp_noisy["dy"][0]), float(inp_noisy["dt"][0])
    )
    nu_lag1 = math.exp(out[1])
    pr_lag1 = math.exp(out[13])

    err_nu_base = abs(math.log10(base["nu_lap2_ols"]) - math.log10(nu_true))
    err_nu_lag1 = abs(math.log10(nu_lag1) - math.log10(nu_true))
    err_pr_base = abs(math.log10(base["pr_lap2_ols"]) - math.log10(pr_true))
    err_pr_lag1 = abs(math.log10(pr_lag1) - math.log10(pr_true))

    assert err_nu_lag1 < 0.05 and err_nu_base > 20.0 * err_nu_lag1, (err_nu_base, err_nu_lag1)
    assert err_pr_lag1 < 0.05 and err_pr_base > 20.0 * err_pr_lag1, (err_pr_base, err_pr_lag1)
    print(
        f"[PASS] test_03_noise_5pct_prandtl_suppression_vs_lap2 "
        f"(nu log10-err: {err_nu_base:.3f} -> {err_nu_lag1:.4f} [{err_nu_base/max(err_nu_lag1,1e-9):.1f}x better]; "
        f"Pr log10-err: {err_pr_base:.3f} -> {err_pr_lag1:.4f} [{err_pr_base/max(err_pr_lag1,1e-9):.1f}x better])"
    )


def test_04_lag1_beats_raw_1st_order_under_10pct_noise() -> None:
    """Verify lag-1 cross-dissipation eliminates the +sigma^2/(2h^2) denominator bias
    that even standard 1st-order integral budgets suffer at 10% sensor noise."""
    nu_true = 0.05
    kappa_true = 0.025
    inp = _make_taylor_green_and_scalar(
        nu=nu_true, kappa=kappa_true, T=8, H=128, W=128, dt=0.015, noise_frac=0.10, seed=99
    )
    out = compute_families_74_77_numpy(inp)[0]
    nu_raw = math.exp(out[0])
    nu_lag1 = math.exp(out[1])
    err_raw = abs(nu_raw - nu_true) / nu_true
    err_lag1 = abs(nu_lag1 - nu_true) / nu_true
    assert err_lag1 < 0.05 and err_raw > 5.0 * err_lag1, (err_raw, err_lag1, nu_raw, nu_lag1)
    print(f"[PASS] test_04_lag1_beats_raw_1st_order_under_10pct_noise (rel err: raw={err_raw:.3f} vs lag1={err_lag1:.4f})")


def test_05_zernike_fourier_rotation_and_shift_invariance() -> None:
    """Verify Family 77 DC-centered even-m Fourier Zernike moments are strictly invariant
    under 90-deg rotation and cyclic shift even on generic ASYMMETRIC fields (0.00e+00 drift),
    and that all four modes (2,0), (2,2), (4,0), (4,2) are non-vanishing."""
    rng = np.random.default_rng(2026)
    T, H, W = 6, 64, 64
    dx = dy = 2.0 * math.pi / H
    dt = 0.02
    x0 = np.zeros((T, 12, H, W), dtype=np.float64)
    # Generic asymmetric multi-mode field + random smooth asymmetry (no 4-fold symmetry!)
    yy, xx = np.meshgrid(np.linspace(0, 2 * math.pi, H, endpoint=False), np.linspace(0, 2 * math.pi, W, endpoint=False), indexing="ij")
    asym = (
        1.3 * np.sin(xx + 0.4) * np.cos(2 * yy - 0.7)
        + 0.8 * np.cos(3 * xx + yy)
        + 0.5 * rng.normal(0.0, 1.0, size=(H, W))
    )
    for t in range(T):
        x0[t, 0] = asym * (1.0 - 0.03 * t)
        x0[t, 2] = np.sin(xx) * np.cos(yy)
        x0[t, 3] = -np.cos(xx) * np.sin(yy)

    # Arbitrary cyclic shift + 90-degree rotation
    x_rot = np.rot90(np.roll(x0, shift=(13, -17), axis=(-2, -1)), k=1, axes=(-2, -1)).copy()
    ux_r, uy_r = x_rot[:, 2].copy(), x_rot[:, 3].copy()
    x_rot[:, 2] = -uy_r
    x_rot[:, 3] = ux_r

    f0 = compute_families_74_77_single(x0, dx, dy, dt)
    fr = compute_families_74_77_single(x_rot, dy, dx, dt)
    # Indices 18..21 are f77_lzm_{20,22,40,42}_fourier_s
    diff_lzm = float(np.max(np.abs(f0[18:22] - fr[18:22])))
    assert diff_lzm < 1e-11, f"Fourier Zernike asymmetric invariance broken: diff={diff_lzm}"
    assert np.all(f0[18:22] > -12.0), f"Degenerate/dead Zernike mode detected: {f0[18:22]}"
    print(f"[PASS] test_05_zernike_fourier_rotation_and_shift_invariance (asymmetric max diff={diff_lzm:.2e}, modes={[round(v,2) for v in f0[18:22]]})")


def test_06_arbitrary_grid_and_T_invariance() -> None:
    """Verify non-standard T=5, small 32x32, and rectangular 48x96 anisotropic grids run cleanly."""
    for (T, H, W, dx, dy) in [(5, 32, 32, 0.1, 0.1), (12, 48, 96, 0.08, 0.02), (4, 64, 64, 0.05, 0.05)]:
        rng = np.random.default_rng(T + H + W)
        x = rng.normal(0.0, 1.0, size=(2, T, 12, H, W))
        out = compute_families_74_77_numpy(
            {"x": x, "dx": np.full(2, dx), "dy": np.full(2, dy), "dt": np.full(2, 0.01)}
        )
        assert out.shape == (2, 24) and np.all(np.isfinite(out))
    print("[PASS] test_06_arbitrary_grid_and_T_invariance (32x32 T=5, 48x96 T=12, 64x64 T=4)")


def test_07_2axis_boundary_detection() -> None:
    """Verify f77_open_boundary_2axis_ratio cleanly separates interior-concentrated fields from 2-axis wall boundary layers."""
    H, W, T = 64, 64, 4
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    interior_blob = np.exp(-10.0 * (xx ** 2 + yy ** 2))
    # Genuine wall boundary layer concentrated along all four walls (x = +-1, y = +-1)
    dist_wall = np.minimum(1.0 - np.abs(xx), 1.0 - np.abs(yy))
    wall_layer = np.exp(-40.0 * (dist_wall ** 2))

    x_int = np.zeros((1, T, 4, H, W))
    x_wall = np.zeros((1, T, 4, H, W))
    x_int[0, :, 0] = interior_blob[None, :, :]
    x_wall[0, :, 0] = wall_layer[None, :, :]
    meta = {"dx": np.array([0.05]), "dy": np.array([0.05]), "dt": np.array([0.01])}

    r_int = compute_families_74_77_numpy({"x": x_int, **meta})[0, 23]
    r_wall = compute_families_74_77_numpy({"x": x_wall, **meta})[0, 23]
    assert r_int > r_wall + 1.0, (r_int, r_wall)
    print(f"[PASS] test_07_2axis_boundary_detection (interior={r_int:.3f} > wall={r_wall:.3f})")


def main() -> int:
    tests = [
        test_01_output_shape_and_names,
        test_02_exact_clean_nu_kappa_pr_recovery,
        test_03_noise_5pct_prandtl_suppression_vs_lap2,
        test_04_lag1_beats_raw_1st_order_under_10pct_noise,
        test_05_zernike_fourier_rotation_and_shift_invariance,
        test_06_arbitrary_grid_and_T_invariance,
        test_07_2axis_boundary_detection,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} FAMILY 74..77 PHYSICS & NOISE-IMMUNITY TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

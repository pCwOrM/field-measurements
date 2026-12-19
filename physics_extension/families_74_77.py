"""
families_74_77.py
=================
Analytical physical extension (`Family 74 .. Family 77`, 24 scalar outputs)
matching `program_patched.py`'s exact `(B, T, C, H, W)` input dictionary interface and
extending the 73-family (`1,102`-output) base program to 77 families (`1,126` outputs).

Key Mathematical Construction (algebraic identities checked in `formal_lean4/NoiseRobustBudgets.lean`):
  1st-order Lag-1 Cross-Temporal Integral Conservation Budgets:
    - Numerator: temporal linear slope of spatial energy/variance (`E_t = 0.5 <u_t^2>`),
      whose additive temporally stationary noise bias cancels in expectation under
      time differentiation (`E[slope_t(noise^2)] = 0`).
    - Denominator: lag-1 cross-temporal 1st-order dissipation (`<omega_t * omega_{t+1}>`
      or `<grad s_t . grad s_{t+1}>`), which uses ONLY 1st-order gradients (avoiding the
      `O(sigma^2 / h^4)` Laplacian amplification) AND eliminates the positive `O(sigma^2 / h^2)`
      same-frame quadratic noise floor under frame-independent zero-mean noise.
    - Weak-form sin^2(pi*y/Ly) wall-weighted thermal budget (test-function integration by
      parts, Reinbold et al. 2020 / Messenger & Bortz 2021, applied to Rayleigh-Benard
      dissipation balances, Shraiman & Siggia 1990) plus orthogonal Fourier-Zernike
      moments (Sariyanidi et al., IEEE ICIP 2012).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

FEATURE_NAMES_74_77: List[str] = [
    # Family 74 (_feat_73): Reynolds-Orr 1st-order momentum budget (6)
    "f74_log_nu_ro_raw",
    "f74_log_nu_ro_lag1_unbiased",
    "f74_log_re_ro_lag1_unbiased",
    "f74_ke_log_decay_rate",
    "f74_ens_lag1_snr_ratio",
    "f74_log_nu_ro_interior_2axis",
    # Family 75 (_feat_74): Batchelor-Yaglom 1st-order scalar & Schmidt budget (6)
    "f75_log_D_by_raw",
    "f75_log_D_by_lag1_unbiased",
    "f75_log_sc_lag1_unbiased",
    "f75_scalar_var_log_decay_rate",
    "f75_grad_s_lag1_snr_ratio",
    "f75_log_D_by_interior_2axis",
    # Family 76 (_feat_75): Shraiman-Siggia convection & unbiased Prandtl budget (6)
    "f76_log_kappa_ss_lag1_unbiased",
    "f76_log_pr_lag1_unbiased",
    "f76_log_nusselt_proxy",
    "f76_buoyancy_flux_corr",
    "f76_log_pr_interior_2axis",
    "f76_thermal_enstrophy_lag1_ratio",
    # Family 77 (_feat_76): Orthogonal Fourier Zernike Moments (IEEE ICIP 2012) & 2-axis stability (6)
    "f77_lzm_20_fourier_s",
    "f77_lzm_22_fourier_s",
    "f77_lzm_40_fourier_s",
    "f77_lzm_42_fourier_s",
    "f77_lzm_22_spatial_vort",
    "f77_open_boundary_2axis_ratio",
]


def _centered_grad_2d(
    field: np.ndarray,
    dx: float,
    dy: float,
    periodic_y: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    2nd-order 1st-derivative gradient `(df/dx, df/dy)` for `(T, H, W)` using physical
    cell spacings `(dx, dy)` (axis -2 = x with `dx`, axis -1 = y with `dy`).
    When `periodic_y=False` (wall-bounded domains such as Rayleigh-Benard), axis -1
    uses 2nd-order one-sided boundary stencils (`np.gradient(..., edge_order=2)`) so
    hot/cold walls never wrap across periodic `np.roll`.
    """
    df_dx = (np.roll(field, -1, axis=-2) - np.roll(field, 1, axis=-2)) / (2.0 * dx)
    if periodic_y:
        df_dy = (np.roll(field, -1, axis=-1) - np.roll(field, 1, axis=-1)) / (2.0 * dy)
    else:
        df_dy = np.gradient(field, dy, axis=-1, edge_order=2)
    return df_dx, df_dy


def _linear_time_slope(series_t: np.ndarray, dt: float, eps: float = 1e-15) -> float:
    """Exact OLS linear slope d(series)/dt over arbitrary clip length T >= 2."""
    t_len = series_t.shape[0]
    if t_len < 2:
        return 0.0
    t_axis = np.arange(t_len, dtype=np.float64) * dt
    tc = t_axis - np.mean(t_axis)
    return float(np.sum(tc * (series_t - np.mean(series_t))) / (np.sum(tc * tc) + eps))


def _interior_slice_2axis(h: int, w: int, margin_frac: float = 0.125) -> Tuple[slice, slice]:
    """Symmetric 2-axis interior crop safe for any H, W >= 8 (eliminates y-only bias)."""
    mh = min(max(2, int(round(h * margin_frac))), max(1, (h - 4) // 2))
    mw = min(max(2, int(round(w * margin_frac))), max(1, (w - 4) // 2))
    return slice(mh, h - mh), slice(mw, w - mw)


def _zernike_radial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    m_abs = abs(m)
    out = np.zeros_like(rho, dtype=np.float64)
    for s in range((n - m_abs) // 2 + 1):
        sign = -1.0 if (s % 2 == 1) else 1.0
        coeff = (
            sign
            * math.factorial(n - s)
            / (
                math.factorial(s)
                * math.factorial((n + m_abs) // 2 - s)
                * math.factorial((n - m_abs) // 2 - s)
            )
        )
        out += coeff * (rho ** (n - 2 * s))
    return out


_ZERNIKE_FOURIER_CACHE: Dict[int, Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray]]] = {}
_ZERNIKE_SPATIAL_CACHE: Dict[int, Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray]]] = {}


def _get_fourier_zernike_basis(side: int) -> Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray]]:
    """Exact DC-centered, D4-symmetric Fourier-plane Zernike basis (even-m modes non-vanishing on real power spectra)."""
    if side in _ZERNIKE_FOURIER_CACHE:
        return _ZERNIKE_FOURIER_CACHE[side]
    # Exact fftshift frequency grid in [-1, 1): DC sits identically at index side // 2
    k_axis = np.fft.fftshift(np.fft.fftfreq(side)) * 2.0
    yy, xx = np.meshgrid(k_axis, k_axis, indexing="ij")
    rho = np.sqrt(xx * xx + yy * yy)
    theta = np.arctan2(yy, xx)
    mask = rho <= 1.0
    # Exclude unpaired Nyquist line on even grids so 90-deg rotation is exact to machine precision
    if side % 2 == 0:
        mask[0, :] = False
        mask[:, 0] = False
    rho_safe = np.where(mask, rho, 0.0)
    basis: Dict[Tuple[int, int], np.ndarray] = {}
    for n, m in ((2, 0), (2, 2), (4, 0), (4, 2)):
        r_nm = _zernike_radial(n, m, rho_safe)
        basis[(n, m)] = np.where(mask, r_nm * np.exp(1j * m * theta), 0.0 + 0.0j)
    _ZERNIKE_FOURIER_CACHE[side] = (mask, basis)
    return mask, basis


def _get_spatial_zernike_basis(side: int) -> Tuple[np.ndarray, Dict[Tuple[int, int], np.ndarray]]:
    if side in _ZERNIKE_SPATIAL_CACHE:
        return _ZERNIKE_SPATIAL_CACHE[side]
    coords = np.linspace(-1.0, 1.0, side, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rho = np.sqrt(xx * xx + yy * yy)
    theta = np.arctan2(yy, xx)
    mask = rho <= 1.0
    rho_safe = np.where(mask, rho, 0.0)
    basis: Dict[Tuple[int, int], np.ndarray] = {}
    for n, m in ((2, 2),):
        r_nm = _zernike_radial(n, m, rho_safe)
        basis[(n, m)] = np.where(mask, r_nm * np.exp(1j * m * theta), 0.0 + 0.0j)
    _ZERNIKE_SPATIAL_CACHE[side] = (mask, basis)
    return mask, basis


def _zernike_magnitudes_fourier_and_spatial(
    scalar_t: np.ndarray,
    vort_t: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[float, float, float, float, float]:
    """
    Compute shift+rotation-invariant even-m Fourier Zernike magnitudes (2,0), (2,2), (4,0), (4,2)
    on the DC-centered time-averaged log-power spectrum of `scalar_t`, plus spatial (2,2)
    on mean vorticity magnitude.
    """
    _, h, w = scalar_t.shape
    side = min(h, w)
    h0 = (h - side) // 2
    w0 = (w - side) // 2
    s_sq = scalar_t[:, h0 : h0 + side, w0 : w0 + side]
    v_sq = vort_t[:, h0 : h0 + side, w0 : w0 + side]

    s_zero = s_sq - np.mean(s_sq, axis=(-2, -1), keepdims=True)
    fft_pow = np.mean(np.abs(np.fft.fftshift(np.fft.fft2(s_zero, axes=(-2, -1)), axes=(-2, -1))) ** 2, axis=0)
    spec_img = np.log1p(fft_pow / (np.mean(fft_pow) + eps))

    f_mask, f_basis = _get_fourier_zernike_basis(side)
    n_fdisk = float(np.sum(f_mask)) + eps

    def _proj_f(img: np.ndarray, n: int, m: int) -> float:
        norm_img = img / (np.sqrt(np.mean(img[f_mask] ** 2)) + eps)
        val = ((n + 1.0) / math.pi) * np.sum(norm_img * np.conj(f_basis[(n, m)])) * (math.pi / n_fdisk)
        return float(abs(val))

    a20 = _proj_f(spec_img, 2, 0)
    a22 = _proj_f(spec_img, 2, 2)
    a40 = _proj_f(spec_img, 4, 0)
    a42 = _proj_f(spec_img, 4, 2)

    s_mask, s_basis = _get_spatial_zernike_basis(side)
    n_sdisk = float(np.sum(s_mask)) + eps
    vort_mag = np.mean(np.abs(v_sq), axis=0)
    norm_v = vort_mag / (np.sqrt(np.mean(vort_mag[s_mask] ** 2)) + eps)
    v22 = float(abs((3.0 / math.pi) * np.sum(norm_v * np.conj(s_basis[(2, 2)])) * (math.pi / n_sdisk)))

    return (
        math.log(a20 + eps),
        math.log(a22 + eps),
        math.log(a40 + eps),
        math.log(a42 + eps),
        math.log(v22 + eps),
    )


def compute_families_74_77_single(
    x_clip: np.ndarray,
    dx: float,
    dy: float,
    dt: float,
    eps: float = 1e-10,
    periodic_y: bool = True,
) -> np.ndarray:
    """
    Compute all 24 scalar features (`Family 74..77`) for a single clip `(T, C, H, W)`.
    Safe for any `T >= 2`, `C >= 4`, `H >= 8`, `W >= 8`, isotropic or anisotropic `(dx, dy)`.
    Pass `periodic_y=False` on wall-bounded domains (e.g., Rayleigh-Benard) to use
    2nd-order one-sided wall stencils and consistent trapezoidal weak-form quadrature.
    """
    T, C, H, W = x_clip.shape
    s = np.asarray(x_clip[:, 0], dtype=np.float64)
    ux = np.asarray(x_clip[:, 2], dtype=np.float64) if C > 2 else np.zeros_like(s)
    uy = np.asarray(x_clip[:, 3], dtype=np.float64) if C > 3 else np.zeros_like(s)

    sl_h, sl_w = _interior_slice_2axis(H, W)

    # 1st-order physical gradients (NEVER 2nd-order Laplacian!)
    dux_dx, dux_dy = _centered_grad_2d(ux, dx, dy, periodic_y=periodic_y)
    duy_dx, duy_dy = _centered_grad_2d(uy, dx, dy, periodic_y=periodic_y)
    omega = duy_dx - dux_dy

    ds_dx, ds_dy = _centered_grad_2d(s, dx, dy, periodic_y=periodic_y)

    # ------------------------------------------------------------------
    # Family 74 (_feat_73): Reynolds-Orr Momentum Conservation Budget (6)
    # ------------------------------------------------------------------
    ke_t = 0.5 * np.mean(ux * ux + uy * uy, axis=(-2, -1))
    dke_dt = _linear_time_slope(ke_t, dt)

    ens_raw = float(np.mean(omega * omega))
    if T >= 2:
        ens_lag1 = float(np.mean(omega[:-1] * omega[1:]))
    else:
        ens_lag1 = ens_raw
    ens_lag1_pos = max(ens_lag1, eps)

    nu_ro_raw = max(-dke_dt / (ens_raw + eps), eps)
    nu_ro_lag1 = max(-dke_dt / ens_lag1_pos, eps)

    ke_log_slope = -_linear_time_slope(np.log(ke_t + eps), dt)
    ens_snr_ratio = math.log(ens_lag1_pos / (ens_raw + eps))

    # 2-axis interior variant (wall-safe for non-periodic laboratory flows)
    ke_int_t = 0.5 * np.mean(ux[:, sl_h, sl_w] ** 2 + uy[:, sl_h, sl_w] ** 2, axis=(-2, -1))
    dke_int_dt = _linear_time_slope(ke_int_t, dt)
    om_int = omega[:, sl_h, sl_w]
    ens_int_lag1 = float(np.mean(om_int[:-1] * om_int[1:])) if T >= 2 else float(np.mean(om_int * om_int))
    nu_ro_int = max(-dke_int_dt / max(ens_int_lag1, eps), eps)

    f74 = [
        math.log(nu_ro_raw),
        math.log(nu_ro_lag1),
        -math.log(nu_ro_lag1),
        ke_log_slope,
        ens_snr_ratio,
        math.log(nu_ro_int),
    ]

    # ------------------------------------------------------------------
    # Family 75 (_feat_74): Batchelor-Yaglom Scalar & Schmidt Budget (6)
    # ------------------------------------------------------------------
    s_prime = s - np.mean(s, axis=(-2, -1), keepdims=True)
    svar_t = 0.5 * np.mean(s_prime * s_prime, axis=(-2, -1))
    dsvar_dt = _linear_time_slope(svar_t, dt)

    gs_raw = float(np.mean(ds_dx * ds_dx + ds_dy * ds_dy))
    if T >= 2:
        gs_lag1 = float(np.mean(ds_dx[:-1] * ds_dx[1:] + ds_dy[:-1] * ds_dy[1:]))
    else:
        gs_lag1 = gs_raw
    gs_lag1_pos = max(gs_lag1, eps)

    D_by_raw = max(-dsvar_dt / (gs_raw + eps), eps)
    D_by_lag1 = max(-dsvar_dt / gs_lag1_pos, eps)
    sc_lag1 = max(nu_ro_lag1 / D_by_lag1, eps)

    svar_log_slope = -_linear_time_slope(np.log(svar_t + eps), dt)
    gs_snr_ratio = math.log(gs_lag1_pos / (gs_raw + eps))

    # 2-axis interior scalar budget
    s_int = s[:, sl_h, sl_w]
    s_int_p = s_int - np.mean(s_int, axis=(-2, -1), keepdims=True)
    svar_int_t = 0.5 * np.mean(s_int_p * s_int_p, axis=(-2, -1))
    dsvar_int_dt = _linear_time_slope(svar_int_t, dt)
    gsx_i, gsy_i = ds_dx[:, sl_h, sl_w], ds_dy[:, sl_h, sl_w]
    gs_int_lag1 = (
        float(np.mean(gsx_i[:-1] * gsx_i[1:] + gsy_i[:-1] * gsy_i[1:]))
        if T >= 2
        else float(np.mean(gsx_i * gsx_i + gsy_i * gsy_i))
    )
    D_by_int = max(-dsvar_int_dt / max(gs_int_lag1, eps), eps)

    f75 = [
        math.log(D_by_raw),
        math.log(D_by_lag1),
        math.log(sc_lag1),
        svar_log_slope,
        gs_snr_ratio,
        math.log(D_by_int),
    ]

    # ------------------------------------------------------------------
    # Family 76 (_feat_75): Weak-form wall-weighted thermal & Prandtl budget (6)
    # ------------------------------------------------------------------
    # Weak-form sin^2(pi*y/Ly) wall-safe thermal dissipation weight:
    #   d/dt <0.5 * psi * s'^2> = -kappa * (<psi * |grad s|^2> - 0.5 * <psi'' * s'^2>)
    y_norm = np.linspace(0.0, 1.0, W, dtype=np.float64)
    if periodic_y:
        Ly = max(W * dy, eps)
        w_quad = np.ones(W, dtype=np.float64) / float(W)
    else:
        Ly = max((W - 1) * dy, eps)
        w_quad = np.ones(W, dtype=np.float64)
        w_quad[0] = 0.5
        w_quad[-1] = 0.5
        w_quad /= float(np.sum(w_quad))
    w_q = w_quad[None, None, :]
    psi_y = (np.sin(math.pi * y_norm) ** 2)[None, None, :]
    psi_yy = (2.0 * ((math.pi / Ly) ** 2) * np.cos(2.0 * math.pi * y_norm))[None, None, :]
    w_norm = float(np.sum(w_q * psi_y)) + eps

    def _y_mean(arr: np.ndarray) -> np.ndarray:
        return np.sum(arr * w_q, axis=-1).mean(axis=-1)

    svar_w_t = 0.5 * _y_mean(psi_y * (s_prime * s_prime)) / w_norm
    dsvar_w_dt = _linear_time_slope(svar_w_t, dt)
    if T >= 2:
        gs_w_lag1 = float(np.mean(_y_mean(psi_y * (ds_dx[:-1] * ds_dx[1:] + ds_dy[:-1] * ds_dy[1:]))) / w_norm)
        ibp_curv_lag1 = float(0.5 * np.mean(_y_mean(psi_yy * (s_prime[:-1] * s_prime[1:]))) / w_norm)
    else:
        gs_w_lag1 = float(np.mean(_y_mean(psi_y * (ds_dx * ds_dx + ds_dy * ds_dy))) / w_norm)
        ibp_curv_lag1 = float(0.5 * np.mean(_y_mean(psi_yy * (s_prime * s_prime))) / w_norm)
    denom_ss = gs_w_lag1 - ibp_curv_lag1
    if denom_ss <= 0.1 * max(gs_w_lag1, eps):
        denom_ss = max(gs_w_lag1, eps)
    kappa_ss_lag1 = max(-dsvar_w_dt / max(denom_ss, eps), eps)

    pr_lag1 = max(nu_ro_lag1 / kappa_ss_lag1, eps)
    pr_int = max(nu_ro_int / D_by_int, eps)

    # Buoyancy flux <uy * s'> and Nusselt convective-to-conductive ratio
    buoy_flux = float(np.mean(uy * s_prime))
    uy_rms = float(np.sqrt(np.mean(uy * uy) + eps))
    sp_rms = float(np.sqrt(np.mean(s_prime * s_prime) + eps))
    buoy_corr = buoy_flux / (uy_rms * sp_rms + eps)
    cond_flux = kappa_ss_lag1 * float(np.mean(np.abs(ds_dy))) + eps
    nusselt_proxy = math.log1p(abs(buoy_flux) / cond_flux)
    therm_ens_ratio = math.log((gs_lag1_pos + eps) / (ens_lag1_pos + eps))

    f76 = [
        math.log(kappa_ss_lag1),
        math.log(pr_lag1),
        nusselt_proxy,
        buoy_corr,
        math.log(pr_int),
        therm_ens_ratio,
    ]

    # ------------------------------------------------------------------
    # Family 77 (_feat_76): Orthogonal Fourier Zernike (IEEE ICIP 2012) & 2-Axis (6)
    # ------------------------------------------------------------------
    lz20, lz22, lz40, lz42, lz_v22 = _zernike_magnitudes_fourier_and_spatial(s, omega, eps=eps)

    tot_field = ux * ux + uy * uy + s_prime * s_prime
    int_mask = np.zeros((H, W), dtype=bool)
    int_mask[sl_h, sl_w] = True
    e_int = float(np.mean(tot_field[:, int_mask]))
    e_bnd = float(np.mean(tot_field[:, ~int_mask])) if np.any(~int_mask) else e_int
    open_bnd_ratio = math.log((e_int + eps) / (e_bnd + eps))

    f77 = [lz20, lz22, lz40, lz42, lz_v22, open_bnd_ratio]

    return np.asarray(f74 + f75 + f76 + f77, dtype=np.float64)


def compute_families_74_77_numpy(inp: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Batch NumPy interface matching `it98b.py`'s input dict:
      inp = {"x": (B, T, C, H, W), "dx": (B,), "dy": (B,), "dt": (B,)}
    Returns float64 array of shape `(B, 24)`.
    """
    x = np.asarray(inp["x"], dtype=np.float64)
    B = x.shape[0]
    dx = np.broadcast_to(np.asarray(inp["dx"], dtype=np.float64), (B,))
    dy = np.broadcast_to(np.asarray(inp["dy"], dtype=np.float64), (B,))
    dt = np.broadcast_to(np.asarray(inp["dt"], dtype=np.float64), (B,))
    rows = [compute_families_74_77_single(x[b], float(dx[b]), float(dy[b]), float(dt[b])) for b in range(B)]
    return np.stack(rows, axis=0)


def compute_families_74_77_torch(inp: Dict[str, object]):
    """Drop-in PyTorch wrapper returning `(B, 24)` on the input tensor's device and dtype."""
    import torch

    x_t = inp["x"]
    np_inp = {
        "x": x_t.detach().cpu().numpy(),
        "dx": inp["dx"].detach().cpu().numpy(),
        "dy": inp["dy"].detach().cpu().numpy(),
        "dt": inp["dt"].detach().cpu().numpy(),
    }
    arr = compute_families_74_77_numpy(np_inp)
    return torch.from_numpy(arr).to(device=x_t.device, dtype=x_t.dtype)


def estimate_pointwise_laplacian_baseline(
    x_clip: np.ndarray,
    dx: float,
    dy: float,
    dt: float,
    eps: float = 1e-10,
) -> Dict[str, float]:
    """
    Reference 2nd-order finite-difference pointwise OLS estimator (mirroring `_feat_4`
    / pointwise `du/dt = nu * nabla^2 u` and `ds/dt = D * nabla^2 s` in `it98b.py`)
    used as the apples-to-apples baseline in `run_noise_benchmark.py`.
    """
    s = np.asarray(x_clip[:, 0], dtype=np.float64)
    ux = np.asarray(x_clip[:, 2], dtype=np.float64)
    uy = np.asarray(x_clip[:, 3], dtype=np.float64)

    def _lap2(f: np.ndarray) -> np.ndarray:
        fxx = (np.roll(f, -1, axis=-2) - 2.0 * f + np.roll(f, 1, axis=-2)) / (dx * dx)
        fyy = (np.roll(f, -1, axis=-1) - 2.0 * f + np.roll(f, 1, axis=-1)) / (dy * dy)
        return fxx + fyy

    # Midpoint Laplacian vs centered/forward time derivative
    dux_dt = (ux[1:] - ux[:-1]) / dt
    duy_dt = (uy[1:] - uy[:-1]) / dt
    ds_dt = (s[1:] - s[:-1]) / dt

    lap_ux = 0.5 * (_lap2(ux[1:]) + _lap2(ux[:-1]))
    lap_uy = 0.5 * (_lap2(uy[1:]) + _lap2(uy[:-1]))
    lap_s = 0.5 * (_lap2(s[1:]) + _lap2(s[:-1]))

    # Pointwise OLS: nu_hat = <du_dt, lap_u> / <lap_u, lap_u>
    num_u = float(np.mean(dux_dt * lap_ux + duy_dt * lap_uy))
    den_u = float(np.mean(lap_ux * lap_ux + lap_uy * lap_uy)) + eps
    nu_ols = max(num_u / den_u, eps)

    num_s = float(np.mean(ds_dt * lap_s))
    den_s = float(np.mean(lap_s * lap_s)) + eps
    D_ols = max(num_s / den_s, eps)

    return {
        "nu_lap2_ols": nu_ols,
        "D_lap2_ols": D_ols,
        "pr_lap2_ols": max(nu_ols / D_ols, eps),
        "sc_lap2_ols": max(nu_ols / D_ols, eps),
    }

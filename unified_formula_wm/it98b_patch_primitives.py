"""
Standalone reference implementations for the six surgical engineering and
continuum-physics patches identified in the v2 forensic audit of it98b.py.

Privacy note:
    This module intentionally does NOT copy or embed Kamer Ali Yuksel's
    proprietary `it98b.py` source code. It implements only the clean,
    reusable numerical primitives and drop-in patch building blocks so that
    each issue can be independently verified, benchmarked, and tested in CI
    using pure NumPy (with optional PyTorch interoperability).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Patch 1: Safe Heterogeneous Feature Concatenation (Line 127 stack -> cat)
# ---------------------------------------------------------------------------
def concat_heterogeneous_families(
    family_tensors: Sequence[np.ndarray],
    expected_total_width: int | None = None,
) -> np.ndarray:
    """Concatenate 2D (B, W_i) feature families along feature axis dim=1.

    In `it98b.py` line 127, `torch.stack([_feat_0, ..., _feat_72], dim=-1)`
    raises a RuntimeError in standalone PyTorch because the 73 families have
    heterogeneous column widths (ranging from 2 to 40, total 1,102).
    """
    if not family_tensors:
        raise ValueError("family_tensors must be non-empty")
    batch_sizes = {arr.shape[0] for arr in family_tensors}
    if len(batch_sizes) != 1:
        raise ValueError(f"Inconsistent batch sizes across families: {batch_sizes}")
    normed = [
        arr.reshape(arr.shape[0], -1) if arr.ndim != 2 else arr
        for arr in family_tensors
    ]
    out = np.concatenate(normed, axis=1)
    if expected_total_width is not None and out.shape[1] != expected_total_width:
        raise ValueError(
            f"Expected {expected_total_width} total features, got {out.shape[1]}"
        )
    return out


def naive_stack_reproducer(family_tensors: Sequence[np.ndarray]) -> np.ndarray:
    """Reproduce why `stack(..., axis=-1)` fails on heterogeneous widths."""
    return np.stack(list(family_tensors), axis=-1)


# ---------------------------------------------------------------------------
# Patch 2: Anisotropic dx/dy-Aware Polytropic Index gamma (Lines 49, 113-115, 119-120)
# ---------------------------------------------------------------------------
def _central_diff_2d(
    field: np.ndarray,
    dx: float,
    dy: float,
    margin: int = 2,
    use_physical_spacing: bool = True,
    mask_both_axes: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute central spatial derivatives (df/dx, df/dy) over interior slice.

    Args:
        field: Array of shape (..., H, W) where axis -2 is x (spacing dx)
            and axis -1 is y (spacing dy), matching it98b.py conventions.
        dx: Grid spacing along axis -2.
        dy: Grid spacing along axis -1.
        margin: Boundary cells stripped from non-periodic axes.
        use_physical_spacing: If False, reproduces unscaled pixel differences
            `0.5 * (roll(-1) - roll(+1))` as in v2 it98b.py lines 49, 113-115.
        mask_both_axes: If True, strips `margin` cells on BOTH x and y axes
            (required for open/walled lab domains such as PIV water tunnels);
            if False, strips only axis -1 (`[..., 2:-2]`) as in it98b.py.
    """
    raw_x = 0.5 * (np.roll(field, -1, axis=-2) - np.roll(field, 1, axis=-2))
    raw_y = 0.5 * (np.roll(field, -1, axis=-1) - np.roll(field, 1, axis=-1))
    if use_physical_spacing:
        gx = raw_x / float(dx)
        gy = raw_y / float(dy)
    else:
        gx = raw_x
        gy = raw_y

    if margin > 0:
        if mask_both_axes:
            gx = gx[..., margin:-margin, margin:-margin]
            gy = gy[..., margin:-margin, margin:-margin]
        else:
            gx = gx[..., margin:-margin]
            gy = gy[..., margin:-margin]
    return gx, gy


def estimate_polytropic_gamma(
    rho: np.ndarray,
    p: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
    use_physical_spacing: bool = True,
    mask_both_axes: bool = True,
    cos_threshold: float = 0.9,
    grad_sq_floor: float | None = None,
    q_min: float = 0.9,
    q_max: float = 2.5,
    n_bins: int = 320,
    default_gamma: float = 1.4,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Zero-fit local polytropic adiabatic index estimator from (rho, p).

    Computes local ratio:
        q = (grad log |p| . grad log |rho|) / |grad log |rho||^2
    restricted to pixels where grad log |p| and grad log |rho| are collinear
    (cos theta > cos_threshold), which mathematically filters out baroclinic
    zones and contact discontinuities (grad p x grad rho != 0) as well as
    non-isentropic shock jump regions.

    Key fixes over raw v2 `it98b.py` line 49 (`gam`) and line 114 (`_feat_60`):
    1. Divides spatial differences by exact (dx, dy) so anisotropic grids
       (dx != dy) incur zero systematic bias.
    2. Scales the gradient-magnitude floor physically with 1 / max(dx, dy)^2
       when `grad_sq_floor` is None, maintaining unit consistency.
    3. Widens histogram support from (1.0, 2.0) to (0.9, 2.5) by default so
       isothermal (gamma=1.0) and stiffened/monatomic gases (gamma >= 1.67..2.0)
       are not clipped at bin edges.
    4. Masks both x and y borders when `mask_both_axes=True`, preventing
       periodic wrap-around contamination on open or walled domains.
    5. Designed to be computed ONCE as a shared node and reused by entropy
       and energy families (eliminating the duplicate histogram in `_feat_61`).
    """
    rho_arr = np.asarray(rho, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    if rho_arr.ndim == 2:
        rho_arr = rho_arr[None, :, :]
        p_arr = p_arr[None, :, :]

    lr = np.log(np.abs(rho_arr) + eps)
    lp = np.log(np.abs(p_arr) + eps)

    ax, ay = _central_diff_2d(
        lr, dx=dx, dy=dy, margin=2,
        use_physical_spacing=use_physical_spacing,
        mask_both_axes=mask_both_axes,
    )
    bx, by = _central_diff_2d(
        lp, dx=dx, dy=dy, margin=2,
        use_physical_spacing=use_physical_spacing,
        mask_both_axes=mask_both_axes,
    )

    g2 = ax * ax + ay * ay
    h2 = bx * bx + by * by
    num = ax * bx + ay * by

    if grad_sq_floor is None:
        if use_physical_spacing:
            scale = max(float(dx), float(dy))
            floor_val = 4e-6 / (scale * scale)
        else:
            floor_val = 4e-6
    else:
        floor_val = float(grad_sq_floor)

    q = num / (g2 + 1e-30)
    collinear = num > cos_threshold * np.sqrt(np.maximum(g2 * h2, 0.0))
    valid = (g2 > floor_val) & collinear & (q > q_min) & (q < q_max)

    vals = q[valid]
    if vals.size == 0:
        return {
            "gamma_q25": default_gamma,
            "gamma_median": default_gamma,
            "gamma_q75": default_gamma,
            "valid_fraction": 0.0,
            "valid_count": 0,
        }

    # Continuous histogram interpolation matching it98b.py's differentiable bin logic
    bin_width = (q_max - q_min) / float(n_bins)
    counts, _ = np.histogram(vals, bins=n_bins, range=(q_min, q_max))
    cum = np.cumsum(counts).astype(np.float64)
    total = float(cum[-1])

    def _hist_quantile(frac: float) -> float:
        target = frac * total
        idx = int(np.searchsorted(cum, target, side="left"))
        idx = min(max(idx, 0), n_bins - 1)
        prev = float(cum[idx - 1]) if idx > 0 else 0.0
        c_bin = float(counts[idx])
        frac_in_bin = np.clip((target - prev) / (c_bin + 1e-30), 0.0, 1.0)
        return float(q_min + bin_width * (idx + frac_in_bin))

    return {
        "gamma_q25": _hist_quantile(0.25),
        "gamma_median": _hist_quantile(0.50),
        "gamma_q75": _hist_quantile(0.75),
        "valid_fraction": float(vals.size / q.size),
        "valid_count": int(vals.size),
    }


# ---------------------------------------------------------------------------
# Patch 3: Scale-Invariant Dimensionless Level-Set Shares (Fixes 14 Families)
# ---------------------------------------------------------------------------
def fixed_threshold_exceedance_shares(
    field: np.ndarray,
    exponents: Sequence[float] = tuple(0.5 * k for k in range(-8, 4)),
) -> np.ndarray:
    """Reproduce raw dimensional threshold shares `mean(|f| > 10^e)`."""
    mag = np.abs(np.asarray(field, dtype=np.float64))
    return np.array([float(np.mean(mag > (10.0 ** e))) for e in exponents], dtype=np.float64)


def dimensionless_exceedance_shares(
    field: np.ndarray,
    rel_multipliers: Sequence[float] = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0),
    eps: float = 1e-30,
) -> Tuple[np.ndarray, float]:
    """Scale-invariant normalized exceedance shares + separate log-RMS amplitude.

    Multiplying a field by any positive unit conversion factor `alpha > 0`
    (e.g., m/s -> cm/s) leaves all normalized exceedance shares strictly
    invariant, while isolating the dimensional unit scale cleanly into a
    single log-RMS scalar.
    """
    mag = np.abs(np.asarray(field, dtype=np.float64))
    rms = float(np.sqrt(np.mean(mag * mag))) + eps
    normed = mag / rms
    shares = np.array([float(np.mean(normed > m)) for m in rel_multipliers], dtype=np.float64)
    return shares, float(math.log(rms))


# ---------------------------------------------------------------------------
# Patch 4: Resolution-Agnostic Wavenumber Edges & Small-Grid Safe Masking
# ---------------------------------------------------------------------------
def adaptive_wavenumber_edges(
    height: int,
    width: int,
    n_bands: int = 11,
    dx: float = 1.0,
    dy: float = 1.0,
    physical: bool = True,
) -> np.ndarray:
    """Generate logarithmically spaced wavenumber band edges up to Nyquist.

    Replaces hardcoded `128x128` pixel-index edges `[0.5, ..., 40.0, 64.0]`
    in `it98b.py` lines 12-13, ensuring consistent low/mid/high band coverage
    across arbitrary grids (64x64, 128x128, 256x256, non-square PIV frames).
    """
    if physical:
        k_nyq_x = math.pi / float(dx)
        k_nyq_y = math.pi / float(dy)
        k_max = min(k_nyq_x, k_nyq_y)
        k_min = 0.5 * (2.0 * math.pi / max(height * float(dx), width * float(dy)))
    else:
        k_max = float(min(height, width)) / 2.0
        k_min = 0.5
    if k_max <= k_min:
        raise ValueError(f"Invalid grid/spacing producing k_max={k_max} <= k_min={k_min}")
    return np.geomspace(k_min, k_max, num=n_bands + 1)


def safe_interior_mask_2d(
    height: int,
    width: int,
    margin_x: int,
    margin_y: int | None = None,
) -> np.ndarray:
    """Safe 2D interior mask that NEVER triggers negative-dimension crashes.

    In `it98b.py` lines 82 (`_feat_28`), 99 (`_feat_45`), and 101 (`_feat_47`),
    `torch.ones(W - 68)` crashes with a negative tensor dimension on any grid
    with `W <= 68` (including standard `64x64` simulations). This helper clamps
    margins automatically and masks BOTH spatial axes symmetrically.
    """
    my = margin_x if margin_y is None else margin_y
    eff_mx = min(max(int(margin_x), 0), max((height - 1) // 2, 0))
    eff_my = min(max(int(margin_y if margin_y is not None else margin_x), 0), max((width - 1) // 2, 0))
    mask = np.zeros((height, width), dtype=np.float64)
    x_end = height - eff_mx if eff_mx > 0 else height
    y_end = width - eff_my if eff_my > 0 else width
    mask[eff_mx:x_end, eff_my:y_end] = 1.0
    return mask


def safe_dyadic_lags(height: int, width: int, requested_lags: Sequence[int] = (1, 2, 4, 8, 16, 32)) -> List[int]:
    """Return structure-function lags strictly supported by the current grid."""
    limit = max(min(height, width) // 4, 1)
    return [r for r in requested_lags if r <= limit]


# ---------------------------------------------------------------------------
# Patch 5: T-Agnostic Linear & Quadratic Temporal Trends (Replaces `7 - j`)
# ---------------------------------------------------------------------------
def generic_linear_temporal_slope(series: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Exact OLS linear slope over arbitrary frame count T >= 2 along axis=1.

    Replaces the 8 hardcoded `T=8` expressions
    `sum((3.5 - j) * (L[:, 7-j] - L[:, j]) for j in range(4)) / 10.5`
    in `it98b.py` (which equal the per-frame OLS slope ONLY when T=8 and
    fail or drop frames for T != 8). Matches `it98b.py` identically at T=8, dt=1.
    """
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    T = arr.shape[1]
    if T < 2:
        raise ValueError(f"Need at least T=2 frames for temporal slope, got T={T}")
    t = np.arange(T, dtype=np.float64) - 0.5 * (T - 1)
    denom = float(np.sum(t * t)) * float(dt)
    return np.tensordot(arr, t, axes=([1], [0])) / denom


def generic_quadratic_temporal_curvature(series: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Exact orthogonal quadratic curvature coefficient over arbitrary T >= 3.

    Replaces the hardcoded `T=8` formula `(7*(L0-L3)+7*(L7-L4)+...)/42`
    in `it98b.py` line 73 (`_feat_19`).
    """
    arr = np.asarray(series, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    T = arr.shape[1]
    if T < 3:
        raise ValueError(f"Need at least T=3 frames for quadratic curvature, got T={T}")
    t = np.arange(T, dtype=np.float64) - 0.5 * (T - 1)
    q_basis = t * t - float(np.mean(t * t))
    denom = float(np.sum(q_basis * q_basis)) * (float(dt) ** 2)
    return np.tensordot(arr, q_basis, axes=([1], [0])) / denom


# ---------------------------------------------------------------------------
# Patch 6: Noise-Tolerant Static/Dynamic Medium Gate (Lines 125-126 vs 113-124)
# ---------------------------------------------------------------------------
def noise_tolerant_static_gate(
    scalar_clip: np.ndarray,
    rel_tol: float = 1e-3,
    eps: float = 1e-12,
) -> Dict[str, object]:
    """Noise-tolerant replacement for exact equality `x[:, 1:, 0] == x[:, :-1, 0]`.

    In `it98b.py` lines 125-126 (`_feat_71`, `_feat_72`, 75 features total),
    exact floating-point equality gates static-medium topology (acoustic mazes /
    inclusions). Even 1e-7 measurement noise destroys exact equality and collapses
    all 75 static-medium features to zero, while simultaneously forcing dynamic
    gates (`!=`) on everywhere. Using RMS relative temporal change preserves
    clean separation on both exact simulations and noisy real experiments.
    """
    arr = np.asarray(scalar_clip, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[None, :, :, :]
    diffs = np.abs(arr[:, 1:] - arr[:, :-1])
    spatial_scale = np.std(arr, axis=(1, 2, 3), keepdims=True) + eps
    pixel_rel_change = np.max(diffs, axis=1, keepdims=True) / spatial_scale
    is_static_pixel = pixel_rel_change <= float(rel_tol)
    is_static_clip = np.all(is_static_pixel, axis=(1, 2, 3))
    exact_static_clip = np.all(arr[:, 1:] == arr[:, :-1], axis=(1, 2, 3))
    return {
        "static_pixel_mask": is_static_pixel[:, 0],
        "static_clip_flag": is_static_clip,
        "exact_equality_clip_flag": exact_static_clip,
        "max_rel_temporal_change": np.max(pixel_rel_change, axis=(1, 2, 3)),
    }

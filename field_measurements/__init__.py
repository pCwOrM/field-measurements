"""Plug-and-play entry points for readable physical field measurements."""
from __future__ import annotations
import numpy as np

from physics_extension.families_74_77 import (
    compute_families_74_77_numpy,
    compute_families_74_77_single,
)
from ast_proof_gate.ast_proof_gate import audit_python_source_ast

__all__ = [
    "compute_families_74_77_single",
    "compute_families_74_77_numpy",
    "extract_gain_invariant_microscopy",
    "audit_python_source_ast",
]

RELATIVE_THRESHOLDS = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def extract_gain_invariant_microscopy(
    field: np.ndarray,
    eps: float = 1e-12,
    subtract_bg: bool = False,
) -> np.ndarray:
    """Compute the 65-number weight-free, common-gain-invariant microscopy descriptor.

    Parameters
    ----------
    field : np.ndarray
        Multi-channel 2D fluorescence field with shape ``(C, H, W)`` (5 channels -> 65 numbers).
    eps : float, optional
        Numerical stability floor added to channel RMS.
    subtract_bg : bool, optional
        If True, subtract the per-channel 1st-percentile dark pedestal (clamped at 0)
        before RMS normalization, eliminating camera dark-current offset bias.
    """
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) array, got shape {arr.shape}")
    if subtract_bg:
        bg = np.percentile(arr, 1.0, axis=(1, 2), keepdims=True)
        arr = np.maximum(arr - bg, 0.0)
    c_count = arr.shape[0]
    rms = np.sqrt(np.mean(arr ** 2, axis=(1, 2))) + eps
    feats = []
    for c in range(c_count):
        normed = np.abs(arr[c]) / rms[c]
        for thr in RELATIVE_THRESHOLDS:
            feats.append(float(np.mean(normed > thr)))
    log_rms = np.log(rms)
    log_rel = log_rms - np.mean(log_rms)
    feats.extend(float(x) for x in log_rel)
    return np.asarray(feats, dtype=np.float64)

#!/usr/bin/env python3
"""
run_the_well_later_ablation.py
==============================
Rayleigh-Benard Later-Program Calibration Ablation:
8-Way Controlled Ablation on Real `The Well` Rayleigh-Benard Convection
(`polymathic-ai/rayleigh_benard`, 21 HDF5 regimes spanning Ra in {1e6, 1e8, 1e10}
x Pr in {0.1, 0.2, 0.5, 1, 2, 5, 10}; 63 independent trajectories: 42 train / 21 unseen test).

Directly compares evolutionary noise-augmented search (`it111b`, `it121a`, `it125a`)
against our analytical cross-temporal `Lag-1` conservation-budget & Fourier Zernike
noise shield (`Family 74-77`, 24 outputs) AND their combined synergy (`it98b + F74-77`,
`it111b + F74-77`, `it125a + F74-77`) at 0%, 5%, and 10% channel-RMS Gaussian noise
under BOTH protocols:
  (A) Zero-shot clean-trained transfer (`0%` train -> `0%`, `5%`, `10%` unseen test)
  (B) Noise-matched ridge readout (`5%` train -> `5%` test; `10%` train -> `10%` test)

Also quantifies structural evolution forensics (output dimension K, family count,
source size, CPU ms/clip latency, and whether Gaussian spectral smoothing `gk`
evolved during noisy search).
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import os
import pathlib
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
FIG_DIR = THIS_DIR / "figures"
LATER_DIR = THIS_DIR / "later_programs"

PHYS_EXT_DIR = REPO_ROOT / "physics_extension"
if str(PHYS_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(PHYS_EXT_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from families_74_77 import compute_families_74_77_single
from run_the_well_noise_eval import (
    DEFAULT_CACHE,
    _add_channel_rms_noise,
    _eval_metrics,
    _fit_nested_ridge,
    _predict_ridge,
    load_or_stream_the_well_rb,
)


def _load_strategy_from_file(py_path: pathlib.Path, mod_name: str):
    import torch

    spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.BestStrategy()
    model.eval()
    return model, torch


def _inspect_program_forensics(py_path: pathlib.Path) -> Dict[str, Any]:
    txt = py_path.read_text(encoding="utf-8")
    feat_ids = re.findall(r"^\s*_feat_(\d+)\s*=", txt, flags=re.MULTILINE)
    has_gk = bool(re.search(r"\bgk\s*=\s*torch\.exp\(", txt))
    gk_match = re.search(r"gk\s*=\s*torch\.exp\(([-\d\.]+)\s*\*", txt)
    gk_coeff = float(gk_match.group(1)) if gk_match else None
    has_box16 = "range(16)" in txt
    has_lag1 = "x[:, 1:" in txt and "x[:, :-1" in txt
    return {
        "source_bytes": int(py_path.stat().st_size),
        "n_families": len(set(feat_ids)),
        "has_gaussian_spectral_prefilter_gk": has_gk,
        "gk_exponent_coeff": gk_coeff,
        "has_16px_box_filter": has_box16,
        "has_temporal_diffs": has_lag1,
    }


_WORKER_MODEL = None
_WORKER_TORCH = None


def _init_program_worker(py_path_str: str, mod_name: str) -> None:
    global _WORKER_MODEL, _WORKER_TORCH
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    spec = importlib.util.spec_from_file_location(mod_name, py_path_str)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _WORKER_MODEL = mod.BestStrategy().eval()
    _WORKER_TORCH = torch


def _eval_single_clip_worker(args: Tuple[np.ndarray, float, float, float]) -> np.ndarray:
    clip4, dx_i, dy_i, dt_i = args
    T, _, H, W = clip4.shape
    x12 = np.zeros((1, T, 12, H, W), dtype=np.float32)
    x12[0, :, 0:4] = clip4
    with _WORKER_TORCH.no_grad():
        out_m = _WORKER_MODEL({
            "x": _WORKER_TORCH.from_numpy(x12),
            "dx": _WORKER_TORCH.tensor([float(dy_i)], dtype=_WORKER_TORCH.float32),
            "dy": _WORKER_TORCH.tensor([float(dx_i)], dtype=_WORKER_TORCH.float32),
            "dt": _WORKER_TORCH.tensor([float(dt_i)], dtype=_WORKER_TORCH.float32),
        })
        if isinstance(out_m, dict):
            out_m = out_m.get("features", next(iter(out_m.values())))
        z = out_m.detach().cpu().numpy().reshape(-1)
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def _extract_program_features_mp(
    clips4: np.ndarray,
    dx_arr: np.ndarray,
    dy_arr: np.ndarray,
    dt_arr: np.ndarray,
    py_path: pathlib.Path,
    mod_name: str,
    n_workers: int,
) -> Tuple[np.ndarray, float]:
    """Run BestStrategy across all clips using isolated single-thread worker processes (B=1)."""
    N = clips4.shape[0]
    tasks = [(clips4[i], float(dx_arr[i]), float(dy_arr[i]), float(dt_arr[i])) for i in range(N)]
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_program_worker,
        initargs=(str(py_path), mod_name),
    ) as ex:
        rows = list(ex.map(_eval_single_clip_worker, tasks, chunksize=2))
    wall_ms = (time.perf_counter() - t0) * 1000.0 / max(1, N)
    return np.vstack(rows).astype(np.float64), float(wall_ms)


def _extract_fam74_77(
    clips4: np.ndarray,
    dx_arr: np.ndarray,
    dy_arr: np.ndarray,
    dt_arr: np.ndarray,
) -> Tuple[np.ndarray, float]:
    N, T, _, H, W = clips4.shape
    rows: List[np.ndarray] = []
    t0 = time.perf_counter()
    for i in range(N):
        x12 = np.zeros((T, 12, H, W), dtype=np.float32)
        x12[:, 0:4] = clips4[i]
        # clips4 has axis -2 = vertical wall-bounded y (dy) and axis -1 = horizontal periodic x (dx).
        # `compute_families_74_77_single` uses native (x, y) order: axis -2 = x (dx, periodic), axis -1 = y (dy, wall-bounded).
        x12_xy = np.swapaxes(x12, -2, -1)
        f_ext = compute_families_74_77_single(
            x12_xy, dx=float(dx_arr[i]), dy=float(dy_arr[i]), dt=float(dt_arr[i])
        )
        rows.append(np.nan_to_num(f_ext, nan=0.0, posinf=0.0, neginf=0.0))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, N)
    return np.vstack(rows).astype(np.float64), float(elapsed_ms)


def _benchmark_single_thread_cpu_ms(
    clips4: np.ndarray,
    dx_arr: np.ndarray,
    dy_arr: np.ndarray,
    dt_arr: np.ndarray,
    prog_paths: Dict[str, pathlib.Path],
    n_bench: int = 6,
) -> Dict[str, float]:
    """Measure strictly identical single-threaded CPU latency (ms/clip) across all extractors."""
    import torch

    torch.set_num_threads(1)
    n_use = min(n_bench, clips4.shape[0])
    out: Dict[str, float] = {}

    for name, path in prog_paths.items():
        spec = importlib.util.spec_from_file_location(f"st_bench_{name}", str(path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.BestStrategy().eval()
        # 1 warm-up clip
        x_w = np.zeros((1, clips4.shape[1], 12, clips4.shape[3], clips4.shape[4]), dtype=np.float32)
        x_w[0, :, 0:4] = clips4[0]
        with torch.no_grad():
            _ = model({
                "x": torch.from_numpy(x_w),
                "dx": torch.tensor([float(dy_arr[0])], dtype=torch.float32),
                "dy": torch.tensor([float(dx_arr[0])], dtype=torch.float32),
                "dt": torch.tensor([float(dt_arr[0])], dtype=torch.float32),
            })
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(n_use):
                x12 = np.zeros((1, clips4.shape[1], 12, clips4.shape[3], clips4.shape[4]), dtype=np.float32)
                x12[0, :, 0:4] = clips4[i]
                _ = model({
                    "x": torch.from_numpy(x12),
                    "dx": torch.tensor([float(dy_arr[i])], dtype=torch.float32),
                    "dy": torch.tensor([float(dx_arr[i])], dtype=torch.float32),
                    "dt": torch.tensor([float(dt_arr[i])], dtype=torch.float32),
                })
        out[name] = round((time.perf_counter() - t0) * 1000.0 / n_use, 2)

    # Warm-up + identical single-thread timing for fam74_77
    x0 = np.zeros((clips4.shape[1], 12, clips4.shape[3], clips4.shape[4]), dtype=np.float32)
    x0[:, 0:4] = clips4[0]
    _ = compute_families_74_77_single(np.swapaxes(x0, -2, -1), dx=float(dx_arr[0]), dy=float(dy_arr[0]), dt=float(dt_arr[0]))
    t0 = time.perf_counter()
    for i in range(n_use):
        x12 = np.zeros((clips4.shape[1], 12, clips4.shape[3], clips4.shape[4]), dtype=np.float32)
        x12[:, 0:4] = clips4[i]
        _ = compute_families_74_77_single(np.swapaxes(x12, -2, -1), dx=float(dx_arr[i]), dy=float(dy_arr[i]), dt=float(dt_arr[i]))
    out["fam74_77"] = round((time.perf_counter() - t0) * 1000.0 / n_use, 2)
    return out


def _plot_ablation_figure(report: Dict[str, Any], out_png: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Zero-shot log10(Ra) MAE across 0%, 5%, 10% noise
    ax = axes[0]
    noise_x = [0, 5, 10]
    series_spec = [
        ("it98b", "it98b (K=1,102, clean)", "#d62728", "--", "o"),
        ("it111b", "it111b (K=1,435, clean+poly)", "#ff7f0e", "--", "s"),
        ("it121a", "it121a (K=1,339, PIV-aug)", "#9467bd", "-.", "^"),
        ("it125a", "it125a (K=1,266, PIV-aug+gk)", "#8c564b", "-.", "D"),
        ("fam74_77", "Family 74-77 alone (K=24)", "#00897b", "-", "P"),
        ("it98b_plus_f74_77", "it98b + Fam 74-77 (K=1,126)", "#1f77b4", "-", "o"),
        ("it125a_plus_f74_77", "it125a + Fam 74-77 (K=1,290)", "#111111", "-", "*"),
    ]
    zs_ra = report["protocol_A_zeroshot_clean_trained"]["log10_Ra"]
    for key, label, color, ls, mk in series_spec:
        ys = [zs_ra[key][f"noise_{nl}pct"]["log10_mae"] for nl in noise_x]
        ax.plot(noise_x, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=6.5)
    ax.set_title("A. Zero-Shot log10(Ra) MAE vs. Sensor Noise\n(Train 0% -> Unseen Test 0%, 5%, 10%)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Channel-RMS White Noise (%)")
    ax.set_ylabel("Held-Out log10(Ra) MAE (lower is better)")
    ax.set_xticks(noise_x)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Zero-shot log10(Pr) MAE across 0%, 5%, 10% noise
    ax = axes[1]
    zs_pr = report["protocol_A_zeroshot_clean_trained"]["log10_Pr"]
    for key, label, color, ls, mk in series_spec:
        ys = [zs_pr[key][f"noise_{nl}pct"]["log10_mae"] for nl in noise_x]
        ax.plot(noise_x, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=6.5)
    ax.set_title("B. Zero-Shot log10(Pr) MAE vs. Sensor Noise\n(Train 0% -> Unseen Test 0%, 5%, 10%)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Channel-RMS White Noise (%)")
    ax.set_ylabel("Held-Out log10(Pr) MAE (lower is better)")
    ax.set_xticks(noise_x)

    # Panel C: Grouped bar chart of 10% Noise Matched & Zero-Shot R^2 for log10(Ra) & log10(Pr)
    ax = axes[2]
    bar_keys = [
        ("it98b", "it98b\n(1,102)"),
        ("it111b", "it111b\n(1,435)"),
        ("it121a", "it121a\n(1,339)"),
        ("it125a", "it125a\n(1,266)"),
        ("fam74_77", "F74-77\n(24)"),
        ("it98b_plus_f74_77", "it98b+\nF74-77"),
        ("it125a_plus_f74_77", "it125a+\nF74-77"),
    ]
    m_ra = report["protocol_B_noise_matched"]["log10_Ra"]
    m_pr = report["protocol_B_noise_matched"]["log10_Pr"]
    x = np.arange(len(bar_keys))
    w = 0.26
    zs_ra_r2 = [max(-0.2, zs_ra[k]["noise_10pct"]["r2"]) for k, _ in bar_keys]
    m_ra_r2 = [m_ra[k]["noise_10pct"]["r2"] for k, _ in bar_keys]
    m_pr_r2 = [m_pr[k]["noise_10pct"]["r2"] for k, _ in bar_keys]

    ax.bar(x - w, zs_ra_r2, width=w, color="#00897b", label="Zero-Shot Ra R^2 (10%)")
    ax.bar(x, m_ra_r2, width=w, color="#1f77b4", label="Matched Ra R^2 (10%)")
    ax.bar(x + w, m_pr_r2, width=w, color="#ff7f0e", label="Matched Pr R^2 (10%)")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_ylim(-0.25, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bar_keys], fontsize=8.0)
    ax.set_ylabel("Held-Out R^2 at 10% Noise (higher is better)")
    ax.set_title("C. 10% Noise Robustness: Evolution vs. Lag-1 Shield\n(Zero-Shot Ra & Noise-Matched Ra / Pr R^2)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Real The Well Rayleigh-Benard (21 HDF5 Regimes, 63 Trajectories): Evolutionary PIV-Augmentation (it111b/it121a/it125a) vs. Analytical Lag-1 Shield (Family 74-77)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_later_ablation() -> Dict[str, Any]:
    data = load_or_stream_the_well_rb(DEFAULT_CACHE)
    clips4 = data["clips4"]
    log_ra = np.log10(data["ra"])
    log_pr = np.log10(data["pr"])
    traj_idx = data["traj_idx"]
    dx, dy, dt = data["dx"], data["dy"], data["dt"]

    tr_mask = traj_idx < 2
    te_mask = traj_idx == 2

    prog_paths = {
        "it98b": REPO_ROOT / "unified_formula_wm" / "program_patched.py",
        "it111b": LATER_DIR / "it111b.py",
        "it121a": LATER_DIR / "it121a.py",
        "it125a": LATER_DIR / "it125a.py",
    }

    forensics: Dict[str, Dict[str, Any]] = {}
    for name, path in prog_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing program file: {path}")
        forensics[name] = _inspect_program_forensics(path)

    n_workers = min(8, max(2, os.cpu_count() or 4))
    print(f"Using {n_workers} single-thread PyTorch worker processes (CPU cores={os.cpu_count()})", flush=True)

    # Pre-generate exact same noisy clips across all 8 configs (identical seeds as run_the_well_noise_eval.py!)
    noisy_clips = {
        nl: _add_channel_rms_noise(clips4, noise_pct=float(nl), seed=202600 + nl)
        for nl in (0, 5, 10)
    }

    raw_feats: Dict[int, Dict[str, np.ndarray]] = {0: {}, 5: {}, 10: {}}
    latencies_ms: Dict[str, List[float]] = {k: [] for k in list(prog_paths.keys()) + ["fam74_77"]}

    # Run each program once across all 3 noise levels inside one worker pool (avoids re-spawning 12 pools!)
    for name, path in prog_paths.items():
        t_prog = time.perf_counter()
        print(f"=== Extracting {name} across 0%, 5%, 10% noise ({3 * clips4.shape[0]} clips) ===", flush=True)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_program_worker,
            initargs=(str(path), f"later_prog_{name}"),
        ) as ex:
            for nl in (0, 5, 10):
                t0 = time.perf_counter()
                c_nl = noisy_clips[nl]
                tasks = [(c_nl[i], float(dx[i]), float(dy[i]), float(dt[i])) for i in range(c_nl.shape[0])]
                rows = list(ex.map(_eval_single_clip_worker, tasks, chunksize=2))
                F_mat = np.vstack(rows).astype(np.float64)
                ms = (time.perf_counter() - t0) * 1000.0 / c_nl.shape[0]
                raw_feats[nl][name] = F_mat
                latencies_ms[name].append(ms)
                print(f"  {name:8s} @ {nl:2d}% noise: shape={F_mat.shape} | {ms:.1f} ms/clip wall", flush=True)
        print(f"  -> {name} all 3 noise levels done in {time.perf_counter()-t_prog:.1f}s", flush=True)

    for nl in (0, 5, 10):
        F_ext, ms_ext = _extract_fam74_77(noisy_clips[nl], dx, dy, dt)
        raw_feats[nl]["fam74_77"] = F_ext
        latencies_ms["fam74_77"].append(ms_ext)
        print(f"  fam74_77 @ {nl:2d}% noise: shape={F_ext.shape} | {ms_ext:.1f} ms/clip", flush=True)

    # Assemble all 9 configurations (including the 20-output strictly lag-1 unbiased core excluding 4 same-frame/SNR channels)
    unbiased20_idx = [i for i in range(24) if i not in (0, 4, 6, 10)]
    configs: Dict[str, Dict[int, np.ndarray]] = {}
    for nl in (0, 5, 10):
        for base in ("it98b", "it111b", "it121a", "it125a", "fam74_77"):
            configs.setdefault(base, {})[nl] = raw_feats[nl][base]
        configs.setdefault("fam74_77_unbiased20", {})[nl] = raw_feats[nl]["fam74_77"][:, unbiased20_idx]
        configs.setdefault("it98b_plus_f74_77", {})[nl] = np.hstack([raw_feats[nl]["it98b"], raw_feats[nl]["fam74_77"]])
        configs.setdefault("it111b_plus_f74_77", {})[nl] = np.hstack([raw_feats[nl]["it111b"], raw_feats[nl]["fam74_77"]])
        configs.setdefault("it125a_plus_f74_77", {})[nl] = np.hstack([raw_feats[nl]["it125a"], raw_feats[nl]["fam74_77"]])

    config_order = [
        "it98b",
        "it111b",
        "it121a",
        "it125a",
        "fam74_77",
        "it98b_plus_f74_77",
        "it111b_plus_f74_77",
        "it125a_plus_f74_77",
        "fam74_77_unbiased20",
    ]
    targets = {"log10_Ra": log_ra, "log10_Pr": log_pr}

    zeroshot: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    matched: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for tname, y in targets.items():
        zeroshot[tname] = {}
        matched[tname] = {}
        for cfg in config_order:
            w0, mu0, sd0, ymu0, _ = _fit_nested_ridge(configs[cfg][0][tr_mask], y[tr_mask])
            zeroshot[tname][cfg] = {}
            matched[tname][cfg] = {}
            for nl in (0, 5, 10):
                p_zs = _predict_ridge(configs[cfg][nl][te_mask], w0, mu0, sd0, ymu0)
                zeroshot[tname][cfg][f"noise_{nl}pct"] = _eval_metrics(y[te_mask], p_zs)
                if nl == 0:
                    matched[tname][cfg]["noise_0pct"] = zeroshot[tname][cfg]["noise_0pct"]
                else:
                    wn, mun, sdn, ymun, _ = _fit_nested_ridge(configs[cfg][nl][tr_mask], y[tr_mask])
                    p_m = _predict_ridge(configs[cfg][nl][te_mask], wn, mun, sdn, ymun)
                    matched[tname][cfg][f"noise_{nl}pct"] = _eval_metrics(y[te_mask], p_m)

    st_latencies_ms = _benchmark_single_thread_cpu_ms(clips4, dx, dy, dt, prog_paths, n_bench=6)
    print(f"=== Identical single-thread CPU ms/clip (n=6): {st_latencies_ms} ===", flush=True)

    # Enrich forensics with exact verified output dimension & identical single-thread CPU latency
    program_summary: Dict[str, Dict[str, Any]] = {}
    for cfg in config_order:
        k_dim = int(configs[cfg][0].shape[1])
        if cfg in forensics:
            info = dict(forensics[cfg])
            info["n_outputs_K"] = k_dim
            info["mean_cpu_ms_per_clip"] = st_latencies_ms[cfg]
            info["mp_wall_ms_per_clip"] = round(float(np.mean(latencies_ms[cfg])), 2)
        elif cfg == "fam74_77":
            info = {
                "n_families": 4,
                "n_outputs_K": k_dim,
                "mean_cpu_ms_per_clip": st_latencies_ms["fam74_77"],
                "mp_wall_ms_per_clip": round(float(np.mean(latencies_ms["fam74_77"])), 2),
                "has_gaussian_spectral_prefilter_gk": False,
                "has_analytical_lag1_shield": True,
            }
        elif cfg == "fam74_77_unbiased20":
            info = {
                "n_families": 4,
                "n_outputs_K": k_dim,
                "excluded_same_frame_diagnostics": [0, 4, 6, 10],
                "mean_cpu_ms_per_clip": st_latencies_ms["fam74_77"],
                "has_gaussian_spectral_prefilter_gk": False,
                "has_analytical_lag1_shield": True,
            }
        else:
            base = cfg.split("_plus_")[0]
            info = {
                "n_families": forensics[base]["n_families"] + 4,
                "n_outputs_K": k_dim,
                "mean_cpu_ms_per_clip": round(
                    float(st_latencies_ms[base] + st_latencies_ms["fam74_77"]), 2
                ),
                "mp_wall_ms_per_clip": round(
                    float(np.mean(latencies_ms[base]) + np.mean(latencies_ms["fam74_77"])), 2
                ),
                "has_gaussian_spectral_prefilter_gk": forensics[base]["has_gaussian_spectral_prefilter_gk"],
                "has_analytical_lag1_shield": True,
            }
        program_summary[cfg] = info

    # Key headline comparisons
    ra_zs10_it98b = zeroshot["log10_Ra"]["it98b"]["noise_10pct"]["log10_mae"]
    ra_zs10_it125a = zeroshot["log10_Ra"]["it125a"]["noise_10pct"]["log10_mae"]
    ra_zs10_u20 = zeroshot["log10_Ra"]["fam74_77_unbiased20"]["noise_10pct"]["log10_mae"]

    pr_zs10_it98b = zeroshot["log10_Pr"]["it98b"]["noise_10pct"]["log10_mae"]
    pr_zs10_it125a = zeroshot["log10_Pr"]["it125a"]["noise_10pct"]["log10_mae"]
    pr_zs10_f74 = zeroshot["log10_Pr"]["fam74_77"]["noise_10pct"]["log10_mae"]
    pr_zs10_u20 = zeroshot["log10_Pr"]["fam74_77_unbiased20"]["noise_10pct"]["log10_mae"]

    report: Dict[str, Any] = {
        "benchmark": "Real The Well Rayleigh-Benard 8-Way Evolutionary vs. Analytical Shield Ablation",
        "dataset": "polymathic-ai/rayleigh_benard (valid split, 21 HDF5 regimes x 3 trajectories = 63 real clips)",
        "split": {"n_train_trajectories": int(tr_mask.sum()), "n_test_trajectories": int(te_mask.sum())},
        "program_summary": program_summary,
        "protocol_A_zeroshot_clean_trained": zeroshot,
        "protocol_B_noise_matched": matched,
        "headline_ratios_10pct_zeroshot": {
            "ra_mae_it98b_over_fam74_77_unbiased20": round(ra_zs10_it98b / max(1e-9, ra_zs10_u20), 2),
            "ra_mae_it125a_over_fam74_77_unbiased20": round(ra_zs10_it125a / max(1e-9, ra_zs10_u20), 2),
            "pr_mae_it98b_over_fam74_77_unbiased20": round(pr_zs10_it98b / max(1e-9, pr_zs10_u20), 2),
            "pr_mae_it125a_over_fam74_77_unbiased20": round(pr_zs10_it125a / max(1e-9, pr_zs10_u20), 2),
            "pr_mae_it125a_over_fam74_77_all24": round(pr_zs10_it125a / max(1e-9, pr_zs10_f74), 2),
        },
        "upstream_realpdebench_note": {
            "source": "Kamer Ali Yuksel physwm_later_programs/README.md (Table 24 / search monitor)",
            "active_fluid_qu_noise_error": {"it98b": 0.108, "it111b": 0.105, "it121a": 0.084, "it125a": 0.067, "JEPA_Qu": 0.079, "DISCO_Qu": 0.057},
            "realpdebench_forced_cyl_freq_error": {"it98b": 0.065, "it111b": 0.062, "it121a": 0.076, "it125a": 0.085},
            "realpdebench_free_cyl_mass_ratio_error": {"it98b": 0.564, "it111b": 0.592, "it121a": 0.899, "it125a": 0.714},
            "realpdebench_foil_aoa_error": {"it98b": 0.024, "it111b": 0.023, "it121a": 0.031, "it125a": 0.029},
        },
    }

    out_json = THIS_DIR / "the_well_later_programs_ablation.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    out_png = FIG_DIR / "fig8_the_well_evolution_vs_analytical_shield.png"
    _plot_ablation_figure(report, out_png)
    # Also copy into flagship figures directory so Nature manuscript can include it directly
    flagship_fig = REPO_ROOT / "manuscript_unified_flagship" / "figures" / "fig8_the_well_evolution_vs_analytical_shield.png"
    if flagship_fig.parent.is_dir():
        flagship_fig.write_bytes(out_png.read_bytes())

    print("\n=== SAVED ===", flush=True)
    print("  JSON:", out_json)
    print("  FIG: ", out_png)
    print("\n=== SUMMARY TABLE (Protocol A: Zero-Shot Clean -> 0% / 5% / 10% | Protocol B: 10% Matched) ===")
    hdr = f"{'Config':20s} {'K':>5s} {'gk':>5s} | {'Ra0%':>6s} {'Ra5%':>6s} {'Ra10%':>6s} {'Ra10m':>6s} {'R2_10m':>7s} | {'Pr0%':>6s} {'Pr5%':>6s} {'Pr10%':>6s} {'Pr10m':>6s} {'R2_10m':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for cfg in config_order:
        k = program_summary[cfg]["n_outputs_K"]
        gk = "YES" if program_summary[cfg].get("has_gaussian_spectral_prefilter_gk") else "no"
        r0 = zeroshot["log10_Ra"][cfg]["noise_0pct"]["log10_mae"]
        r5 = zeroshot["log10_Ra"][cfg]["noise_5pct"]["log10_mae"]
        r10 = zeroshot["log10_Ra"][cfg]["noise_10pct"]["log10_mae"]
        r10m = matched["log10_Ra"][cfg]["noise_10pct"]["log10_mae"]
        r10m_r2 = matched["log10_Ra"][cfg]["noise_10pct"]["r2"]
        p0 = zeroshot["log10_Pr"][cfg]["noise_0pct"]["log10_mae"]
        p5 = zeroshot["log10_Pr"][cfg]["noise_5pct"]["log10_mae"]
        p10 = zeroshot["log10_Pr"][cfg]["noise_10pct"]["log10_mae"]
        p10m = matched["log10_Pr"][cfg]["noise_10pct"]["log10_mae"]
        p10m_r2 = matched["log10_Pr"][cfg]["noise_10pct"]["r2"]
        print(f"{cfg:20s} {k:5d} {gk:>5s} | {r0:6.4f} {r5:6.4f} {r10:6.4f} {r10m:6.4f} {r10m_r2:7.4f} | {p0:6.4f} {p5:6.4f} {p10:6.4f} {p10m:6.4f} {p10m_r2:7.4f}")

    return report


if __name__ == "__main__":
    run_later_ablation()

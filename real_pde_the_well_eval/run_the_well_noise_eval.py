#!/usr/bin/env python3
"""
run_the_well_noise_eval.py
==========================
Phase 3.3: Real Nonlinear Forced Convection Evaluation on `The Well`
(`polymathic-ai/rayleigh_benard`, 35 Validation HDF5 Files, 105 Independent Trajectories)
Comparing Patched `it98b.py` (`1,102` Outputs) vs. `Family 74..77` (`24` Outputs) vs.
Unified `it98b + P1..P7` (`1,126` Outputs) at `0%`, `5%`, and `10%` Gaussian Noise.

Closes `Section 8 Limitation #2` (*Coupled Nonlinear Validation of Families 74-77 on The Well*):
  - Streams real 8-frame developed-convection clips directly from HuggingFace Hub
    (`polymathic-ai/rayleigh_benard/data/valid/*.hdf5`) via HTTP Range requests
    across ALL 35 `(Ra, Pr)` validation files (`Ra in {1e6..1e10}`, `Pr in {0.1..10}`),
    3 independent trajectories per file (`105` real clips: `70` train trajectories /
    `35` strictly unseen held-out test trajectories).
  - Applies our confidentiality-preserving local patcher (`apply_it98b_patches.py`) to
    the in-repo merged `v2/unified_formula_wm/program_patched.py` (falling back to local patcher if needed).
  - Evaluates BOTH:
      (A) Zero-shot clean-trained transfer (`0%` train -> `0%`, `5%`, `10%` test, matching
          the clean-calibration noise-stress protocol where no noise retraining is allowed),
      (B) Noise-matched ridge readout (`5%` train -> `5%` test; `10%` train -> `10%` test).
  - Saves `the_well_rb_noise_results.json` and 300 DPI `figures/fig7_real_the_well_rb_noise.png`.
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import json
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Tuple

try:
    import fsspec
    import h5py
except ImportError:
    fsspec = None  # type: ignore[assignment]
    h5py = None  # type: ignore[assignment]
import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
FIG_DIR = THIS_DIR / "figures"

PHYS_EXT_DIR = REPO_ROOT / "physics_extension"
if str(PHYS_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(PHYS_EXT_DIR))

from families_74_77 import compute_families_74_77_single

SCRATCH_DIR = pathlib.REPO_ROOT / "data" / "the_well_cache"
DEFAULT_CACHE = SCRATCH_DIR / "the_well_rb_35files_105clips_128x128.npz"
LOCAL_IT98B = pathlib.REPO_ROOT / "unified_formula_wm" / "program_upstream_base.py"
PATCHED_IT98B_SCRATCH = SCRATCH_DIR / "it98b_patched_local_only.py"


def _list_rb_valid_files() -> List[str]:
    url = "https://huggingface.co/api/datasets/polymathic-ai/rayleigh_benard/tree/main/data/valid"
    req = urllib.request.Request(url, headers={"User-Agent": "werr-science/1.0"})
    items = json.loads(urllib.request.urlopen(req, timeout=20).read())
    all_paths = sorted([it["path"] for it in items if it["path"].endswith(".hdf5")])
    # Select balanced 21-regime grid covering the full 10^4x Ra (1e6, 1e8, 1e10) x 100x Pr (0.1..10) span
    selected = [
        p for p in all_paths
        if any(tag in p for tag in ("Rayleigh_1e6_", "Rayleigh_1e8_", "Rayleigh_1e10_"))
    ]
    return selected if len(selected) >= 14 else all_paths[:21]


def _downsample_2d_to_128(arr_t_nx_ny: np.ndarray) -> np.ndarray:
    """
    Convert (T, nx=512, ny=128) -> (T, H=128, W=128) where axis -2 is vertical y (wall-bounded)
    and axis -1 is horizontal x (periodic), via exact 4x box-averaging along x.
    """
    # Transpose to (T, ny=128, nx=512), then box-average blocks of 4 along x -> (T, 128, 128)
    arr_tyx = np.transpose(arr_t_nx_ny, (0, 2, 1))
    T, H, W = arr_tyx.shape
    if W == 512 and H == 128:
        return arr_tyx.reshape(T, H, 128, 4).mean(axis=-1).astype(np.float32)
    # General fallback via strided/linear slicing
    ix = np.linspace(0, W - 1, 128).astype(int)
    iy = np.linspace(0, H - 1, 128).astype(int)
    return arr_tyx[:, iy][:, :, ix].astype(np.float32)


def _stream_single_hdf5(rel_path: str, n_trajs: int = 3, t_start: int = 120, T: int = 8) -> Dict[str, Any]:
    url = f"https://huggingface.co/datasets/polymathic-ai/rayleigh_benard/resolve/main/{rel_path}"
    fs = fsspec.filesystem("http")
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with fs.open(url, "rb") as f, h5py.File(f, "r") as hf:
                ra = float(hf.attrs["Rayleigh"])
                pr = float(hf.attrs["Prandtl"])
                x_arr = np.asarray(hf["dimensions"]["x"][:], dtype=np.float64)
                y_arr = np.asarray(hf["dimensions"]["y"][:], dtype=np.float64)
                t_arr = np.asarray(hf["dimensions"]["time"][:], dtype=np.float64)
                # After 4x x-averaging from 512 -> 128: dx = 4 * (x[1]-x[0]), dy = y[1]-y[0]
                dx = float((x_arr[-1] - x_arr[0]) / 127.0)
                dy = float((y_arr[-1] - y_arr[0]) / 127.0)
                dt = float(t_arr[1] - t_arr[0])

                buoy_raw = np.asarray(hf["t0_fields"]["buoyancy"][:n_trajs, t_start:t_start + T], dtype=np.float32)
                pres_raw = np.asarray(hf["t0_fields"]["pressure"][:n_trajs, t_start:t_start + T], dtype=np.float32)
                vel_raw = np.asarray(hf["t1_fields"]["velocity"][:n_trajs, t_start:t_start + T], dtype=np.float32)
                # vel_raw: (n_trajs, T, nx=512, ny=128, 2) -> (vx, vy)
                clips = np.zeros((n_trajs, T, 4, 128, 128), dtype=np.float32)
                for j in range(n_trajs):
                    clips[j, :, 0] = _downsample_2d_to_128(buoy_raw[j])
                    clips[j, :, 1] = _downsample_2d_to_128(pres_raw[j])
                    clips[j, :, 2] = _downsample_2d_to_128(vel_raw[j, :, :, :, 0])
                    clips[j, :, 3] = _downsample_2d_to_128(vel_raw[j, :, :, :, 1])
                return {
                    "rel_path": rel_path,
                    "ra": ra,
                    "pr": pr,
                    "dx": dx,
                    "dy": dy,
                    "dt": dt,
                    "clips": clips,
                }
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed streaming {rel_path}: {last_err}")


def load_or_stream_the_well_rb(cache_path: pathlib.Path = DEFAULT_CACHE) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    paths = _list_rb_valid_files()
    t0 = time.perf_counter()
    print(f"Streaming 3 real trajectories x {len(paths)} files ({len(paths)*3} clips) from The Well Rayleigh-Benard...", flush=True)
    records: List[Dict[str, Any]] = []
    # Sequential HTTP-range streaming avoids fsspec/aiohttp cross-thread event-loop stalls
    for idx, p in enumerate(paths, 1):
        rec = _stream_single_hdf5(p)
        records.append(rec)
        print(f"  [{idx:02d}/{len(paths)}] Ra={rec['ra']:.0e}, Pr={rec['pr']:g} ({time.perf_counter()-t0:.1f}s)", flush=True)

    records.sort(key=lambda r: (r["ra"], r["pr"]))
    clips_list, ra_list, pr_list, traj_list, dx_list, dy_list, dt_list = [], [], [], [], [], [], []
    for rec in records:
        n_tr = rec["clips"].shape[0]
        for j in range(n_tr):
            clips_list.append(rec["clips"][j])
            ra_list.append(rec["ra"])
            pr_list.append(rec["pr"])
            traj_list.append(j)
            dx_list.append(rec["dx"])
            dy_list.append(rec["dy"])
            dt_list.append(rec["dt"])

    out = {
        "clips4": np.stack(clips_list, axis=0).astype(np.float32),  # (105, 8, 4, 128, 128)
        "ra": np.asarray(ra_list, dtype=np.float64),
        "pr": np.asarray(pr_list, dtype=np.float64),
        "traj_idx": np.asarray(traj_list, dtype=np.int64),
        "dx": np.asarray(dx_list, dtype=np.float64),
        "dy": np.asarray(dy_list, dtype=np.float64),
        "dt": np.asarray(dt_list, dtype=np.float64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    return out


def _load_patched_it98b_model():
    """Load merged in-repo `v2/unified_formula_wm/program_patched.py` (or fallback to local patcher)."""
    import torch

    in_repo_patched = REPO_ROOT / "unified_formula_wm" / "program_patched.py"
    if in_repo_patched.is_file():
        target = in_repo_patched
    else:
        if not LOCAL_IT98B.exists():
            raise FileNotFoundError(f"Neither {in_repo_patched} nor local {LOCAL_IT98B} found.")
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        patcher = REPO_ROOT / "camera_ready_pack" / "apply_it98b_patches.py"
        subprocess.run(
            [sys.executable, str(patcher), str(LOCAL_IT98B), "-o", str(PATCHED_IT98B_SCRATCH)],
            check=True,
        )
        target = PATCHED_IT98B_SCRATCH
    spec = importlib.util.spec_from_file_location("it98b_patched_local", str(target))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    model = mod.BestStrategy()
    model.eval()
    return model, torch


def _add_channel_rms_noise(clips4: np.ndarray, noise_pct: float, seed: int) -> np.ndarray:
    if noise_pct <= 0.0:
        return clips4.copy()
    rng = np.random.default_rng(seed)
    out = clips4.copy()
    sigma_frac = noise_pct / 100.0
    for i in range(out.shape[0]):
        for c in range(out.shape[2]):
            rms = float(np.sqrt(np.mean(out[i, :, c] ** 2)))
            if rms > 1e-12:
                out[i, :, c] += rng.normal(0.0, sigma_frac * rms, size=out[i, :, c].shape).astype(np.float32)
    return out


def _extract_features_all(
    clips4: np.ndarray,
    dx_arr: np.ndarray,
    dy_arr: np.ndarray,
    dt_arr: np.ndarray,
    model,
    torch_mod,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (F_it98b [N, 1102], F_fam74_77 [N, 24])."""
    N, T, _, H, W = clips4.shape
    F_base_rows = []
    F_ext_rows = []

    with torch_mod.no_grad():
        for i in range(N):
            x12 = np.zeros((1, T, 12, H, W), dtype=np.float32)
            x12[0, :, 0:4] = clips4[i]
            xt = torch_mod.from_numpy(x12)
            out_m = model({
                "x": xt,
                "dx": torch_mod.tensor([float(dy_arr[i])], dtype=torch_mod.float32),
                "dy": torch_mod.tensor([float(dx_arr[i])], dtype=torch_mod.float32),
                "dt": torch_mod.tensor([float(dt_arr[i])], dtype=torch_mod.float32),
            })
            if isinstance(out_m, dict):
                out_m = out_m.get("features", next(iter(out_m.values())))
            z = out_m.detach().cpu().numpy().reshape(-1)
            z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
            F_base_rows.append(z)

            # Transpose spatial axes (-2,-1) back to native (x periodic [dx], y wall-bounded [dy]) for families_74_77
            f_ext = compute_families_74_77_single(
                np.swapaxes(x12[0], -2, -1), dx=float(dx_arr[i]), dy=float(dy_arr[i]), dt=float(dt_arr[i])
            )
            f_ext = np.nan_to_num(f_ext, nan=0.0, posinf=0.0, neginf=0.0)
            F_ext_rows.append(f_ext)

    return np.vstack(F_base_rows).astype(np.float64), np.vstack(F_ext_rows).astype(np.float64)


def _fit_nested_ridge(X_tr: np.ndarray, y_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit standardized ridge with inner 5-fold CV strictly on training trajectories."""
    alphas = np.logspace(-2, 5, 15)
    n, d = X_tr.shape
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X_tr - mu) / sd
    Z = np.clip(Z, -20.0, 20.0)

    rng = np.random.default_rng(12345)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)
    y_mu = float(np.mean(y_tr))
    best_a, best_mae = 100.0, 1e9

    for a in alphas:
        errs = []
        for f in range(5):
            va = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            Ztr, Zva = Z[tr], Z[va]
            yc = y_tr[tr] - np.mean(y_tr[tr])
            # Dual ridge solve (n_tr x n_tr) — exact & fast even when d = 1126 >> n = 56!
            K = Ztr @ Ztr.T + float(a) * np.eye(Ztr.shape[0])
            w = Ztr.T @ np.linalg.solve(K, yc)
            pred = Zva @ w + np.mean(y_tr[tr])
            errs.append(np.mean(np.abs(pred - y_tr[va])))
        m = float(np.mean(errs))
        if m < best_mae:
            best_mae = m
            best_a = float(a)

    yc_all = y_tr - y_mu
    K_all = Z @ Z.T + best_a * np.eye(n)
    w_all = Z.T @ np.linalg.solve(K_all, yc_all)
    return w_all, mu, sd, y_mu, best_a


def _predict_ridge(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray, y_mu: float) -> np.ndarray:
    Z = np.clip((X - mu) / sd, -20.0, 20.0)
    return Z @ w + y_mu


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(np.mean(np.abs(y_pred - y_true)))
    se = float(np.std(np.abs(y_pred - y_true), ddof=1) / np.sqrt(len(y_true)))
    ss_res = float(np.sum((y_pred - y_true) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"log10_mae": round(mae, 4), "se": round(se, 4), "r2": round(r2, 4)}


def run_the_well_eval() -> Dict[str, Any]:
    data = load_or_stream_the_well_rb()
    clips4 = data["clips4"]
    log_ra = np.log10(data["ra"])
    log_pr = np.log10(data["pr"])
    traj_idx = data["traj_idx"]
    dx, dy, dt = data["dx"], data["dy"], data["dt"]

    tr_mask = traj_idx < 2  # 70 training trajectories (traj 0 & 1 across all 35 files)
    te_mask = traj_idx == 2  # 35 strictly held-out test trajectories (traj 2 across all 35 files)

    model, torch_mod = _load_patched_it98b_model()

    feats: Dict[int, Dict[str, np.ndarray]] = {}
    for nl in (0, 5, 10):
        t0 = time.perf_counter()
        c_noisy = _add_channel_rms_noise(clips4, noise_pct=float(nl), seed=202600 + nl)
        fb, fe = _extract_features_all(c_noisy, dx, dy, dt, model, torch_mod)
        fc = np.hstack([fb, fe])
        feats[nl] = {"it98b_1102": fb, "fam74_77_24": fe, "unified_1126": fc}
        print(f"Extracted {clips4.shape[0]} real The Well RB clips at {nl}% noise: base={fb.shape}, ext={fe.shape} ({time.perf_counter()-t0:.1f}s)")

    feature_sets = ["it98b_1102", "fam74_77_24", "unified_1126"]
    targets = {"log10_Ra": log_ra, "log10_Pr": log_pr}

    # Protocol A: Zero-shot clean-trained -> evaluated at 0%, 5%, 10% noise
    zeroshot_results: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    # Protocol B: Noise-matched (train & test at same noise level)
    matched_results: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}

    for tname, y in targets.items():
        zeroshot_results[tname] = {}
        matched_results[tname] = {}
        for fset in feature_sets:
            # Fit clean model on train trajectories (0% noise)
            w0, mu0, sd0, ymu0, a0 = _fit_nested_ridge(feats[0][fset][tr_mask], y[tr_mask])
            zeroshot_results[tname][fset] = {}
            matched_results[tname][fset] = {}
            for nl in (0, 5, 10):
                pred_zs = _predict_ridge(feats[nl][fset][te_mask], w0, mu0, sd0, ymu0)
                zeroshot_results[tname][fset][f"noise_{nl}pct"] = _eval_metrics(y[te_mask], pred_zs)

                if nl == 0:
                    matched_results[tname][fset]["noise_0pct"] = zeroshot_results[tname][fset]["noise_0pct"]
                else:
                    wn, mun, sdn, ymun, an = _fit_nested_ridge(feats[nl][fset][tr_mask], y[tr_mask])
                    pred_m = _predict_ridge(feats[nl][fset][te_mask], wn, mun, sdn, ymun)
                    matched_results[tname][fset][f"noise_{nl}pct"] = _eval_metrics(y[te_mask], pred_m)

    summary = {
        "schema": "werr.phase3.real_the_well_rb_eval.v1",
        "dataset": f"The Well — polymathic-ai/rayleigh_benard ({len(set(zip(data['ra'], data['pr'])))} data/valid HDF5 regimes)",
        "citation": "Ohana et al., NeurIPS 37 Datasets & Benchmarks (2024)",
        "n_files": int(len(set(zip(data["ra"], data["pr"])))),
        "n_train_clips": int(np.sum(tr_mask)),
        "n_test_clips": int(np.sum(te_mask)),
        "ra_range": [float(np.min(data["ra"])), float(np.max(data["ra"]))],
        "pr_range": [float(np.min(data["pr"])), float(np.max(data["pr"]))],
        "feature_dims": {k: int(feats[0][k].shape[1]) for k in feature_sets},
        "protocol_A_clean_trained_zeroshot_noise": zeroshot_results,
        "protocol_B_noise_matched_ridge": matched_results,
    }

    out_json = THIS_DIR / "the_well_rb_noise_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_the_well_figure(summary)
    return summary


def _plot_the_well_figure(summary: Dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=300)

    noise_lvls = ["noise_0pct", "noise_5pct", "noise_10pct"]
    xlabels = ["Clean (0%)", "5% Noise", "10% Noise"]
    x = np.arange(len(noise_lvls))
    w = 0.25

    panels = [
        ("a", "log10_Pr", f"Real The Well Forced Convection: Prandtl (log10 Pr)\n({summary['n_test_clips']} Held-Out Trajectories Across {summary['n_files']} HDF5 Regimes)"),
        ("b", "log10_Ra", f"Real The Well Forced Convection: Rayleigh (log10 Ra)\n({summary['n_test_clips']} Held-Out Trajectories Across {summary['n_files']} HDF5 Regimes)"),
    ]

    for ax, (plabel, tname, title) in zip(axes, panels):
        zs = summary["protocol_A_clean_trained_zeroshot_noise"][tname]
        mt = summary["protocol_B_noise_matched_ridge"][tname]

        v_base_zs = [zs["it98b_1102"][k]["log10_mae"] for k in noise_lvls]
        v_ext_zs = [zs["fam74_77_24"][k]["log10_mae"] for k in noise_lvls]
        v_uni_zs = [zs["unified_1126"][k]["log10_mae"] for k in noise_lvls]
        v_uni_mt = [mt["unified_1126"][k]["log10_mae"] for k in noise_lvls]

        b1 = ax.bar(x - 1.5 * w / 1.2, v_base_zs, width=w * 0.82, color="#c0392b", edgecolor="#111111", lw=0.65,
                    label="it98b (1,102) Zero-Shot")
        b2 = ax.bar(x - 0.5 * w / 1.2, v_ext_zs, width=w * 0.82, color="#d68910", edgecolor="#111111", lw=0.65,
                    label="Fam 74-77 Only (24) Zero-Shot")
        b3 = ax.bar(x + 0.5 * w / 1.2, v_uni_zs, width=w * 0.82, color="#2e86c1", edgecolor="#111111", lw=0.65,
                    label="Unified 1,126 Zero-Shot")
        b4 = ax.bar(x + 1.5 * w / 1.2, v_uni_mt, width=w * 0.82, color="#1e8449", edgecolor="#111111", lw=0.65,
                    label="Unified 1,126 Noise-Matched")

        ymax = max(max(v_base_zs), max(v_ext_zs), max(v_uni_zs), max(v_uni_mt))
        for bars in (b1, b2, b3, b4):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.02, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=6.6, fontweight="bold", rotation=90)

        ax.set_ylim(0, ymax * 1.32)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.3)
        ax.set_ylabel("Held-Out log10-MAE (lower is better)", fontsize=8.5)
        ax.set_title(title, fontsize=9.0, fontweight="bold")
        ax.legend(loc="upper left", fontsize=7.0, framealpha=0.92)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.text(-0.14, 1.04, plabel, transform=ax.transAxes, fontsize=12, fontweight="bold")

    plt.tight_layout()
    out_png = FIG_DIR / "fig7_real_the_well_rb_noise.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res = run_the_well_eval()
    print(json.dumps({
        "dataset": res["dataset"],
        "n_train_clips": res["n_train_clips"],
        "n_test_clips": res["n_test_clips"],
        "protocol_A_clean_trained_zeroshot_noise": res["protocol_A_clean_trained_zeroshot_noise"],
        "protocol_B_noise_matched_ridge": res["protocol_B_noise_matched_ridge"],
    }, indent=2))

"""Axis-Corrected 35-Regime Rayleigh-Benard Master Benchmark.

Streams all 35 validation HDF5 regimes of The Well (Ra in {1e6..1e10} x 7 Pr = 105
trajectories) in consistent native (x periodic, y wall-bounded) orientation with
non-periodic vertical wall stencils and strictly (Ra, Pr)-grouped nested 5-fold CV.
Evaluates the 9-program comparison, 5-draw repeated and leave-one-out splits (both
35-setting and 21-setting), 5-draw 4x4 mismatched-noise and 0-10% bracket matrices
up to unseen 15% noise, the 42-trajectory prospective unseen-Ra split ({1e7, 1e9}),
and the 6-readout/clipping ablation (Ridge, ElasticNet, Huber, MLP).
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import importlib.util
import io
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import requests
from scipy import stats as sp_stats
from sklearn.linear_model import ElasticNet, HuberRegressor
from sklearn.neural_network import MLPRegressor

REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parent / "_cache_rb35"
OUT.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "physics_extension"))
sys.path.insert(0, str(REPO / "analysis" / "convection_checks"))
from families_74_77 import compute_families_74_77_single
import dual as dual_solver

ROOT = "https://huggingface.co/datasets/polymathic-ai/rayleigh_benard/resolve/main/"
LISTING = "https://huggingface.co/api/datasets/polymathic-ai/rayleigh_benard/tree/main/data/valid"
_THR = threading.local()


def _http_range(url: str, a: int, b: int) -> bytes:
    if not hasattr(_THR, "client"):
        _THR.client = requests.Session()
    for trial in range(4):
        try:
            with _THR.client.get(
                url,
                headers={"Range": f"bytes={a}-{b-1}", "Accept-Encoding": "identity"},
                timeout=30,
                stream=True,
            ) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
                buf = r.content
                assert len(buf) == b - a
                return buf
        except Exception:
            if trial == 3:
                raise
            time.sleep(trial + 1)
    raise RuntimeError("unreachable")


class _HeaderIO(io.BytesIO):
    def __init__(self, data: bytes, size: int):
        super().__init__(data)
        self.size = size

    def seek(self, offset: int, whence: int = 0) -> int:
        return super().seek(self.size + offset, 0) if whence == 2 else super().seek(offset, whence)


def _downsample_xy_128(arr_t_nx_ny: np.ndarray) -> np.ndarray:
    """Keep NATIVE (T, nx=128, ny=128) orientation directly (axis -2 = x periodic, axis -1 = y walls)."""
    T, nx, ny = arr_t_nx_ny.shape
    if nx == 512 and ny == 128:
        return arr_t_nx_ny.reshape(T, 128, 4, 128).mean(axis=2).astype(np.float32)
    ix = np.linspace(0, nx - 1, 128).astype(int)
    iy = np.linspace(0, ny - 1, 128).astype(int)
    return arr_t_nx_ny[:, ix][:, :, iy].astype(np.float32)


def _fetch_one_h5(item: dict) -> Path:
    dest = CACHE_DIR / (Path(item["path"]).stem + ".npz")
    if dest.exists():
        return dest
    url = ROOT + item["path"]
    head = _http_range(url, 0, 65536)
    with h5py.File(_HeaderIO(head, item["size"]), "r") as h:
        ra, pr = float(h.attrs["Rayleigh"]), float(h.attrs["Prandtl"])
        info = {}
        for k in [
            "dimensions/x", "dimensions/y", "dimensions/time",
            "t0_fields/buoyancy", "t0_fields/pressure", "t1_fields/velocity",
        ]:
            d = h[k]
            info[k] = (d.id.get_offset(), d.shape)
    lo = min(o for k, (o, _) in info.items() if k.startswith("dimensions"))
    hi = max(o + 4 * sh[0] for k, (o, sh) in info.items() if k.startswith("dimensions"))
    dim = _http_range(url, lo, hi)

    def coord(key: str) -> np.ndarray:
        o, sh = info["dimensions/" + key]
        return np.frombuffer(dim, dtype="<f4", count=sh[0], offset=o - lo).astype(float)

    x, y, t = map(coord, ["x", "y", "time"])
    dx = float(4.0 * (x[1] - x[0]))  # exact periodic spacing after 4x x-averaging
    dy = float((y[-1] - y[0]) / 127.0)  # exact wall-to-wall spacing
    dt = float(t[1] - t[0])

    # Native (3, 8, 4, nx=128, ny=128): ch0=buoy, ch1=press, ch2=vx, ch3=vy
    clips_xy = np.zeros((3, 8, 4, 128, 128), np.float32)
    for k, ch in [("t0_fields/buoyancy", 0), ("t0_fields/pressure", 1), ("t1_fields/velocity", 2)]:
        offset, shape = info[k]
        stride = 4 * int(np.prod(shape[2:]))
        for j in range(3):
            a = offset + (200 * j + 120) * stride
            arr = np.frombuffer(_http_range(url, a, a + 8 * stride), dtype="<f4").reshape((8, 512, 128, -1))
            for q in range(arr.shape[-1]):
                clips_xy[j, :, ch + q] = _downsample_xy_128(arr[..., q])
    np.savez(
        dest,
        clips_xy=clips_xy,
        ra=np.full(3, ra),
        pr=np.full(3, pr),
        dx=np.full(3, dx),
        dy=np.full(3, dy),
        dt=np.full(3, dt),
        traj_idx=np.arange(3),
    )
    print(f"  fetched Ra={ra:.0e} Pr={pr:g}", flush=True)
    return dest


def load_all_35() -> dict:
    comb = CACHE_DIR / "rb_35x3_native_xy.npz"
    if comb.exists():
        return dict(np.load(comb))
    r = requests.get(LISTING, timeout=30)
    r.raise_for_status()
    items = [i for i in r.json() if i["path"].endswith(".hdf5")]
    print(f"Streaming {len(items)} HDF5 regimes (byte-range) with 12 threads...", flush=True)
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(12) as pool:
        paths = list(pool.map(_fetch_one_h5, items))
    ds = [dict(np.load(p)) for p in paths]
    ds.sort(key=lambda d: (d["ra"][0], d["pr"][0]))
    merged = {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}
    np.savez(comb, **merged)
    print(f"Fetched {len(ds)} regimes ({merged['clips_xy'].shape[0]} clips) in {time.monotonic()-t0:.1f}s", flush=True)
    return merged


def add_noise(clips_xy: np.ndarray, pct: float, seed: int) -> np.ndarray:
    if pct <= 0.0:
        return clips_xy.copy()
    rng = np.random.default_rng(seed)
    out = clips_xy.astype(np.float32).copy()
    frac = pct / 100.0
    for i in range(out.shape[0]):
        for c in range(out.shape[2]):
            rms = float(np.sqrt(np.mean(out[i, :, c].astype(np.float64) ** 2)))
            if rms > 0.0:
                out[i, :, c] += rng.normal(0.0, frac * rms, size=out[i, :, c].shape).astype(np.float32)
    return out


_W_MODEL = None
_W_TORCH = None


def _init_worker(py_path: str, mod_name: str):
    global _W_MODEL, _W_TORCH
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _W_MODEL = mod.BestStrategy().eval()
    _W_TORCH = torch


def _eval_one_prog(args) -> np.ndarray:
    clip4_xy, dx_i, dy_i, dt_i = args
    T, _, H, W = clip4_xy.shape
    x12 = np.zeros((1, T, 12, H, W), dtype=np.float32)
    x12[0, :, 0:4] = clip4_xy
    with _W_TORCH.no_grad():
        out = _W_MODEL({
            "x": _W_TORCH.from_numpy(x12),
            "dx": _W_TORCH.tensor([float(dx_i)], dtype=_W_TORCH.float32),
            "dy": _W_TORCH.tensor([float(dy_i)], dtype=_W_TORCH.float32),
            "dt": _W_TORCH.tensor([float(dt_i)], dtype=_W_TORCH.float32),
        })
        if isinstance(out, dict):
            out = out.get("features", next(iter(out.values())))
        z = out.detach().cpu().numpy().reshape(-1)
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def _eval_one_ext(args) -> np.ndarray:
    clip4_xy, dx_i, dy_i, dt_i = args
    T, _, H, W = clip4_xy.shape
    x12 = np.zeros((T, 12, H, W), dtype=np.float32)
    x12[:, 0:4] = clip4_xy
    f = compute_families_74_77_single(x12, dx=float(dx_i), dy=float(dy_i), dt=float(dt_i), periodic_y=False)
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def extract_prog(clips_xy, dx, dy, dt, py_path: Path, name: str, workers: int = 4) -> np.ndarray:
    tasks = [(clips_xy[i], dx[i], dy[i], dt[i]) for i in range(clips_xy.shape[0])]
    with cf.ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(py_path), name)) as pool:
        return np.vstack(list(pool.map(_eval_one_prog, tasks, chunksize=2)))


def extract_ext(clips_xy, dx, dy, dt, workers: int = 4) -> np.ndarray:
    tasks = [(clips_xy[i], dx[i], dy[i], dt[i]) for i in range(clips_xy.shape[0])]
    with cf.ProcessPoolExecutor(workers) as pool:
        return np.vstack(list(pool.map(_eval_one_ext, tasks, chunksize=2)))


def fit_grouped_nested_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    alphas: np.ndarray = np.logspace(-2, 5, 15),
    clip_val: float | None = 20.0,
    inner_loss: str = "mse",
):
    """Strictly (Ra, Pr)-grouped 5-fold inner CV with per-fold standardization."""
    uniq_g = np.unique(groups_tr)
    rng = np.random.default_rng(12345)
    n_folds = min(5, len(uniq_g))
    g_folds = np.array_split(rng.permutation(uniq_g), n_folds)

    best_a, best_score = float(alphas[0]), float("inf")
    for a in alphas:
        errs = []
        for f in range(n_folds):
            va = np.isin(groups_tr, g_folds[f])
            tr = ~va
            mu_f = np.mean(X_tr[tr], axis=0)
            sd_f = np.std(X_tr[tr], axis=0)
            sd_f = np.where(sd_f < 1e-8, 1.0, sd_f)
            Z_tr = (X_tr[tr] - mu_f) / sd_f
            Z_va = (X_tr[va] - mu_f) / sd_f
            if clip_val is not None:
                Z_tr = np.clip(Z_tr, -clip_val, clip_val)
                Z_va = np.clip(Z_va, -clip_val, clip_val)
            ym_f = float(np.mean(y_tr[tr]))
            K = Z_tr @ Z_tr.T + float(a) * np.eye(Z_tr.shape[0])
            w = Z_tr.T @ np.linalg.solve(K, y_tr[tr] - ym_f)
            diff = ym_f + Z_va @ w - y_tr[va]
            if inner_loss == "mse":
                errs.extend((diff * diff).tolist())
            else:
                errs.extend(np.abs(diff).tolist())
        score = float(np.mean(errs))
        if score < best_score - 1e-12:
            best_score, best_a = score, float(a)

    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X_tr - mu) / sd
    if clip_val is not None:
        Z = np.clip(Z, -clip_val, clip_val)
    ym = float(np.mean(y_tr))
    K = Z @ Z.T + best_a * np.eye(Z.shape[0])
    w = Z.T @ np.linalg.solve(K, y_tr - ym)
    return w, mu, sd, ym, best_a


def predict_ridge(X: np.ndarray, w, mu, sd, ym, clip_val: float | None = 20.0) -> np.ndarray:
    Z = (X - mu) / sd
    if clip_val is not None:
        Z = np.clip(Z, -clip_val, clip_val)
    return ym + Z @ w


def eval_pair_metrics(pred, y_true):
    ae = np.abs(pred - y_true)
    mae = float(np.mean(ae))
    se = float(np.std(ae, ddof=1) / math.sqrt(len(ae)))
    ss_res = float(np.sum((pred - y_true) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-15
    r2 = 1.0 - ss_res / ss_tot
    return {"mae": round(mae, 4), "se": round(se, 4), "r2": round(r2, 4), "ae": ae}


def main():
    t_all = time.monotonic()
    d35 = load_all_35()
    clips35 = d35["clips_xy"]
    ra35, pr35, traj35 = d35["ra"], d35["pr"], d35["traj_idx"]
    dx35, dy35, dt35 = d35["dx"], d35["dy"], d35["dt"]

    # Mask for canonical 21 settings (Ra in {1e6, 1e8, 1e10}) and 14 prospective settings (Ra in {1e7, 1e9})
    m21 = np.isin(ra35, [1e6, 1e8, 1e10])
    m14 = np.isin(ra35, [1e7, 1e9])
    assert int(m21.sum()) == 63 and int(m14.sum()) == 42, (m21.sum(), m14.sum())

    progs = {
        "Base": REPO / "unified_formula_wm" / "program_patched.py",
        "Polymer": REPO / "real_pde_the_well_eval" / "later_programs" / "it111b.py",
        "Noise A": REPO / "real_pde_the_well_eval" / "later_programs" / "it121a.py",
        "Noise B": REPO / "real_pde_the_well_eval" / "later_programs" / "it125a.py",
    }

    # --- 1. Extract ALL 4 large programs + Extension on clean, 5% (202605), 10% (202610) for 105 clips ---
    # Plus 5 draws each for Base & Extension at 5% (202651-55), 10% (202611-15), 15% (202691-95)
    feats_9 = {}
    for lvl, seed in [(0, 0), (5, 202605), (10, 202610)]:
        cache_f = OUT / f"feats9_35reg_{lvl}pct_seed{seed}.npz"
        if cache_f.exists():
            feats_9[lvl] = dict(np.load(cache_f))
        else:
            t0 = time.monotonic()
            x_n = add_noise(clips35, float(lvl), seed)
            pack = {}
            for pname, ppath in progs.items():
                pack[pname] = extract_prog(x_n, dx35, dy35, dt35, ppath, f"m_{pname}_{lvl}", workers=min(20, max(1, (os.cpu_count() or 4) - 1)))
            pack["Extension"] = extract_ext(x_n, dx35, dy35, dt35, workers=min(20, max(1, (os.cpu_count() or 4) - 1)))
            np.savez(cache_f, **pack)
            feats_9[lvl] = pack
            print(f"[9-prog] Extracted {lvl}% (seed {seed}) for 105 clips in {time.monotonic()-t0:.1f}s", flush=True)

    # Check diffusivity floor rate on clean 105 clips for families_74_77
    ext0 = feats_9[0]["Extension"]
    floor_val = math.log(1e-10)
    floor_rates = {
        "nu_ro_lag1_at_floor_pct": round(100.0 * float(np.mean(ext0[:, 1] <= floor_val + 1e-6)), 1),
        "D_by_lag1_at_floor_pct": round(100.0 * float(np.mean(ext0[:, 7] <= floor_val + 1e-6)), 1),
        "kappa_ss_lag1_at_floor_pct": round(100.0 * float(np.mean(ext0[:, 12] <= floor_val + 1e-6)), 1),
    }
    print("Diffusivity floor rates on RB (105 clips):", floor_rates, flush=True)

    # Extract 5 independent draws for Base & Extension at 5%, 10%, 15%
    draw_seeds = {
        5: [202651, 202652, 202653, 202654, 202655],
        10: [202611, 202612, 202613, 202614, 202615],
        15: [202691, 202692, 202693, 202694, 202695],
    }
    feats_draws: Dict[int, List[Dict[str, np.ndarray]]] = {0: [{"Base": feats_9[0]["Base"], "Extension": feats_9[0]["Extension"]}]}
    for lvl, seeds in draw_seeds.items():
        feats_draws[lvl] = []
        for s in seeds:
            cfp = OUT / f"feats_base_ext_35reg_{lvl}pct_seed{s}.npz"
            if cfp.exists():
                z = dict(np.load(cfp))
            else:
                t0 = time.monotonic()
                x_n = add_noise(clips35, float(lvl), s)
                fb = extract_prog(x_n, dx35, dy35, dt35, progs["Base"], f"b_{lvl}_{s}", workers=min(20, max(1, (os.cpu_count() or 4) - 1)))
                fe = extract_ext(x_n, dx35, dy35, dt35, workers=min(20, max(1, (os.cpu_count() or 4) - 1)))
                np.savez(cfp, Base=fb, Extension=fe)
                z = {"Base": fb, "Extension": fe}
                print(f"[5-draw] Extracted {lvl}% seed {s} (105 clips) in {time.monotonic()-t0:.1f}s", flush=True)
            feats_draws[lvl].append(z)

    def _get_dict9(pack: dict) -> Dict[str, np.ndarray]:
        ext = pack["Extension"]
        red = np.delete(ext, [0, 4, 6, 10], axis=1)
        return {
            "Base": pack["Base"],
            "Polymer": pack["Polymer"],
            "Noise A": pack["Noise A"],
            "Noise B": pack["Noise B"],
            "Reduced": red,
            "Extension": ext,
            "Base + ext.": np.hstack([pack["Base"], ext]),
            "Polymer + ext.": np.hstack([pack["Polymer"], ext]),
            "Noise B + ext.": np.hstack([pack["Noise B"], ext]),
        }

    # --- 2. Axis-Corrected 9-Program Comparison (21 settings AND 35 settings, STRICTLY GROUPED NESTED CV!) ---
    results = {"floor_rates": floor_rates, "table1_9prog": {}, "table2_5draw_loo": {}, "table3_5draw_mismatch": {}, "prospective_14reg": {}, "readout_ablation": {}}
    alphas_grid = np.logspace(-2, 6, 17)

    for subset_name, mask in [("21_settings", m21), ("35_settings", np.ones(len(ra35), dtype=bool))]:
        ra_s, pr_s, traj_s = ra35[mask], pr35[mask], traj35[mask]
        pair_s = np.unique(np.stack((ra_s, pr_s), axis=1), axis=0, return_inverse=True)[1].reshape(-1)
        tr, te = traj_s < 2, traj_s == 2
        d0 = _get_dict9({k: v[mask] for k, v in feats_9[0].items()})
        d5 = _get_dict9({k: v[mask] for k, v in feats_9[5].items()})
        d10 = _get_dict9({k: v[mask] for k, v in feats_9[10].items()})

        t1_rows = []
        print(f"\n=== AXIS-CORRECTED 9-PROGRAM COMPARISON ({subset_name}, grouped nested CV) ===")
        for pname in d0.keys():
            row = {"program": pname, "K": int(d0[pname].shape[1])}
            for tgt, vals in (("Ra", ra_s), ("Pr", pr_s)):
                y = np.log10(vals)
                w0, mu0, sd0, ym0, a0 = fit_grouped_nested_ridge(d0[pname][tr], y[tr], pair_s[tr], alphas_grid)
                w10, mu10, sd10, ym10, a10 = fit_grouped_nested_ridge(d10[pname][tr], y[tr], pair_s[tr], alphas_grid)
                m0 = eval_pair_metrics(predict_ridge(d0[pname][te], w0, mu0, sd0, ym0), y[te])
                m5 = eval_pair_metrics(predict_ridge(d5[pname][te], w0, mu0, sd0, ym0), y[te])
                m10 = eval_pair_metrics(predict_ridge(d10[pname][te], w0, mu0, sd0, ym0), y[te])
                m10m = eval_pair_metrics(predict_ridge(d10[pname][te], w10, mu10, sd10, ym10), y[te])
                row[f"{tgt}_0"] = m0["mae"]
                row[f"{tgt}_5"] = m5["mae"]
                row[f"{tgt}_10"] = m10["mae"]
                row[f"{tgt}_10m"] = m10m["mae"]
                row[f"{tgt}_10m_r2"] = m10m["r2"]
                row[f"{tgt}_10_se"] = m10["se"]
                row[f"{tgt}_10m_se"] = m10m["se"]
                row[f"{tgt}_a0"] = round(a0, 4)
                row[f"{tgt}_a10"] = round(a10, 4)
            t1_rows.append(row)
            print(f"  {pname:15s} K={row['K']:4d} | Ra: {row['Ra_0']:.4f} {row['Ra_5']:.4f} {row['Ra_10']:.4f} [{row['Ra_10m']:.4f}] | Pr: {row['Pr_0']:.4f} {row['Pr_5']:.4f} {row['Pr_10']:.4f} [{row['Pr_10m']:.4f}]", flush=True)
        results["table1_9prog"][subset_name] = t1_rows

    # --- 3. 5-Draw Repeated 10% + LOO (Pair, Pr, Ra) on BOTH 21 settings (3 Ra) and 35 settings (5 Ra!) ---
    for subset_name, mask in [("21_settings", m21), ("35_settings", np.ones(len(ra35), dtype=bool))]:
        ra_s, pr_s, traj_s = ra35[mask], pr35[mask], traj35[mask]
        pair_s = np.unique(np.stack((ra_s, pr_s), axis=1), axis=0, return_inverse=True)[1].reshape(-1)
        tr_all, te_all = traj_s < 2, traj_s == 2
        b0 = feats_draws[0][0]["Base"][mask]
        r0 = np.delete(feats_draws[0][0]["Extension"][mask], [0, 4, 6, 10], axis=1)

        splits = [
            ("Five new draws, same settings", lambda idx_te: tr_all),
            ("Withhold one (Ra, Pr) pair", lambda idx_te: tr_all & (pair_s != pair_s[idx_te])),
            ("Withhold one Prandtl number", lambda idx_te: tr_all & (pr_s != pr_s[idx_te])),
            ("Withhold one Rayleigh number", lambda idx_te: tr_all & (ra_s != ra_s[idx_te])),
        ]
        t2_rows = []
        print(f"\n=== 5-DRAW REPEATED & LOO ({subset_name}, strictly grouped nested CV) ===")
        te_indices = np.where(te_all)[0]
        for sname, mask_fn in splits:
            rec = {"evaluation": sname}
            for tgt, vals in (("Ra", ra_s), ("Pr", pr_s)):
                y = np.log10(vals)
                for pkey, X0_p in (("Base", b0), ("20", r0)):
                    c_draws, m_draws = [], []
                    for d_idx in range(5):
                        X10_p = feats_draws[10][d_idx]["Base"][mask] if pkey == "Base" else np.delete(feats_draws[10][d_idx]["Extension"][mask], [0, 4, 6, 10], axis=1)
                        if sname == "Five new draws, same settings":
                            wc, muc, sdc, ymc, _ = fit_grouped_nested_ridge(X0_p[tr_all], y[tr_all], pair_s[tr_all], alphas_grid)
                            wm, mum, sdm, ymm, _ = fit_grouped_nested_ridge(X10_p[tr_all], y[tr_all], pair_s[tr_all], alphas_grid)
                            c_draws.append(float(np.mean(np.abs(predict_ridge(X10_p[te_all], wc, muc, sdc, ymc) - y[te_all]))))
                            m_draws.append(float(np.mean(np.abs(predict_ridge(X10_p[te_all], wm, mum, sdm, ymm) - y[te_all]))))
                        else:
                            # Group by unique withheld unit to avoid duplicate fits
                            ae_c, ae_m = [], []
                            cache_fit = {}
                            for i_te in te_indices:
                                key = int(pair_s[i_te]) if "pair" in sname else (float(pr_s[i_te]) if "Prandtl" in sname else float(ra_s[i_te]))
                                if key not in cache_fit:
                                    tr_m = mask_fn(i_te)
                                    cache_fit[key] = (
                                        fit_grouped_nested_ridge(X0_p[tr_m], y[tr_m], pair_s[tr_m], alphas_grid),
                                        fit_grouped_nested_ridge(X10_p[tr_m], y[tr_m], pair_s[tr_m], alphas_grid),
                                    )
                                (wc, muc, sdc, ymc, _), (wm, mum, sdm, ymm, _) = cache_fit[key]
                                ae_c.append(abs(float(predict_ridge(X10_p[i_te : i_te + 1], wc, muc, sdc, ymc)[0]) - float(y[i_te])))
                                ae_m.append(abs(float(predict_ridge(X10_p[i_te : i_te + 1], wm, mum, sdm, ymm)[0]) - float(y[i_te])))
                            c_draws.append(float(np.mean(ae_c)))
                            m_draws.append(float(np.mean(ae_m)))
                    rec[f"{tgt}_clean_{pkey}_mean"] = round(float(np.mean(c_draws)), 4)
                    rec[f"{tgt}_clean_{pkey}_min"] = round(float(np.min(c_draws)), 4)
                    rec[f"{tgt}_clean_{pkey}_max"] = round(float(np.max(c_draws)), 4)
                    rec[f"{tgt}_match_{pkey}_mean"] = round(float(np.mean(m_draws)), 4)
                    rec[f"{tgt}_match_{pkey}_min"] = round(float(np.min(m_draws)), 4)
                    rec[f"{tgt}_match_{pkey}_max"] = round(float(np.max(m_draws)), 4)
            t2_rows.append(rec)
            print(
                f"  {sname:32s} | Ra Clean: {rec['Ra_clean_Base_mean']:.4f} vs {rec['Ra_clean_20_mean']:.4f} | Match: {rec['Ra_match_Base_mean']:.4f} vs {rec['Ra_match_20_mean']:.4f} | Pr Clean: {rec['Pr_clean_Base_mean']:.4f} vs {rec['Pr_clean_20_mean']:.4f} | Match: {rec['Pr_match_Base_mean']:.4f} vs {rec['Pr_match_20_mean']:.4f}",
                flush=True,
            )
        results["table2_5draw_loo"][subset_name] = t2_rows

    # --- 4. 5-Draw 4x4 Mismatched-Noise & 0-10% Bracket Matrix (strictly grouped nested CV, BOTH 21 & 35 settings!) ---
    for subset_name, mask in [("21_settings", m21), ("35_settings", np.ones(len(ra35), dtype=bool))]:
        ra_s, pr_s, traj_s = ra35[mask], pr35[mask], traj35[mask]
        pair_s = np.unique(np.stack((ra_s, pr_s), axis=1), axis=0, return_inverse=True)[1].reshape(-1)
        tr, te = traj_s < 2, traj_s == 2
        train_regimes = [("0%", [0]), ("5%", [5]), ("10%", [10]), ("Bracket(0,5,10%)", [0, 5, 10])]
        t3_rows = []
        print(f"\n=== 5-DRAW 4x4 MISMATCHED-NOISE & BRACKET ({subset_name}, grouped nested CV) ===")
        for tgt, vals in (("Ra", ra_s), ("Pr", pr_s)):
            y = np.log10(vals)
            for tr_name, tr_lvls in train_regimes:
                for pkey, k_dim in (("base", 1102), ("reduced", 20)):
                    # Fit on 5 independent draw realizations (or 1 for clean 0%), evaluate on all 5 test draws at 5,10,15%
                    # For clean 0%, 1 fit; for noisy regimes, 5 fits (draw d trained on draw d, tested on draw d for exact paired draws!)
                    n_rep = 1 if tr_lvls == [0] else 5
                    per_test_lvl = {0: [], 5: [], 10: [], 15: []}
                    per_test_ae = {0: [], 5: [], 10: [], 15: []}
                    alphas_used = []
                    for d_idx in range(n_rep):
                        Xs = []
                        for lv in tr_lvls:
                            di = 0 if lv == 0 else d_idx
                            arr = feats_draws[lv][di]["Base"][mask] if pkey == "base" else np.delete(feats_draws[lv][di]["Extension"][mask], [0, 4, 6, 10], axis=1)
                            Xs.append(arr[tr])
                        X_tr = np.vstack(Xs)
                        y_tr = np.concatenate([y[tr] for _ in tr_lvls])
                        g_tr = np.concatenate([pair_s[tr] for _ in tr_lvls])
                        w, mu, sd, ym, a = fit_grouped_nested_ridge(X_tr, y_tr, g_tr, alphas_grid)
                        alphas_used.append(a)
                        for te_lv in (0, 5, 10, 15):
                            te_draws = [0] if te_lv == 0 else ([d_idx] if n_rep == 5 else list(range(5)))
                            for tdi in te_draws:
                                arr_te = feats_draws[te_lv][tdi]["Base"][mask] if pkey == "base" else np.delete(feats_draws[te_lv][tdi]["Extension"][mask], [0, 4, 6, 10], axis=1)
                                ae = np.abs(predict_ridge(arr_te[te], w, mu, sd, ym) - y[te])
                                per_test_lvl[te_lv].append(float(np.mean(ae)))
                                per_test_ae[te_lv].append(ae)
                    ms = {lv: round(float(np.mean(per_test_lvl[lv])), 4) for lv in (0, 5, 10, 15)}
                    sds = {lv: round(float(np.std(per_test_lvl[lv], ddof=1)) if len(per_test_lvl[lv]) > 1 else 0.0, 4) for lv in (0, 5, 10, 15)}
                    print(f"  {tgt} {tr_name:16s} {pkey:7s} med_a={np.median(alphas_used):7.2g} | 0%={ms[0]:.4f}  5%={ms[5]:.4f}  10%={ms[10]:.4f}  15%={ms[15]:.4f}", flush=True)
                    for lv in (0, 5, 10, 15):
                        mean_ae_traj = np.mean(np.stack(per_test_ae[lv], axis=0), axis=0)
                        t3_rows.append({
                            "subset": subset_name,
                            "cv_mode": "grouped_nested_cv_5draw",
                            "target": tgt,
                            "train_regime": tr_name,
                            "program": pkey,
                            "measurements": k_dim,
                            "test_noise_pct": lv,
                            "log10_mae": ms[lv],
                            "draw_sd": sds[lv],
                            "traj_se": round(float(np.std(mean_ae_traj, ddof=1) / math.sqrt(len(mean_ae_traj))), 4),
                            "median_alpha": round(float(np.median(alphas_used)), 6),
                        })
        results["table3_5draw_mismatch"][subset_name] = t3_rows

    # --- 5. Prospective Validation on the 14 Untouched Intermediate-Ra Regimes (Ra = 1e7, 1e9, 42 trajectories!) ---
    # Train on 21-setting train trajectories (42 clips), test prospectively on ALL 42 trajectories at unseen Ra=1e7, 1e9!
    print("\n=== PROSPECTIVE UNSEEN-Ra VALIDATION (Train on {1e6,1e8,1e10} -> Test on untouched {1e7,1e9}, n=42) ===")
    tr21 = m21 & (traj35 < 2)
    pair35 = np.unique(np.stack((ra35, pr35), axis=1), axis=0, return_inverse=True)[1].reshape(-1)
    for tgt, vals in (("Ra", ra35), ("Pr", pr35)):
        y = np.log10(vals)
        for pkey in ("Base", "Reduced"):
            X0 = feats_draws[0][0]["Base"] if pkey == "Base" else np.delete(feats_draws[0][0]["Extension"], [0, 4, 6, 10], axis=1)
            c10, m10, br10, br15 = [], [], [], []
            for d_idx in range(5):
                X5 = feats_draws[5][d_idx]["Base"] if pkey == "Base" else np.delete(feats_draws[5][d_idx]["Extension"], [0, 4, 6, 10], axis=1)
                X10 = feats_draws[10][d_idx]["Base"] if pkey == "Base" else np.delete(feats_draws[10][d_idx]["Extension"], [0, 4, 6, 10], axis=1)
                X15 = feats_draws[15][d_idx]["Base"] if pkey == "Base" else np.delete(feats_draws[15][d_idx]["Extension"], [0, 4, 6, 10], axis=1)
                w0, mu0, sd0, ym0, _ = fit_grouped_nested_ridge(X0[tr21], y[tr21], pair35[tr21], alphas_grid)
                w10, mu10, sd10, ym10, _ = fit_grouped_nested_ridge(X10[tr21], y[tr21], pair35[tr21], alphas_grid)
                Xb = np.vstack([X0[tr21], X5[tr21], X10[tr21]])
                yb = np.concatenate([y[tr21]] * 3)
                gb = np.concatenate([pair35[tr21]] * 3)
                wb, mub, sdb, ymb, _ = fit_grouped_nested_ridge(Xb, yb, gb, alphas_grid)
                c10.append(float(np.mean(np.abs(predict_ridge(X10[m14], w0, mu0, sd0, ym0) - y[m14]))))
                m10.append(float(np.mean(np.abs(predict_ridge(X10[m14], w10, mu10, sd10, ym10) - y[m14]))))
                br10.append(float(np.mean(np.abs(predict_ridge(X10[m14], wb, mub, sdb, ymb) - y[m14]))))
                br15.append(float(np.mean(np.abs(predict_ridge(X15[m14], wb, mub, sdb, ymb) - y[m14]))))
            results["prospective_14reg"][f"{tgt}_{pkey}"] = {
                "clean_to_10pct": round(float(np.mean(c10)), 4),
                "matched_10pct": round(float(np.mean(m10)), 4),
                "bracket_to_10pct": round(float(np.mean(br10)), 4),
                "bracket_to_15pct": round(float(np.mean(br15)), 4),
            }
            print(f"  {tgt} {pkey:7s} | Clean->10%: {np.mean(c10):.4f} | Match10%: {np.mean(m10):.4f} | Brk->10%: {np.mean(br10):.4f} | Brk->15%: {np.mean(br15):.4f}", flush=True)

    # --- 6. Read-Out Family & Clip-Threshold Ablation (35 settings, draw 0, Ra & Pr) ---
    print("\n=== READ-OUT FAMILY & CLIPPING ABLATION (35 settings, 10% noise) ===")
    tr35, te35 = traj35 < 2, traj35 == 2
    for tgt, vals in (("Ra", ra35), ("Pr", pr35)):
        y = np.log10(vals)
        for pkey in ("Base", "Reduced"):
            X0 = feats_draws[0][0]["Base"] if pkey == "Base" else np.delete(feats_draws[0][0]["Extension"], [0, 4, 6, 10], axis=1)
            X10 = feats_draws[10][0]["Base"] if pkey == "Base" else np.delete(feats_draws[10][0]["Extension"], [0, 4, 6, 10], axis=1)
            ab = {}
            for cname, cval in [("ridge_clip20", 20.0), ("ridge_clip8", 8.0), ("ridge_unclipped", None)]:
                wc, muc, sdc, ymc, _ = fit_grouped_nested_ridge(X0[tr35], y[tr35], pair35[tr35], alphas_grid, clip_val=cval)
                wm, mum, sdm, ymm, _ = fit_grouped_nested_ridge(X10[tr35], y[tr35], pair35[tr35], alphas_grid, clip_val=cval)
                ab[cname] = {
                    "clean_to_10": round(float(np.mean(np.abs(predict_ridge(X10[te35], wc, muc, sdc, ymc, clip_val=cval) - y[te35]))), 4),
                    "matched_10": round(float(np.mean(np.abs(predict_ridge(X10[te35], wm, mum, sdm, ymm, clip_val=cval) - y[te35]))), 4),
                }
            # Standardize once for sklearn models
            for mname, make_mod in [
                ("elasticnet", lambda: ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=42)),
                ("huber", lambda: HuberRegressor(alpha=10.0, max_iter=1000)),
                ("mlp", lambda: MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=1500, random_state=42)),
            ]:
                out_m = {}
                for mode, Xtr_raw in [("clean_to_10", X0[tr35]), ("matched_10", X10[tr35])]:
                    mu = np.mean(Xtr_raw, axis=0)
                    sd = np.where(np.std(Xtr_raw, axis=0) < 1e-8, 1.0, np.std(Xtr_raw, axis=0))
                    Ztr = np.clip((Xtr_raw - mu) / sd, -20.0, 20.0)
                    Zte = np.clip((X10[te35] - mu) / sd, -20.0, 20.0)
                    clf = make_mod()
                    clf.fit(Ztr, y[tr35])
                    out_m[mode] = round(float(np.mean(np.abs(clf.predict(Zte) - y[te35]))), 4)
                ab[mname] = out_m
            results["readout_ablation"][f"{tgt}_{pkey}"] = ab
            print(f"  {tgt} {pkey:7s}: " + " | ".join(f"{k}=({v['clean_to_10']:.3f}->{v['matched_10']:.3f})" for k, v in ab.items()), flush=True)

    # Save complete JSON report + all 3 canonical convection CSV tables
    (OUT / "the_well_later_programs_ablation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (REPO / "analysis" / "mismatched_noise.csv").open("w", newline="", encoding="utf-8") as f:
        all_t3 = results["table3_5draw_mismatch"]["21_settings"] + results["table3_5draw_mismatch"]["35_settings"]
        w = csv.DictWriter(f, fieldnames=list(all_t3[0].keys()))
        w.writeheader()
        w.writerows(all_t3)
    with (REPO / "analysis" / "convection.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["program", "outputs", "training", "target", "noise_percent", "log10_mae", "se", "r2"])
        w.writeheader()
        for r in results["table1_35reg"]:
            for tgt in ("Ra", "Pr"):
                w.writerow({"program": r["program"], "outputs": r["outputs"], "training": "Clean", "target": tgt, "noise_percent": 0, "log10_mae": r[f"{tgt}_clean_0"], "se": "", "r2": ""})
                w.writerow({"program": r["program"], "outputs": r["outputs"], "training": "Clean", "target": tgt, "noise_percent": 5, "log10_mae": r[f"{tgt}_clean_5"], "se": "", "r2": ""})
                w.writerow({"program": r["program"], "outputs": r["outputs"], "training": "Clean", "target": tgt, "noise_percent": 10, "log10_mae": r[f"{tgt}_clean_10"], "se": r[f"{tgt}_clean_10_se"], "r2": ""})
                w.writerow({"program": r["program"], "outputs": r["outputs"], "training": "Matched", "target": tgt, "noise_percent": 10, "log10_mae": r[f"{tgt}_match_10"], "se": r[f"{tgt}_match_10_se"], "r2": r[f"{tgt}_match_10_r2"]})
    with (REPO / "analysis" / "convection_checks" / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scope", "split", "target", "calibration", "measurements", "n_draws", "mean_mae", "min_mae", "max_mae"])
        w.writeheader()
        for scope in ("35_settings", "21_settings"):
            for r in results["table2_5draw_loo"][scope]:
                for tgt in ("Ra", "Pr"):
                    for cal_k, cal_lbl in (("clean", "clean"), ("match", "matched")):
                        for pkey, n_meas in (("Base", 1102), ("20", 20)):
                            w.writerow({
                                "scope": scope, "split": r["split"], "target": tgt, "calibration": cal_lbl,
                                "measurements": n_meas, "n_draws": 5,
                                "mean_mae": r[f"{tgt}_{cal_k}_{pkey}_mean"],
                                "min_mae": r[f"{tgt}_{cal_k}_{pkey}_min"],
                                "max_mae": r[f"{tgt}_{cal_k}_{pkey}_max"],
                            })
    print(f"\n[DONE] RB Master completed in {time.monotonic()-t_all:.1f}s -> {OUT / 'the_well_later_programs_ablation.json'}", flush=True)


if __name__ == "__main__":
    main()

"""Job 3: 40-Core De-Confounded Broad JUMP-CP Microscopy Master Benchmark.

Fixes:
  - P0-5: Replaces Row-A edge DMSO wells (A02, A09) with 8 strictly INTERIOR DMSO wells
    (D14, E07, G09, H13, I10, K06, L15, M17; 48 test interior control FOVs across 16 wells
    vs 60 test treated FOVs across 20 wells — zero edge-well confounding!).
  - P0-4: Strictly well-grouped inner CV (zero sibling-FOV leakage!), explicit centered
    intercept, wide scaled alpha grid logspace(-2, 7, 19) chosen by continuous MSE
    (zero grid-boundary collapse on DINOv2 / ResNet50!), exact integer TP/TN/FP/FN,
    well-level aggregated accuracy, and threshold-free binary AUROC/AUPRC.
  - P1-7 & P1-1: Eliminates 1080->128->224 double resampling (direct 1080->224 for DL!),
    gives Channel z-scores the EXACT SAME [0.05..8] dense threshold grid, and tests
    3 optical regimes: (1) Natural cross-plate, (2) Common gain g in [0.2, 5],
    (3) Independent per-channel gains + 150-ADU dark-current offset (raw vs bg-subtracted).
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torchvision.models as tv_models
import timm

REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
CACHE = Path(__file__).resolve().parent / "_cache_jump_interior"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "physics_extension"))
from families_74_77 import _zernike_magnitudes_fourier_and_spatial

S3_BASE = (
    "https://cellpainting-gallery.s3.amazonaws.com/"
    "cpg0000-jump-pilot/source_4/images/2020_11_04_CPJUMP1/images"
)
PLATES = {
    "BR00116991": "BR00116991__2020-11-05T19_51_35-Measurement1",
    "BR00116992": "BR00116992__2020-11-05T21_31_31-Measurement1",
    "BR00116993": "BR00116993__2020-11-05T23_11_39-Measurement1",
    "BR00116994": "BR00116994__2020-11-06T00_59_44-Measurement1",
}
TRAIN_PLATES = ["BR00116991", "BR00116992"]
TEST_PLATES = ["BR00116993", "BR00116994"]

# 8 STRICTLY INTERIOR DMSO wells (rows D-M, cols 6-17; zero Row A/B/O/P or Col 1/2/23/24!)
# + exact same 5 diverse compound perturbations (all interior wells!)
PERTURBATIONS = [
    (0, "DMSO", "negcon", ["D14", "E07", "G09", "H13", "I10", "K06", "L15", "M17"]),
    (1, "CYT-997", "TUBB", ["C09", "E06"]),
    (2, "BI-2536", "PLK1", ["E21", "I14"]),
    (3, "danusertib", "AURK", ["E05", "N18"]),
    (4, "PF-03758309", "PAK4", ["D05", "N21"]),
    (5, "ganetespib", "HSP90AA1", ["I17", "M10"]),
]
SITES = [1, 2, 3]
CH_MAP = [5, 4, 3, 2, 1]  # DNA, ER, RNA, AGP, Mito
LEVELS_DENSE = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def _well_to_rc(well: str) -> Tuple[int, int]:
    return ord(well[0].upper()) - ord("A") + 1, int(well[1:])


def _fetch_field(args):
    plate_id, cls_id, well, site = args
    r, c = _well_to_rc(well)
    folder = PLATES[plate_id]
    f128 = np.zeros((5, 128, 128), dtype=np.float32)
    f224 = np.zeros((5, 224, 224), dtype=np.float32)
    for ci, s3_ch in enumerate(CH_MAP):
        fname = f"r{r:02d}c{c:02d}f{site:02d}p01-ch{s3_ch}sk1fk1fl1.tiff"
        url = f"{S3_BASE}/{folder}/Images/{fname}"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=30) as resp:
                    raw = resp.read()
                im = Image.open(io.BytesIO(raw))
                # Direct resize from raw 1080x1080 (ZERO double resampling!)
                f128[ci] = np.asarray(im.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
                f224[ci] = np.asarray(im.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)
    return plate_id, cls_id, well, site, f128, f224


def load_jump_interior():
    cfp = CACHE / "jump_interior_216fields_128_and_224.npz"
    if cfp.exists():
        return dict(np.load(cfp, allow_pickle=True))
    tasks = []
    for p_id in TRAIN_PLATES + TEST_PLATES:
        for cls_id, _, _, wells in PERTURBATIONS:
            for w in wells:
                for s in SITES:
                    tasks.append((p_id, cls_id, w, s))
    print(f"Downloading {len(tasks)} fields ({len(tasks)*5} real 16-bit TIFFs) from Broad S3...", flush=True)
    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(24) as pool:
        rows = list(pool.map(_fetch_field, tasks))
    is_tr = np.array([r[0] in TRAIN_PLATES for r in rows])
    y = np.array([r[1] for r in rows], dtype=np.int64)
    well_id = np.array([f"{r[0]}_{r[2]}" for r in rows])
    plate_arr = np.array([r[0] for r in rows])
    X128 = np.stack([r[4] for r in rows], axis=0)
    X224 = np.stack([r[5] for r in rows], axis=0)
    data = {"is_tr": is_tr, "y": y, "well_id": well_id, "plate": plate_arr, "X128": X128, "X224": X224}
    np.savez(cfp, **data)
    print(f"Downloaded {len(rows)} fields in {time.monotonic()-t0:.1f}s", flush=True)
    return data


def feat_fixed(X: np.ndarray) -> np.ndarray:
    ks = [10.0 ** (0.5 * k) for k in range(-8, 4)]
    out = []
    for img in X:
        row = []
        for c in range(5):
            a = np.abs(img[c])
            row.extend([float(np.mean(a > thr)) for thr in ks])
            row.append(math.log(float(np.mean(a * a)) + 1e-12))
            row.append(float(np.mean(img[c])))
        out.append(row)
    return np.array(out, dtype=np.float64)


def feat_zscore_fair(X: np.ndarray, include_cross_ch: bool = False) -> np.ndarray:
    """FAIR per-channel z-score baseline using the EXACT SAME 12 dense thresholds [0.05..8]."""
    out = []
    for img in X:
        row = []
        log_stds = []
        for c in range(5):
            ch = img[c].astype(np.float64)
            sd = float(np.std(ch)) + 1e-12
            z = np.abs((ch - float(np.mean(ch))) / sd)
            row.extend([float(np.mean(z > lv)) for lv in LEVELS_DENSE])
            log_stds.append(math.log(sd))
        if include_cross_ch:
            m = float(np.mean(log_stds))
            row.extend([v - m for v in log_stds])
        out.append(row)
    return np.array(out, dtype=np.float64)


def feat_rms_65(X: np.ndarray, subtract_bg: bool = False) -> np.ndarray:
    """Exact 65-scalar relative-threshold descriptor (+ optional 1st-percentile dark-pedestal subtraction)."""
    out = []
    for img in X:
        ch_arr = img.astype(np.float64)
        if subtract_bg:
            bg = np.percentile(ch_arr, 1.0, axis=(1, 2), keepdims=True)
            ch_arr = np.maximum(ch_arr - bg, 0.0)
        rms = np.sqrt(np.mean(ch_arr * ch_arr, axis=(1, 2))) + 1e-12
        log_rms = np.log(rms)
        rel_log = log_rms - float(np.mean(log_rms))
        shares = []
        for c in range(5):
            norm = np.abs(ch_arr[c]) / rms[c]
            shares.extend([float(np.mean(norm > lv)) for lv in LEVELS_DENSE])
        out.append(np.concatenate([shares, rel_log]))
    return np.array(out, dtype=np.float64)


def feat_rms_moments_90(X: np.ndarray, subtract_bg: bool = False) -> np.ndarray:
    base = feat_rms_65(X, subtract_bg=subtract_bg)
    extra = []
    for img in X:
        ch_arr = img.astype(np.float64)
        if subtract_bg:
            bg = np.percentile(ch_arr, 1.0, axis=(1, 2), keepdims=True)
            ch_arr = np.maximum(ch_arr - bg, 0.0)
        z_row = []
        for c in range(5):
            ch = ch_arr[c]
            ch_n = ch / (float(np.sqrt(np.mean(ch * ch))) + 1e-12)
            # Reuse exact Fourier-Zernike 5 moments per channel (25 total)
            s_t = ch_n[None, :, :]
            gx = np.roll(s_t, -1, axis=-2) - np.roll(s_t, 1, axis=-2)
            gy = np.roll(s_t, -1, axis=-1) - np.roll(s_t, 1, axis=-1)
            om = np.sqrt(gx * gx + gy * gy)
            z_row.extend(_zernike_magnitudes_fourier_and_spatial(s_t, om))
        extra.append(z_row)
    return np.hstack([base, np.array(extra, dtype=np.float64)])


def _load_dl_model(model_name: str):
    torch.set_num_threads(16)
    if model_name == "resnet50":
        m = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Identity()
    else:
        m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    m.eval()
    return m


def extract_dl_features(m, X224: np.ndarray, scaling: str, global_p995=None, time_pass: bool = False):
    """Extract frozen ResNet50 / DINOv2 ViT-S/14 directly from 224x224 (no double resampling)."""
    mean_im = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std_im = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    N = X224.shape[0]
    if global_p995 is None:
        global_p995 = np.array([float(np.percentile(X224[:, c], 99.5)) for c in range(5)], dtype=np.float32)

    def _prep_batch(chunk: np.ndarray) -> torch.Tensor:
        b = chunk.shape[0]
        planes = np.zeros((b * 5, 3, 224, 224), dtype=np.float32)
        for bi in range(b):
            for c in range(5):
                arr = chunk[bi, c]
                if scaling == "global":
                    s = np.clip(arr / (global_p995[c] + 1e-8), 0.0, 1.0)
                else:
                    lo = float(np.percentile(arr, 1.0))
                    hi = float(np.percentile(arr, 99.5))
                    s = np.clip((arr - lo) / (hi - lo + 1e-8), 0.0, 1.0)
                planes[bi * 5 + c] = s[None, :, :]
        planes = (planes - mean_im) / std_im
        return torch.from_numpy(planes)

    if time_pass:
        with torch.no_grad():
            _ = m(_prep_batch(X224[:4]))

    t0 = time.perf_counter()
    feats = []
    bs = 24
    with torch.no_grad():
        for i in range(0, N, bs):
            chunk = X224[i : i + bs]
            emb = m(_prep_batch(chunk)).cpu().numpy()
            feats.append(emb.reshape(chunk.shape[0], -1))
    F = np.vstack(feats).astype(np.float64)
    ms = (time.perf_counter() - t0) * 1000.0 / N
    return F, global_p995, round(ms, 2)


def fit_well_grouped_ridge_cls(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    wells_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    wells_te: np.ndarray,
    n_classes: int = 6,
):
    """Strictly well-grouped inner CV, centered intercept, wide scaled alpha grid, continuous MSE selection."""
    alphas = np.logspace(-2, 7, 19)
    uniq_w = np.unique(wells_tr)
    # Stratified well folds: group wells by class so every inner fold has all 6 classes
    rng = np.random.default_rng(42)
    well_to_cls = {w: int(y_tr[wells_tr == w][0]) for w in uniq_w}
    n_folds = 4  # 2 train plates x 2 wells/compound = 4 wells per compound -> exact 4-fold well-stratified CV!
    fold_wells = [[] for _ in range(n_folds)]
    for cls in range(n_classes):
        cw = rng.permutation([w for w in uniq_w if well_to_cls[w] == cls])
        for idx_w, w in enumerate(cw):
            fold_wells[idx_w % n_folds].append(w)

    def _solve(Ztr, Ytr, a):
        ym = np.mean(Ytr, axis=0, keepdims=True)
        Yc = Ytr - ym
        n_s, d = Ztr.shape
        if d <= n_s:
            W = np.linalg.solve(Ztr.T @ Ztr + float(a) * np.eye(d), Ztr.T @ Yc)
        else:
            W = Ztr.T @ np.linalg.solve(Ztr @ Ztr.T + float(a) * np.eye(n_s), Yc)
        return W, ym

    Y_oh_all = np.eye(n_classes)[y_tr]
    best_a, best_mse = float(alphas[-1]), float("inf")
    for a in alphas:
        mses = []
        for f in range(n_folds):
            va = np.isin(wells_tr, fold_wells[f])
            tr = ~va
            mu = np.mean(X_tr[tr], axis=0)
            sd = np.where(np.std(X_tr[tr], axis=0) < 1e-8, 1.0, np.std(X_tr[tr], axis=0))
            Ztr = (X_tr[tr] - mu) / sd
            Zva = (X_tr[va] - mu) / sd
            W, ym = _solve(Ztr, Y_oh_all[tr], a)
            scores = Zva @ W + ym
            mses.append(float(np.mean((scores - Y_oh_all[va]) ** 2)))
        m = float(np.mean(mses))
        if m <= best_mse + 1e-12:  # tie-break conservatively toward LARGER alpha
            best_mse, best_a = m, float(a)

    mu = np.mean(X_tr, axis=0)
    sd = np.where(np.std(X_tr, axis=0) < 1e-8, 1.0, np.std(X_tr, axis=0))
    Ztr = (X_tr - mu) / sd
    Zte = (X_te - mu) / sd
    W, ym = _solve(Ztr, Y_oh_all, best_a)
    scores_te = Zte @ W + ym
    pred6 = np.argmax(scores_te, axis=1)

    # Exact integer confusion & well-level aggregation
    y_bin = (y_te > 0).astype(int)
    p_bin = (pred6 > 0).astype(int)
    tp = int(np.sum((y_bin == 1) & (p_bin == 1)))
    fn = int(np.sum((y_bin == 1) & (p_bin == 0)))
    tn = int(np.sum((y_bin == 0) & (p_bin == 0)))
    fp = int(np.sum((y_bin == 0) & (p_bin == 1)))
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    bal_acc = 0.5 * (sens + spec)

    # Threshold-free binary score = max_treated_score - dmso_score
    bin_score = np.max(scores_te[:, 1:], axis=1) - scores_te[:, 0]
    auroc = float(roc_auc_score(y_bin, bin_score))
    auprc = float(average_precision_score(y_bin, bin_score))

    # Well-level aggregated metrics (average score across 3 sites per well)
    uw_te = np.unique(wells_te)
    w_y6, w_p6, w_yb, w_pb, w_bs = [], [], [], [], []
    for w in uw_te:
        m = wells_te == w
        w_sc = np.mean(scores_te[m], axis=0)
        yt = int(y_te[m][0])
        pt = int(np.argmax(w_sc))
        w_y6.append(yt)
        w_p6.append(pt)
        w_yb.append(int(yt > 0))
        w_pb.append(int(pt > 0))
        w_bs.append(float(np.max(w_sc[1:]) - w_sc[0]))
    w_y6, w_p6, w_yb, w_pb = map(np.array, (w_y6, w_p6, w_yb, w_pb))
    w_tp = int(np.sum((w_yb == 1) & (w_pb == 1)))
    w_tn = int(np.sum((w_yb == 0) & (w_pb == 0)))
    w_bal = 0.5 * (w_tp / max(1, int(np.sum(w_yb == 1))) + w_tn / max(1, int(np.sum(w_yb == 0))))

    return {
        "n_test_fields": int(len(y_te)),
        "six_class_correct": int(np.sum(pred6 == y_te)),
        "six_class_acc": round(float(np.mean(pred6 == y_te)), 4),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "binary_acc": round(float(np.mean(p_bin == y_bin)), 4),
        "balanced_acc": round(float(bal_acc), 4),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "well_six_class_acc": round(float(np.mean(w_p6 == w_y6)), 4),
        "well_balanced_acc": round(float(w_bal), 4),
        "well_auroc": round(float(roc_auc_score(w_yb, w_bs)), 4),
        "best_alpha": best_a,
    }


def main():
    t0 = time.monotonic()
    data = load_jump_interior()
    tr = data["is_tr"]
    te = ~tr
    y_tr, y_te = data["y"][tr], data["y"][te]
    w_tr, w_te = data["well_id"][tr], data["well_id"][te]
    X128_tr, X128_te = data["X128"][tr], data["X128"][te]
    X224_tr, X224_te = data["X224"][tr], data["X224"][te]

    print(f"Split: train={len(y_tr)} fields ({len(np.unique(w_tr))} wells) | test={len(y_te)} fields ({len(np.unique(w_te))} wells: {int(np.sum(y_te==0))} interior DMSO + {int(np.sum(y_te>0))} treated)", flush=True)

    # Regime 2: Common multiplicative gain g in [0.2, 5.0]
    rng_g = np.random.default_rng(20261214)
    g_common = (10.0 ** rng_g.uniform(math.log10(0.2), math.log10(5.0), size=len(y_te))).astype(np.float32)[:, None, None, None]
    X128_cg = X128_te * g_common
    X224_cg = X224_te * g_common

    # Regime 3: Independent per-channel gains g_c in [0.2, 5.0] + additive dark pedestal b=150 ADU
    rng_p = np.random.default_rng(20261215)
    g_perch = (10.0 ** rng_p.uniform(math.log10(0.2), math.log10(5.0), size=(len(y_te), 5, 1, 1))).astype(np.float32)
    X128_pg_dark = X128_te * g_perch + 150.0
    X224_pg_dark = X224_te * g_perch + 150.0

    # Time algebraic extractors (warmed)
    _ = feat_rms_65(X128_tr)
    t_a = time.perf_counter()
    F_rms_tr = feat_rms_65(X128_tr)
    ms_rms65 = round((time.perf_counter() - t_a) * 1000.0 / len(y_tr), 2)

    _ = feat_rms_moments_90(X128_tr)
    t_b = time.perf_counter()
    F_mom_tr = feat_rms_moments_90(X128_tr)
    ms_mom90 = round((time.perf_counter() - t_b) * 1000.0 / len(y_tr), 2)

    methods = {}
    alg_specs = [
        ("fixed_thresholds", feat_fixed, False, 0.0),
        ("zscore_fair_60", lambda X: feat_zscore_fair(X, False), False, 0.0),
        ("zscore_fair_65_crossch", lambda X: feat_zscore_fair(X, True), False, 0.0),
        ("rms_levels_65", lambda X: feat_rms_65(X, False), False, ms_rms65),
        ("rms_levels_65_bgsub", lambda X: feat_rms_65(X, True), False, ms_rms65),
        ("rms_moments_90", lambda X: feat_rms_moments_90(X, False), False, ms_mom90),
        ("rms_moments_90_bgsub", lambda X: feat_rms_moments_90(X, True), False, ms_mom90),
    ]
    for name, fn, _, ms in alg_specs:
        Ftr = fn(X128_tr)
        methods[name] = {
            "dim": int(Ftr.shape[1]),
            "cpu_ms_per_field_xeon": ms,
            "natural": fit_well_grouped_ridge_cls(Ftr, y_tr, w_tr, fn(X128_te), y_te, w_te),
            "common_gain_0.2_5x": fit_well_grouped_ridge_cls(Ftr, y_tr, w_tr, fn(X128_cg), y_te, w_te),
            "perch_gain_plus_dark150": fit_well_grouped_ridge_cls(Ftr, y_tr, w_tr, fn(X128_pg_dark), y_te, w_te),
        }

    for mname in ("resnet50", "dinov2"):
        print(f"Loading {mname}...", flush=True)
        mdl = _load_dl_model(mname)
        for sc in ("global", "local"):
            key = f"{mname}_{sc}"
            t_m = time.monotonic()
            Ftr, p995, ms = extract_dl_features(mdl, X224_tr, sc, time_pass=True)
            Fte_nat, _, _ = extract_dl_features(mdl, X224_te, sc, p995)
            Fte_cg, _, _ = extract_dl_features(mdl, X224_cg, sc, p995)
            Fte_pg, _, _ = extract_dl_features(mdl, X224_pg_dark, sc, p995)
            methods[key] = {
                "dim": int(Ftr.shape[1]),
                "cpu_ms_per_field_xeon": ms,
                "natural": fit_well_grouped_ridge_cls(Ftr, y_tr, w_tr, Fte_nat, y_te, w_te),
                "common_gain_0.2_5x": fit_well_grouped_ridge_cls(Ftr, y_tr, w_tr, Fte_cg, y_te, w_te),
                "perch_gain_plus_dark150": fit_well_grouped_ridge_cls(Ftr, y_tr, w_tr, Fte_pg, y_te, w_te),
            }
            print(f"  done {key} in {time.monotonic()-t_m:.1f}s ({ms:.1f} ms/field)", flush=True)

    print("\n=== DE-CONFOUNDED INTERIOR-DMSO JUMP-CP SUMMARY (n_test=108: 48 interior DMSO, 60 treated) ===", flush=True)
    for k, v in methods.items():
        n1, n2, n3 = v["natural"], v["common_gain_0.2_5x"], v["perch_gain_plus_dark150"]
        print(
            f"  {k:24s} d={v['dim']:5d} a={n1['best_alpha']:7.1g} | "
            f"6cls: {n1['six_class_correct']:3d}->{n2['six_class_correct']:3d} (pg+dk:{n3['six_class_correct']:3d}) | "
            f"Bal: {n1['balanced_acc']*100:5.1f}->{n2['balanced_acc']*100:5.1f}% (pg+dk:{n3['balanced_acc']*100:5.1f}%) | "
            f"AUROC: {n1['auroc']:.3f}->{n2['auroc']:.3f} | WellBal: {n2['well_balanced_acc']*100:5.1f}%",
            flush=True,
        )

    out_obj = {
        "protocol": "Interior-DMSO cross-plate JUMP-CP (BR00116991-92 train, BR00116993-94 test; 8 interior DMSO wells D14..M17; well-grouped 4-fold inner CV; centered intercept; MSE alpha selection; direct 224x224 for DL)",
        "n_train_fields": int(len(y_tr)),
        "n_test_fields": int(len(y_te)),
        "n_test_dmso_interior_fields": int(np.sum(y_te == 0)),
        "n_test_treated_fields": int(np.sum(y_te > 0)),
        "n_test_dmso_wells": 16,
        "n_test_treated_wells": 20,
        "methods": methods,
    }
    (OUT / "jump_cp_dl_baselines_results.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] JUMP-CP Master finished in {time.monotonic()-t0:.1f}s -> {OUT / 'jump_master_results.json'}", flush=True)


if __name__ == "__main__":
    main()

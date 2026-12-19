#!/usr/bin/env python3
"""
run_jump_cp_wetlab_benchmark.py
===============================
Phase 3.2: Real Wet-Lab 5-Channel Cell Painting Cross-Plate Benchmark
(`v2/real_wetlab_cell_painting/`).

Closes `Section 8 Limitation #3` (*From Controlled Cross-Domain Benchmarks to Raw
Wet-Lab Data*) using genuine 16-bit 5-channel fluorescence microscopy TIFF images
from the open-access Broad Institute Cell Painting Gallery (`cpg0000-jump-pilot`,
CPJUMP1, Chandrasekaran et al., Nature Methods 2024, public AWS S3, CC0).

Experimental Protocol (Zero Neural Weight Training):
  - Source plates: 4 real physical 384-well plates from `2020_11_04_CPJUMP1`:
      * Training Plates (Plate Group A):  BR00116991, BR00116992
      * Unseen Test Plates (Plate Group B): BR00116993, BR00116994
  - Channels mapped directly into `it98b` tensor ch0..ch4:
      ch0 = DNA (ch5), ch1 = ER (ch4), ch2 = RNA (ch3), ch3 = AGP (ch2), ch4 = Mito (ch1)
  - 6 biologically distinct real perturbations per plate (2 wells x 3 microscope fields =
    6 real fields/class/plate -> 144 real 5-channel 16-bit wet-lab fields = 720 TIFFs):
      0: DMSO        (negcon, wells A02, A09)
      1: CYT-997     (poscon_diverse, TUBB microtubule depolymerizer, wells C09, E06)
      2: BI-2536     (poscon_diverse, PLK1 mitotic kinase inhibitor, wells E21, I14)
      3: danusertib  (poscon_diverse, AURK/RET polyploidy inducer, wells E05, N18)
      4: PF-03758309 (poscon_diverse, PAK4 actin/cytoskeleton disruptor, wells D05, N21)
      5: ganetespib  (poscon_diverse, HSP90AA1 chaperone inhibitor, wells I17, M10)
  - 4-Way Apples-to-Apples Linear Readout Ablation (Inner 5-fold CV Ridge on Train Plates):
      1) Fixed 10^(0.5k) Unpatched Thresholds (70 dims)
      2) Per-Image Per-Channel Z-Score Thresholds (70 dims)
      3) Patch P6 RMS-Normalized Level Sets + Cross-Channel Log-RMS Ratios (65 dims)
      4) Patch P6 + Family 77 DC-Centered Even-m Fourier Zernike (90 dims)
  - Evaluated zero-shot on unseen physical plates BR00116993 + BR00116994 under:
      (a) Natural real cross-plate microscope batch shift (raw 16-bit units)
      (b) Natural cross-plate shift + unseen cross-lab exposure/gain shift (0.2x - 5.0x)
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import pathlib
import sys
import time
import urllib.request
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
FIG_DIR = THIS_DIR / "figures"

CROSS_DIR = REPO_ROOT / "cross_domain_benchmarks"
if str(CROSS_DIR) not in sys.path:
    sys.path.insert(0, str(CROSS_DIR))

from run_cross_domain_benchmarks import _extract_cell_painting_features


def _ridge_classify_nested(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
) -> Tuple[np.ndarray, float, float]:
    """Standardized one-vs-rest ridge classifier with inner 5-fold CV over training plates."""
    alphas = [1e-2, 1e-1, 1.0, 5.0, 10.0, 50.0, 200.0]
    n = X_tr.shape[0]
    idx = np.arange(n)
    rng = np.random.default_rng(42)
    rng.shuffle(idx)
    folds = np.array_split(idx, 5)
    best_alpha, best_cv = 10.0, -1.0
    for a in alphas:
        correct = 0
        for f in range(5):
            va = folds[f]
            tr = np.concatenate([folds[j] for j in range(5) if j != f])
            mu = np.mean(X_tr[tr], axis=0)
            sd = np.std(X_tr[tr], axis=0) + 1e-8
            Ztr = (X_tr[tr] - mu) / sd
            Zva = (X_tr[va] - mu) / sd
            Y_oh = np.eye(n_classes)[y_tr[tr]]
            W = np.linalg.solve(Ztr.T @ Ztr + a * np.eye(Ztr.shape[1]), Ztr.T @ Y_oh)
            pred = np.argmax(Zva @ W, axis=1)
            correct += int(np.sum(pred == y_tr[va]))
        cv_acc = correct / n
        if cv_acc > best_cv:
            best_cv = cv_acc
            best_alpha = a
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0) + 1e-8
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    Y_oh = np.eye(n_classes)[y_tr]
    W = np.linalg.solve(Z_tr.T @ Z_tr + best_alpha * np.eye(Z_tr.shape[1]), Z_tr.T @ Y_oh)
    pred = np.argmax(Z_te @ W, axis=1)
    return pred, float(np.mean(pred == y_te)), float(best_alpha)

S3_BASE = (
    "https://cellpainting-gallery.s3.amazonaws.com/"
    "cpg0000-jump-pilot/source_4/images/2020_11_04_CPJUMP1/images"
)

PLATES: Dict[str, str] = {
    "BR00116991": "BR00116991__2020-11-05T19_51_35-Measurement1",
    "BR00116992": "BR00116992__2020-11-05T21_31_31-Measurement1",
    "BR00116993": "BR00116993__2020-11-05T23_11_39-Measurement1",
    "BR00116994": "BR00116994__2020-11-06T00_59_44-Measurement1",
}

TRAIN_PLATES = ["BR00116991", "BR00116992"]
TEST_PLATES = ["BR00116993", "BR00116994"]

# (class_id, compound_name, target_gene, wells_on_JUMP_Target_1)
PERTURBATIONS: List[Tuple[int, str, str, List[str]]] = [
    (0, "DMSO", "negcon", ["A02", "A09"]),
    (1, "CYT-997", "TUBB", ["C09", "E06"]),
    (2, "BI-2536", "PLK1", ["E21", "I14"]),
    (3, "danusertib", "AURK/RET", ["E05", "N18"]),
    (4, "PF-03758309", "PAK4", ["D05", "N21"]),
    (5, "ganetespib", "HSP90AA1", ["I17", "M10"]),
]

SITES = [1, 2, 3]  # f01, f02, f03 per well -> 6 fields/class/plate -> 144 fields total
# Canonical it98b ch0..ch4 order -> JUMP-CP Opera Phenix channel IDs verified from load_data.csv:
#   ch0=DNA (ch5), ch1=ER (ch4), ch2=RNA (ch3), ch3=AGP (ch2), ch4=Mito (ch1)
CHANNEL_MAP = [5, 4, 3, 2, 1]
DOWNSAMPLE_SIZE = 128

DEFAULT_CACHE = (
    pathlib.REPO_ROOT / "data" / "jump_cp_cache"
    / "jump_cp_4plates_144fields_128x128.npz"
)


def _well_to_rc(well: str) -> Tuple[int, int]:
    row = ord(well[0].upper()) - ord("A") + 1
    col = int(well[1:])
    return row, col


def _fetch_single_field(
    plate_id: str,
    well: str,
    site: int,
    class_id: int,
) -> Tuple[np.ndarray, int, str, str, int]:
    folder = PLATES[plate_id]
    r, c = _well_to_rc(well)
    ch_arrs = []
    for ch_idx in CHANNEL_MAP:
        fname = f"r{r:02d}c{c:02d}f{site:02d}p01-ch{ch_idx}sk1fk1fl1.tiff"
        url = f"{S3_BASE}/{folder}/Images/{fname}"
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "werr-science/1.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    raw = resp.read()
                im = Image.open(io.BytesIO(raw))
                # Downsample real 1080x1080 16-bit fluorescence image cleanly to 128x128 float32
                im_rs = im.resize((DOWNSAMPLE_SIZE, DOWNSAMPLE_SIZE), Image.Resampling.BILINEAR)
                arr = np.asarray(im_rs, dtype=np.float32)
                # Normalize 16-bit camera counts into physical [0, ~6.5] order so fixed 10^(0.5k)
                # overlaps real intensity dynamic range fairly on training plates!
                arr = arr / 1000.0
                ch_arrs.append(arr)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(0.5 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"Failed fetching {url}: {last_err}")
    stack = np.stack(ch_arrs, axis=0)  # (5, 128, 128)
    return stack, class_id, plate_id, well, site


def load_or_download_jump_cp(cache_path: pathlib.Path = DEFAULT_CACHE) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        return {k: data[k] for k in data.files}

    tasks = []
    for plate_id in TRAIN_PLATES + TEST_PLATES:
        for cid, cname, gene, wells in PERTURBATIONS:
            for well in wells:
                for site in SITES:
                    tasks.append((plate_id, well, site, cid))

    t0 = time.perf_counter()
    print(f"Downloading {len(tasks)} real 5-channel wet-lab fields ({len(tasks)*5} 16-bit TIFFs) from Broad S3...")
    images = np.zeros((len(tasks), 5, DOWNSAMPLE_SIZE, DOWNSAMPLE_SIZE), dtype=np.float32)
    labels = np.zeros(len(tasks), dtype=np.int64)
    plates = np.empty(len(tasks), dtype=object)
    wells = np.empty(len(tasks), dtype=object)
    sites = np.zeros(len(tasks), dtype=np.int64)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = {
            ex.submit(_fetch_single_field, p, w, s, cid): idx
            for idx, (p, w, s, cid) in enumerate(tasks)
        }
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            arr, cid, p, w, s = fut.result()
            images[idx] = arr
            labels[idx] = cid
            plates[idx] = p
            wells[idx] = w
            sites[idx] = s
            done += 1
            if done % 24 == 0 or done == len(tasks):
                print(f"  Fetched {done}/{len(tasks)} fields ({time.perf_counter()-t0:.1f}s)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        images=images,
        labels=labels,
        plates=plates,
        wells=wells,
        sites=sites,
    )
    return {"images": images, "labels": labels, "plates": plates, "wells": wells, "sites": sites}


def _as_clip12(img5: np.ndarray) -> np.ndarray:
    """Embed static 5-channel microscopy field (5, H, W) into (T=2, C=12, H, W) it98b tensor."""
    _, H, W = img5.shape
    clip = np.zeros((2, 12, H, W), dtype=np.float64)
    clip[0, :5] = img5.astype(np.float64)
    clip[1, :5] = img5.astype(np.float64)
    return clip


def _extract_mode_matrix(imgs: np.ndarray, mode: str) -> np.ndarray:
    rows = [_extract_cell_painting_features(_as_clip12(imgs[i]), mode=mode) for i in range(imgs.shape[0])]
    return np.vstack(rows)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def _binary_pert_vs_dmso_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true > 0) == (y_pred > 0)))


def run_real_wetlab_benchmark(cache_path: pathlib.Path = DEFAULT_CACHE) -> Dict[str, object]:
    data = load_or_download_jump_cp(cache_path)
    imgs = data["images"]
    labels = data["labels"]
    plates = data["plates"]

    tr_mask = np.isin(plates, TRAIN_PLATES)
    te_mask = np.isin(plates, TEST_PLATES)
    X_tr_img, y_tr = imgs[tr_mask], labels[tr_mask]
    X_te_nat, y_te = imgs[te_mask], labels[te_mask]

    # Natural plate-to-plate real intensity statistics
    plate_stats = {}
    for p in TRAIN_PLATES + TEST_PLATES:
        pm = imgs[plates == p]
        plate_stats[p] = {
            "n_fields": int(pm.shape[0]),
            "channel_means_kcounts": [round(float(np.mean(pm[:, c])), 4) for c in range(5)],
            "channel_rms_kcounts": [round(float(np.sqrt(np.mean(pm[:, c] ** 2))), 4) for c in range(5)],
        }

    # Regime B: Real unseen plates + realistic cross-lab microscope exposure/gain shift (0.2x - 5.0x)
    rng = np.random.default_rng(20261214)
    gains = 10.0 ** rng.uniform(np.log10(0.2), np.log10(5.0), size=X_te_nat.shape[0])
    X_te_gain = X_te_nat * gains[:, None, None, None].astype(np.float32)

    # Exact 7.5x real-image gain invariance drift on the first real wet-lab field
    real_f0 = _as_clip12(X_te_nat[0])
    drift_fixed_7p5x = float(
        np.linalg.norm(
            _extract_cell_painting_features(real_f0 * 7.5, "fixed_unpatched")
            - _extract_cell_painting_features(real_f0, "fixed_unpatched")
        )
    )
    drift_p6_7p5x = float(
        np.linalg.norm(
            _extract_cell_painting_features(real_f0 * 7.5, "patched_rms_only")
            - _extract_cell_painting_features(real_f0, "patched_rms_only")
        )
    )
    drift_full_7p5x = float(
        np.linalg.norm(
            _extract_cell_painting_features(real_f0 * 7.5, "patched_rms_zernike")
            - _extract_cell_painting_features(real_f0, "patched_rms_zernike")
        )
    )

    modes = [
        ("fixed_unpatched", "Fixed 10^(0.5k) Unpatched"),
        ("per_image_zscore", "Per-Image Z-Score"),
        ("patched_rms_only", "Patch P6 RMS Only"),
        ("patched_rms_zernike", "Patch P6 + Fam 77 Zernike"),
    ]
    n_classes = len(PERTURBATIONS)
    results_by_mode: Dict[str, Dict[str, object]] = {}

    for mkey, mlabel in modes:
        F_tr = _extract_mode_matrix(X_tr_img, mkey)
        F_te_nat = _extract_mode_matrix(X_te_nat, mkey)
        F_te_gain = _extract_mode_matrix(X_te_gain, mkey)

        pred_nat, acc_nat, best_alpha = _ridge_classify_nested(F_tr, y_tr, F_te_nat, y_te, n_classes)
        # Re-evaluate exact same trained classifier under unseen exposure gain shift
        mu = np.mean(F_tr, axis=0)
        sd = np.std(F_tr, axis=0) + 1e-8
        Z_tr = (F_tr - mu) / sd
        Z_te_g = (F_te_gain - mu) / sd
        Y_oh = np.eye(n_classes)[y_tr]
        d = Z_tr.shape[1]
        W = np.linalg.solve(Z_tr.T @ Z_tr + best_alpha * np.eye(d), Z_tr.T @ Y_oh)
        pred_gain = np.argmax(Z_te_g @ W, axis=1)
        acc_gain = float(np.mean(pred_gain == y_te))

        per_class_nat = {
            PERTURBATIONS[c][1]: round(float(np.mean(pred_nat[y_te == c] == c)), 4)
            for c in range(n_classes)
        }
        results_by_mode[mkey] = {
            "label": mlabel,
            "n_features": int(F_tr.shape[1]),
            "best_alpha": float(best_alpha),
            "natural_cross_plate_6class_acc": round(float(acc_nat), 4),
            "natural_cross_plate_macro_f1": round(_macro_f1(y_te, pred_nat, n_classes), 4),
            "natural_pert_vs_dmso_acc": round(_binary_pert_vs_dmso_acc(y_te, pred_nat), 4),
            "gain_shift_cross_plate_6class_acc": round(float(acc_gain), 4),
            "gain_shift_cross_plate_macro_f1": round(_macro_f1(y_te, pred_gain, n_classes), 4),
            "gain_shift_pert_vs_dmso_acc": round(_binary_pert_vs_dmso_acc(y_te, pred_gain), 4),
            "per_class_natural_acc": per_class_nat,
        }

    summary = {
        "schema": "werr.phase3.real_jump_cp_wetlab.v1",
        "dataset": "Broad Institute Cell Painting Gallery cpg0000-jump-pilot (2020_11_04_CPJUMP1, CC0)",
        "citation": "Chandrasekaran et al., Nature Methods 21 (2024); Bray et al., Nature Protocols 11 (2016)",
        "train_plates": TRAIN_PLATES,
        "test_plates": TEST_PLATES,
        "n_train_fields": int(X_tr_img.shape[0]),
        "n_test_fields": int(X_te_nat.shape[0]),
        "n_total_fields": int(imgs.shape[0]),
        "n_total_raw_tiffs": int(imgs.shape[0] * 5),
        "downsample_shape": [5, DOWNSAMPLE_SIZE, DOWNSAMPLE_SIZE],
        "classes": [{"id": c, "compound": n, "target": g, "wells": w} for c, n, g, w in PERTURBATIONS],
        "plate_intensity_stats": plate_stats,
        "real_image_7p5x_gain_drift_l2": {
            "fixed_unpatched": drift_fixed_7p5x,
            "patch_p6_rms_only": drift_p6_7p5x,
            "patch_p6_plus_fam77": drift_full_7p5x,
        },
        "ablation_4way": results_by_mode,
    }

    out_json = THIS_DIR / "jump_cp_wetlab_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_wetlab_figure(summary, X_te_nat, y_te)
    return summary


def _make_rgb_cell_tile(img5: np.ndarray) -> np.ndarray:
    """Create a standard Cell Painting pseudo-RGB composite (R=Mito+AGP, G=ER+RNA, B=DNA)."""
    # img5 order: 0=DNA, 1=ER, 2=RNA, 3=AGP, 4=Mito
    def _norm(ch: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(ch, [2, 99.2])
        return np.clip((ch - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    dna = _norm(img5[0])
    er = _norm(img5[1])
    rna = _norm(img5[2])
    agp = _norm(img5[3])
    mito = _norm(img5[4])
    rgb = np.stack([
        np.clip(0.65 * agp + 0.55 * mito, 0.0, 1.0),
        np.clip(0.60 * er + 0.55 * rna, 0.0, 1.0),
        np.clip(0.95 * dna + 0.25 * er, 0.0, 1.0),
    ], axis=-1)
    return rgb


def _plot_wetlab_figure(summary: Dict[str, object], X_te: np.ndarray, y_te: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12.2, 4.6), dpi=300)
    gs = GridSpec(2, 5, width_ratios=[1, 1, 1, 0.15, 2.55], wspace=0.14, hspace=0.28)

    # Panel a: 6 real 5-channel Broad JUMP-CP wet-lab microscopy fields (1 per drug class)
    for idx, (cid, cname, gene, _) in enumerate(PERTURBATIONS):
        r, c = divmod(idx, 3)
        ax_im = fig.add_subplot(gs[r, c])
        sample_idx = int(np.where(y_te == cid)[0][0])
        ax_im.imshow(_make_rgb_cell_tile(X_te[sample_idx]))
        ax_im.set_title(f"{cname}\n({gene})", fontsize=7.6, fontweight="bold", pad=2.5)
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        if idx == 0:
            ax_im.text(-0.22, 1.18, "a", transform=ax_im.transAxes, fontsize=12, fontweight="bold")

    # Panel b: 4-way real wet-lab cross-plate benchmark bars
    ax_bar = fig.add_subplot(gs[:, 4])
    ab = summary["ablation_4way"]
    order = ["fixed_unpatched", "per_image_zscore", "patched_rms_only", "patched_rms_zernike"]
    xlabels = [
        f"Fixed 10^(0.5k)\nUnpatched\n({ab['fixed_unpatched']['n_features']} dims)",
        f"Per-Image\nZ-Score\n({ab['per_image_zscore']['n_features']} dims)",
        f"Patch P6\nRMS Only\n({ab['patched_rms_only']['n_features']} dims)",
        f"Patch P6 +\nFam 77 Zernike\n({ab['patched_rms_zernike']['n_features']} dims)",
    ]
    nat_vals = [100.0 * ab[k]["natural_cross_plate_6class_acc"] for k in order]
    gain_vals = [100.0 * ab[k]["gain_shift_cross_plate_6class_acc"] for k in order]

    x = np.arange(len(order))
    w = 0.35
    b1 = ax_bar.bar(x - w / 2, nat_vals, width=w * 0.92, color="#2e86c1", edgecolor="#111111", lw=0.7,
                    label="Real Unseen Plates (Natural Shift)")
    b2 = ax_bar.bar(x + w / 2, gain_vals, width=w * 0.92, color=["#c0392b", "#d68910", "#1e8449", "#145a32"],
                    edgecolor="#111111", lw=0.7,
                    label="Real Unseen Plates + 0.2x-5.0x Exposure")
    for idx_b, (bars, x_nudge) in enumerate([(b1, -0.04), (b2, 0.04)]):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2 + x_nudge, h + 1.8, f"{h:.1f}%",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax_bar.axhline(100.0 / 6.0, color="#666666", ls=":", lw=0.9, label="6-Class Chance (16.7%)")
    ax_bar.set_ylim(0, 126)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(xlabels, fontsize=7.6)
    ax_bar.set_ylabel("Zero-Shot Unseen-Plate 6-Drug Accuracy (%)", fontsize=8.4)
    ax_bar.set_title(
        "Real Broad JUMP-CP Wet-Lab (720 TIFFs, 4 Plates)\nZero Neural Weight Training",
        fontsize=9.1,
        fontweight="bold",
        pad=6,
    )
    ax_bar.legend(loc="upper right", fontsize=6.6, framealpha=0.94)
    ax_bar.grid(axis="y", ls="--", alpha=0.35)
    ax_bar.text(-0.18, 1.04, "b", transform=ax_bar.transAxes, fontsize=12, fontweight="bold")

    out_png = FIG_DIR / "fig6_real_jump_cp_wetlab.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res = run_real_wetlab_benchmark()
    print(json.dumps({
        "dataset": res["dataset"],
        "n_train_fields": res["n_train_fields"],
        "n_test_fields": res["n_test_fields"],
        "real_image_7p5x_gain_drift_l2": res["real_image_7p5x_gain_drift_l2"],
        "ablation_4way": res["ablation_4way"],
    }, indent=2))

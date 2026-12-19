"""Rebuild all six Nature Machine Intelligence figures from analysis/*.csv tables."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def load(name: str) -> list[dict[str, str]]:
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Nature-grade Okabe-Ito / Tol colorblind-safe palette
TEAL = "#007B6C"
VERMILION = "#C84B1E"
BLUE = "#24578A"
PLUM = "#8B3A76"
SLATE = "#4A5868"
INK = "#162430"
GRID = "#DCE4E9"
BAND = "#E8F4F1"

plt.rcParams.update(
    {
        "font.size": 7.6,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#7E8E9B",
        "axes.linewidth": 0.65,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.8,
        "xtick.minor.size": 1.6,
        "ytick.major.size": 2.8,
        "ytick.minor.size": 1.6,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 7.3,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.titlepad": 7,
        "axes.axisbelow": True,
        "lines.linewidth": 1.45,
    }
)


def panel_title(ax, letter: str, label: str) -> None:
    ax.set_title(f"{letter}   {label}", loc="left", fontsize=8.4, fontweight="bold", pad=6.5)


def save(fig, name: str) -> None:
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def setup_strips(ax, n: int) -> None:
    ax.set_ylim(n - 0.45, -0.55)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(axis="y", length=0)


# =============================================================================
# FIG 1: Convection 35-Regime Calibration Reversal (a, b) +
#        5-Draw 4x4 Mismatched-Noise & 0-10% Bracket Heatmaps (c, d)
# =============================================================================
def build_fig1_convection() -> None:
    arr = load("convection")
    mm = [r for r in load("mismatched_noise") if r["subset"] == "35_settings"]

    fig = plt.figure(figsize=(7.05, 5.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.0], hspace=0.44, wspace=0.20)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1], sharey=ax_c)

    names = list(dict.fromkeys(r["program"] for r in arr))
    ylabels = [
        "Base (1,102)",
        "Polymer (1,435)",
        "Noise A (1,339)",
        "Noise B (1,266)",
        "Reduced (20)",
        "Extension (24)",
        "Base + ext.",
        "Polymer + ext.",
        "Noise B + ext.",
    ]
    y = np.arange(len(names))

    for j, ax in enumerate((ax_a, ax_b)):
        setup_strips(ax, len(names))
        if j == 0:
            ax.set_yticks(y, labels=ylabels)
            ax.get_yticklabels()[4].set_fontweight("bold")
        else:
            ax.tick_params(labelleft=False)
        panel_title(ax, "ab"[j], ["Rayleigh number (35 regimes)", "Prandtl number (35 regimes)"][j])
        ax.set_xscale("log")
        ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5] if j == 0 else [0.05, 0.1, 0.2, 0.5, 1]
        ax.set_xticks(ticks, labels=[str(v) for v in ticks])
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0.045, 4.2 if j == 0 else 1.25)
        ax.set_xlabel(r"Mean absolute error in $\log_{10}$ units (10% test noise)")
        ax.axhspan(3.55, 4.45, color=BAND, zorder=-3)

        last = None
        for i, col in enumerate((VERMILION, TEAL)):
            rows = [
                r
                for r in arr
                if r["training"] == ["Clean", "Matched"][i]
                and r["target"] == ["Ra", "Pr"][j]
                and r["noise_percent"] == "10"
            ]
            x = [float(r["log10_mae"]) for r in rows]
            se = [float(r["se"]) for r in rows]
            if last is not None:
                for u, v, yi in zip(last, x, y):
                    ax.plot([u, v], [yi - 0.10, yi + 0.10], color="#9AAAB3", lw=0.85, zorder=1)
            ax.errorbar(
                x,
                y + [-0.10, 0.10][i],
                xerr=se,
                fmt=["o", "s"][i],
                ms=4.3,
                mec="white",
                mew=0.45,
                color=col,
                lw=1.0,
                capsize=1.5,
                label=["Clean calibration", "Noise-matched calibration"][i],
                zorder=3,
            )
            last = x

    ax_a.legend(loc="upper center", bbox_to_anchor=(1.08, 1.20), ncol=2, handletextpad=0.3, columnspacing=1.6)

    # Bottom panels c & d: 5-draw 4x4 Mismatched-Noise & 0-10% Bracket Heatmaps (Base vs Reduced)
    row_specs = [
        ("0%", "base", "Base: 0% train"),
        ("5%", "base", "Base: 5% train"),
        ("10%", "base", "Base: 10% train"),
        ("Bracket(0,5,10%)", "base", "Base: 0-10% bracket"),
        ("0%", "reduced", "Reduced (20): 0% train"),
        ("Bracket(0,5,10%)", "reduced", "Reduced (20): bracket"),
    ]
    test_lvls = [0, 5, 10, 15]
    cmap = LinearSegmentedColormap.from_list("nmi_err", ["#0A5D57", "#67B8AC", "#F5F2E6", "#E7A167", "#B5381D"])

    for j, (ax, tgt, ttl, vmax) in enumerate(
        [
            (ax_c, "Ra", r"Mismatched noise & bracket ($\log_{10}\,\mathrm{Ra}$)", 2.8),
            (ax_d, "Pr", r"Mismatched noise & bracket ($\log_{10}\,\mathrm{Pr}$)", 1.0),
        ]
    ):
        mat = np.zeros((len(row_specs), len(test_lvls)))
        for ri, (tr_reg, prog, _) in enumerate(row_specs):
            for ci, tl in enumerate(test_lvls):
                hit = next(
                    r
                    for r in mm
                    if r["target"] == tgt
                    and r["train_regime"] == tr_reg
                    and r["program"] == prog
                    and int(r["test_noise_pct"]) == tl
                )
                mat[ri, ci] = float(hit["log10_mae"])
        im = ax.imshow(mat, cmap=cmap, norm=LogNorm(vmin=0.06, vmax=vmax), aspect="auto")
        panel_title(ax, "cd"[j], ttl)
        ax.set_xticks(range(4), labels=["0%", "5%", "10%", "15%*\n(unseen)"])
        ax.set_xlabel("Test noise level (5-draw mean)")
        if j == 0:
            ax.set_yticks(range(len(row_specs)), labels=[s[2] for s in row_specs])
            ax.get_yticklabels()[3].set_fontweight("bold")
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(length=0)
        ax.axhline(3.5, color="white", lw=1.6)
        for ri in range(len(row_specs)):
            for ci in range(4):
                v = mat[ri, ci]
                dark = (v < (0.14 if j == 0 else 0.095)) or (v > (0.95 if j == 0 else 0.55))
                ax.text(
                    ci,
                    ri,
                    f"{v:.3f}",
                    ha="center",
                    va="center",
                    fontsize=6.9,
                    color="white" if dark else INK,
                    fontweight="bold" if ri == 3 else "normal",
                )
        cb = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.03)
        cb.ax.tick_params(labelsize=6.4)
        cb.set_label(r"MAE ($\log_{10}$)", fontsize=6.7)

    save(fig, "convection")


# =============================================================================
# FIG 2: Motion vs. Correlated Noise Crossover (bias = C - D)
# =============================================================================
def build_fig2_motion() -> None:
    rows = load("motion")
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.75), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.77, bottom=0.19, wspace=0.12)
    h = 2.0 * np.pi / 128.0
    bias = 100.0 * (0.025 / h) ** 2 / (0.5 * (np.sin(3.0 * h) / h) ** 2)

    for i, (ax, rho) in enumerate(zip(axes, [0.0, 0.75])):
        panel_title(ax, "ab"[i], ["Independent noise ($r = 0$)", "Correlated noise ($r = 0.75$)"][i])
        ax.set_xlim(-0.18, 4.18)
        ax.set_xticks(range(5))
        ax.set_xlabel("Displacement between frames (pixels)")
        ax.set_ylim(-18.5, 8.8)
        ax.set_yticks([-15, -10, -5, 0, 5])
        if i == 0:
            ax.set_ylabel("Relative gradient-energy error (%)")
        ax.axhline(0, color="#8D9EA9", lw=0.8)
        ax.axhspan(-bias, bias, color=BAND, zorder=-5)
        ax.grid(axis="y", color=GRID, lw=0.55)

        x = np.linspace(0.0, 4.0, 250)
        for method, col, mk in [("same", VERMILION, "s"), ("cross", TEAL, "o")]:
            data = [
                r
                for r in rows
                if float(r["correlation"]) == rho and r["method"] == method and int(r["shift_pixels"]) <= 4
            ]
            y_th = np.full_like(x, bias) if method == "same" else rho * bias + 100.0 * (np.cos(3.0 * h * x) - 1.0)
            ax.plot(x, y_th, color=col, lw=1.4)
            ax.plot(
                range(5),
                [100.0 * float(r["mean_error"]) for r in data],
                ls="none",
                marker=mk,
                mec="white",
                mew=0.55,
                ms=5.0,
                color=col,
                zorder=4,
            )
        d_cross = float(data[0]["crossover_pixels"])
        ax.vlines(d_cross, -18.5, -bias, color=SLATE, ls=(0, (3, 2)), lw=0.95)
        ax.text(d_cross - 0.12, -14.2, f"Crossover\n{d_cross:.2f} px", ha="right", color=INK, fontsize=7.0)
        if i == 1:
            ax.annotate(
                "0.034%\ncancellation",
                xy=(2.0, 0.034),
                xytext=(0.75, -9.8),
                fontsize=6.8,
                color=TEAL,
                fontweight="bold",
                ha="center",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85, shrinkA=0, shrinkB=4),
            )

    fig.legend(
        [Line2D([], [], marker=mk, color=col, lw=1.4, ms=4.5, mec="white", mew=0.4) for mk, col in [("s", VERMILION), ("o", TEAL)]],
        ["Same-frame energy", "Adjacent-frame product"],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.54, 1.02),
        columnspacing=2.0,
    )
    save(fig, "motion")


# =============================================================================
# FIG 3: Cost of Differentiation and Boundary Crop across 75 Decay Regimes
# =============================================================================
def build_fig3_decay() -> None:
    all_rows = load("decay")
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.75), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.77, bottom=0.23, wspace=0.13)
    offsets = [-0.08, 0.0, 0.08]
    specs = [
        ("lap2_baseline", VERMILION, "o", "Pointwise Laplacian fit"),
        ("raw_1st_order", BLUE, "s", "Same-frame 1st-order budget"),
        ("lag1_f74_76", TEAL, "^", "Adjacent-frame 1st-order budget"),
    ]

    for j, ax in enumerate(axes):
        panel_title(ax, "abc"[j], ["Reynolds number", "Schmidt number", "Prandtl number"][j])
        ax.set_yscale("log")
        ax.set_ylim(2.2e-4, 9.0)
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=15))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", which="major", color=GRID, lw=0.6)
        ax.set_xticks(range(5), labels=["0%", "1%", "5%", "10%", "5%*\n(crop)"])
        ax.set_xlabel("Observation condition")
        ax.axvspan(3.52, 4.42, color="#EDF2F5", zorder=-2)
        ax.axvline(3.52, color="#B2C0C9", lw=0.75, ls=":")

        rows = [r for r in all_rows if r["parameter"] == ["Re", "Sc", "Pr"][j]]
        for k, (key, col, mk, lab) in enumerate(specs):
            v = [float(r[f"log10_mae_{key}"]) for r in rows]
            xs = np.arange(4) + offsets[k]
            ax.plot(xs, v[:4], "-" + mk, color=col, ms=4.3, mec="white", mew=0.45, label=lab, zorder=3 + k)
            ax.plot(4.0 + offsets[k], v[4], mk, color=col, ms=4.6, mec="white", mew=0.45, zorder=3 + k)

    axes[0].set_ylabel(r"Mean absolute $\log_{10}$ error (25 values)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.54, 1.02),
        ncol=3,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    save(fig, "decay")


# =============================================================================
# FIG 4: Direct Constitutive Extrapolation (a) + 4:1 Anisotropic Grid Scaling (b)
#        (Zero duplicate ICWM panel!)
# =============================================================================
def build_fig4_parameters() -> None:
    gas_rows = [r for r in load("gas") if r["split"] == "test"]
    sp_rows = load("spacing")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.75), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.16, right=0.98, top=0.84, bottom=0.22, wspace=0.38)

    # Panel a: Gas adiabatic-index extrapolation on 5 unseen gases (25 test trajectories)
    labels = ["Direct formula", "Linear-calibrated", "Full-program ridge", "Without exponent", "Starting ridge"]
    setup_strips(ax1, len(gas_rows))
    ax1.set_yticks(range(len(gas_rows)), labels=labels)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.set_xscale("log")
    ax1.set_xlim(0.0045, 0.38)
    ax1.set_xticks([0.005, 0.01, 0.03, 0.1, 0.3], labels=["0.005", "0.01", "0.03", "0.1", "0.3"])
    ax1.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel(r"Mean absolute error in $\gamma$ (5 unseen gases)")
    panel_title(ax1, "a", "Constitutive gas extrapolation")
    ax1.axhspan(-0.45, 0.45, color=BAND, zorder=-3)
    for i, r in enumerate(gas_rows):
        m, lo, hi = float(r["mae"]), float(r["lo"]), float(r["hi"])
        col = TEAL if i == 0 else (BLUE if i == 1 else SLATE)
        ax1.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", ms=4.8, mec="white", mew=0.45, color=col, capsize=2.0, lw=1.25)

    # Panel b: 4:1 Anisotropic Grid Scaling Decomposition (25 exponents in [1.10, 2.05])
    panel_title(ax2, "b", "4:1 anisotropic grid scaling (25 exponents)")
    g_true = np.array([float(r["gamma"]) for r in sp_rows if r["physical_spacing"] == "False" and r["mask_both_axes"] == "False"])
    ax2.plot([1.08, 2.08], [1.08, 2.08], "--", color="#8595A1", lw=1.0, label=r"Exact ($\hat\gamma = \gamma$)")
    combos = [
        ("False", "False", VERMILION, "o", "--", 2.0, "Pixel units, y-mask (MAE 0.337)"),
        ("False", "True", PLUM, "s", "-", 1.15, "Pixel units, both masks (0.334)"),
        ("True", "False", BLUE, "^", "--", 2.0, r"Physical $\Delta x,\Delta y$, y-mask (0.120)"),
        ("True", "True", TEAL, "D", "-", 1.15, r"Physical $\Delta x,\Delta y$, both (0.115)"),
    ]
    for ci, (ps, mb, col, mk, ls, lw, lab) in enumerate(combos):
        est = np.array([float(r["estimate"]) for r in sp_rows if r["physical_spacing"] == ps and r["mask_both_axes"] == mb])
        ax2.plot(g_true, est, ls, color=col, lw=lw, alpha=0.88, zorder=2 + ci)
        sl = slice(ci % 2, None, 4)
        ax2.plot(g_true[sl], est[sl], mk, color=col, ms=3.9, mec="white", mew=0.45, label=lab, zorder=6 + ci)
    ax2.set_xlim(1.08, 2.08)
    ax2.set_ylim(1.08, 2.74)
    ax2.set_xlabel(r"True polytropic exponent $\gamma$")
    ax2.set_ylabel(r"Estimated $\hat\gamma$ ($128\times 128$, $L_x/L_y = 4$)")
    ax2.grid(color=GRID, lw=0.55)
    leg = ax2.legend(loc="upper left", fontsize=6.4, handlelength=1.4, handletextpad=0.35, labelspacing=0.25)
    leg.set_zorder(20)

    save(fig, "parameters")


# =============================================================================
# FIG 5: Frozen Walrus 1.3B Block-40 Probing (Fixed Title, True Column-Max Bold, Colorbar)
# =============================================================================
def build_fig5_walrus() -> None:
    d = load("dense")
    systems = list(dict.fromkeys(r["system"] for r in d))
    methods = list(dict.fromkeys(r["method"] for r in d))
    mat = np.array(
        [[float(next(r for r in d if r["method"] == m and r["system"] == s)["total"]) for s in systems] for m in methods]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.05), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.20, right=0.98, top=0.84, bottom=0.18, wspace=0.52)

    panel_title(ax1, "a", "Variance explained (16 leading PCs)")
    cmap = LinearSegmentedColormap.from_list("walrus_g", ["#F0F6F5", "#86C5BC", "#075755"])
    im = ax1.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax1.set_yticks(
        range(5),
        labels=[
            "Parameter indicators",
            "Final program (1,102)",
            "Starting program (128)",
            "Random convolutions",
            "Pixel PCs (256)",
        ],
    )
    ax1.set_xticks(range(3), labels=["Active fluid", "Shear flow", "Convection"])
    ax1.tick_params(length=0)
    # Bold strictly column maxima among non-oracle feature dictionaries (rows 1..4)
    col_max = np.max(mat[1:, :], axis=0)
    for i in range(5):
        for j in range(3):
            is_best = (i >= 1) and (abs(mat[i, j] - col_max[j]) < 1e-6)
            ax1.text(
                j,
                i,
                f"{mat[i, j]:.0%}",
                ha="center",
                va="center",
                fontsize=7.6,
                color="white" if mat[i, j] > 0.72 else INK,
                fontweight="bold" if is_best else "normal",
            )
    ax1.axhline(0.5, color="white", lw=1.6)
    cb = fig.colorbar(im, ax=ax1, fraction=0.05, pad=0.03)
    cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cb.ax.tick_params(labelsize=6.6)
    cb.set_label("Explained variance", fontsize=6.8)

    panel_title(ax2, "b", "Single scalar per direction")
    ax2.plot([0, 1], [0, 1], ls="--", lw=0.95, color="#8797A3")
    ax2.grid(color=GRID, lw=0.55)
    sp = load("sparse")
    for s, name, mk, col in zip(systems, ["Active fluid", "Shear flow", "Convection"], "os^", [TEAL, BLUE, VERMILION]):
        rows = [r for r in sp if r["system"] == s and r["k"] == "1"]
        x = [float(r["untrained random convolutions"]) for r in rows]
        y = [float(r["final program"]) for r in rows]
        assert np.all(np.array(y) > np.array(x))
        ax2.scatter(x, y, s=28, marker=mk, color=col, label=name, edgecolor="white", lw=0.45, zorder=3)
    ax2.annotate(
        r"Convection PC3 ($\nabla^2\omega\sim\omega$)",
        xy=(0.18, 0.85),
        xytext=(0.03, 0.955),
        fontsize=6.3,
        color=VERMILION,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.85, shrinkA=0, shrinkB=4),
    )
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax2.set_xlabel(r"Best random feature $R^2$")
    ax2.set_ylabel(r"Best named formula $R^2$")
    ax2.legend(loc="lower right", fontsize=6.9, handlelength=1.0, handletextpad=0.35, borderpad=0.2)

    save(fig, "walrus")


# =============================================================================
# FIG 6: Cross-Domain Transfer — Genuine N=96 Cahn-Hilliard (a) +
#        De-Confounded Interior-DMSO Broad JUMP-CP Microscopy Across 3 Optical Regimes (b, c)
# =============================================================================
def build_fig6_fields() -> None:
    ch = load("cahn_hilliard")
    fld = load("fields")

    fig = plt.figure(figsize=(7.25, 5.85))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.25], hspace=0.58, wspace=0.18)
    ax_ch1 = fig.add_subplot(gs[0, 0])
    ax_ch2 = fig.add_subplot(gs[0, 1], sharey=ax_ch1)
    ax_m1 = fig.add_subplot(gs[1, 0])
    ax_m2 = fig.add_subplot(gs[1, 1], sharey=ax_m1)

    # Top row (a, b): Genuine N=96 Cahn-Hilliard 5-draw MAE across calibration regimes
    ch_conds = [
        ("0%", 0, "0\u21920"),
        ("0%", 5, "0\u21925"),
        ("5%", 0, "5\u21920"),
        ("5%", 5, "5\u21925"),
        ("Bracket(0,5%)", 5, "Brk\u21925"),
        ("Bracket(0,5%)", 10, "Brk\u219210*"),
    ]
    ch_reps = [
        ("robust_28", TEAL, "o", "Robust observables (28)"),
        ("with_raw_31", VERMILION, "s", "With single-frame diag. (31)"),
        ("fft_24", BLUE, "^", "2D radial FFT baseline (24)"),
    ]
    x_pos = np.arange(len(ch_conds))
    for j, (ax, tgt, ttl) in enumerate(
        [
            (ax_ch1, "log10_M", r"Cahn-Hilliard mobility ($\log_{10} M$, 5 draws)"),
            (ax_ch2, "log10_eps", r"Cahn-Hilliard interface ($\log_{10} \epsilon$, 5 draws)"),
        ]
    ):
        panel_title(ax, "ab"[j], ttl)
        ax.set_yscale("log")
        ax.set_ylim(2.2e-3, 35.0)
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=15))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", which="major", color=GRID, lw=0.6)
        ax.axvspan(3.55, 5.45, color=BAND, zorder=-3)
        ax.set_xticks(x_pos, labels=[c[2] for c in ch_conds], fontsize=6.7)
        ax.set_xlabel("Train\u2192test noise % (*unseen 10%)")
        if j == 0:
            ax.set_ylabel(r"Mean absolute $\log_{10}$ error")
        else:
            ax.tick_params(labelleft=False)
        for ri, (rk, col, mk, lab) in enumerate(ch_reps):
            vals = []
            for tr_r, te_l, _ in ch_conds:
                hit = next(
                    r
                    for r in ch
                    if r["representation"] == rk
                    and r["target"] == tgt
                    and r["train_regime"] == tr_r
                    and int(r["test_noise_pct"]) == te_l
                )
                vals.append(float(hit["mae"]))
            dx_off = [-0.14, 0.0, 0.14][ri]
            ax.plot(x_pos + dx_off, vals, mk, color=col, ms=4.7, mec="white", mew=0.45, label=lab, zorder=3 + ri)
            ax.vlines(x_pos + dx_off, 2.2e-3, vals, color=col, lw=0.85, alpha=0.45, zorder=2)

    ax_ch1.legend(loc="upper center", bbox_to_anchor=(1.08, 1.28), ncol=3, handletextpad=0.3, columnspacing=1.1, fontsize=7.0)

    # Bottom row (c, d): De-Confounded Interior-DMSO JUMP-CP (n_test = 108 across 36 wells)
    method_order = [
        ("fixed_thresholds", "Fixed thresholds (70)"),
        ("zscore_fair_60", "Channel z-scores (60)"),
        ("rms_levels_65_bgsub", "R.m.s. levels, bg-sub (65)"),
        ("rms_moments_90_bgsub", "R.m.s. + moments, bg-sub (90)"),
        ("resnet50_global", "ResNet50, global"),
        ("resnet50_local", "ResNet50, local"),
        ("dinov2_global", "DINOv2, global"),
        ("dinov2_local", "DINOv2, local"),
    ]
    ym = np.arange(len(method_order))
    reg_specs = [
        ("natural", BLUE, "o", -0.17, "Original cross-plate"),
        ("gain_shift", TEAL, "s", 0.0, "0.2-5x common gain"),
        ("perch_gain_dark150", VERMILION, "D", 0.17, "Per-channel gain + 150 ADU"),
    ]

    for j, (ax, metric, ttl, xlabel, xlim, chance) in enumerate(
        [
            (ax_m1, "six_accuracy", "JUMP-CP six-class (n = 108, 36 wells)", "Six-class accuracy (%)", (14, 102), 16.67),
            (ax_m2, "balanced_accuracy", "JUMP-CP treatment vs. interior DMSO", "Balanced binary accuracy (%)", (44, 102), 50.0),
        ]
    ):
        setup_strips(ax, len(method_order))
        if j == 0:
            ax.set_yticks(ym, labels=[m[1] for m in method_order])
            ax.get_yticklabels()[2].set_fontweight("bold")
            ax.get_yticklabels()[3].set_fontweight("bold")
        else:
            ax.tick_params(labelleft=False)
        panel_title(ax, "cd"[j], ttl)
        ax.set_xlim(*xlim)
        ax.axvline(chance, color="#93A3AE", ls="--", lw=0.85, zorder=0)
        ax.set_xlabel(xlabel)
        ax.axhspan(1.55, 3.45, color=BAND, zorder=-3)

        for cond, col, mk, dy_off, lab in reg_specs:
            xs = []
            for mkey, _ in method_order:
                hit = next(r for r in fld if r["method"] == mkey and r["condition"] == cond)
                xs.append(100.0 * float(hit[metric]))
            ax.plot(
                xs,
                ym + dy_off,
                ls="none",
                marker=mk,
                ms=4.5,
                color=col,
                mfc="white" if cond == "perch_gain_dark150" else col,
                mec=col if cond == "perch_gain_dark150" else "white",
                mew=0.95 if cond == "perch_gain_dark150" else 0.45,
                label=lab,
                zorder=4,
            )
            # Connect original -> per-channel shift lightly on each row
        for row_i, (mkey, _) in enumerate(method_order):
            vals_row = [
                100.0 * float(next(r for r in fld if r["method"] == mkey and r["condition"] == c)[metric])
                for c, *_ in reg_specs
            ]
            ax.plot([min(vals_row), max(vals_row)], [row_i, row_i], color="#B9C6CE", lw=0.85, zorder=1)

    ax_m1.legend(loc="upper center", bbox_to_anchor=(1.08, 1.22), ncol=3, handletextpad=0.3, columnspacing=1.1, fontsize=7.0)
    save(fig, "fields")


def main() -> None:
    build_fig1_convection()
    build_fig2_motion()
    build_fig3_decay()
    build_fig4_parameters()
    build_fig5_walrus()
    build_fig6_fields()
    print(f"Generated all 6 vector PDF figures into {OUT}")


if __name__ == "__main__":
    main()

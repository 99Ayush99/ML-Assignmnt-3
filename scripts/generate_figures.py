"""Generate all publication-quality CVPR figures from saved JSON logs and visual caches."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_setup import apply_patch8_permutation, apply_pixel_permutation, load_cifar10_splits
from src.utils import CIFAR10_CLASSES, load_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = RESULTS_DIR / "features_cache"
FIG_DIR = PROJECT_ROOT / "figures"

# Consistent publication styling
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#555555"


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.png/.pdf")


def make_fig1_q1a(q1: dict) -> None:
    comp = q1["q1a_comparison"]
    order = [
        ("mlp_plain", "MLP-Plain", C_ORANGE),
        ("mlp_reg", "MLP-Reg", C_BLUE),
        ("mlp_deep_res", "MLP-DeepRes", C_PURPLE),
        ("mlp_reg_aug", "MLP-Reg-Aug", C_GREEN),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    for key, label, col in order:
        hist = comp[key]["train_val"]["history"]
        ep = hist["epoch"]
        ax1.plot(ep, [v * 100 for v in hist["val_acc"]], color=col, lw=1.8, label=f"{label} (Val)")
        ax1.plot(ep, [v * 100 for v in hist["train_acc"]], color=col, lw=1.1, ls="--", alpha=0.65)

    ax1.set_title("(a) Train (dashed) vs. Validation (solid) Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(25, 100)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    names = [lbl for _, lbl, _ in order]
    test_accs = [comp[k]["test_metrics"]["accuracy"] * 100 for k, _, _ in order]
    gaps = [comp[k]["train_val"]["train_val_gap_final"] * 100 for k, _, _ in order]
    x = np.arange(len(names))
    w = 0.36

    b1 = ax2.bar(x - w / 2, test_accs, width=w, color=C_BLUE, label="Official Test Acc (%)")
    b2 = ax2.bar(x + w / 2, gaps, width=w, color=C_ORANGE, alpha=0.85, label="Final Train-Val Gap (%)")
    ax2.axhline(0, color="black", lw=0.7)
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8)
    for bar in b2:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 1.0 if h >= 0 else -1.2
        ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:.1f}", ha="center", va=va, fontsize=6.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=16, ha="right")
    ax2.set_title("(b) Test Accuracy & Generalisation Gap")
    ax2.set_ylabel("Percentage Points (%)")
    ax2.set_ylim(min(min(gaps) - 8, -12), max(test_accs) + 25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "fig1_q1a_mlp_comparison")


def make_fig2_q1b(q1: dict) -> None:
    mem = q1["q1b_memorisation"]
    n_run = mem["noisy_40pct"]
    c_run = mem["clean_0pct_control"]
    tr = n_run["trajectory"]
    ctr = c_run["trajectory"]
    ms = n_run["milestones"]
    ep = tr["epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    t_val = ms["peak_val_epoch"]
    t_cross = ms["crossover_epoch_mem_gt_true"]

    ax1.axvspan(1, t_val, color=C_GREEN, alpha=0.09, label="Structure phase")
    if t_cross is not None:
        ax1.axvspan(t_cross, max(ep), color=C_ORANGE, alpha=0.08, label="Memorisation phase")

    ax1.plot(ep, [v * 100 for v in tr["clean_train_acc"]], color=C_BLUE, lw=1.7, label="Clean train subset")
    ax1.plot(ep, [v * 100 for v in tr["noisy_memorisation_acc"]], color=C_ORANGE, lw=1.8, label="Noisy subset (corrupted lbl)")
    ax1.plot(ep, [v * 100 for v in tr["noisy_true_agreement_acc"]], color=C_GREEN, lw=1.8, ls="-.", label="Noisy subset (hidden true lbl)")
    ax1.plot(ep, [v * 100 for v in tr["val_acc"]], color="black", lw=1.8, label="Clean validation")
    ax1.axvline(t_val, color="black", ls=":", lw=1.1)
    ax1.text(t_val + 0.7, 86, f"Peak val\n(ep {t_val})", fontsize=6.6)
    if t_cross is not None:
        ax1.axvline(t_cross, color=C_ORANGE, ls="--", lw=1.1)
        ax1.text(t_cross + 0.8, 57, f"Crossover\n(ep {t_cross})", fontsize=6.6, color=C_ORANGE)

    ax1.set_title("(a) Accuracy Trajectory (40% Corrupted Labels)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 104)
    ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=6.1, frameon=True, framealpha=0.94)

    ax2.plot(ep, tr["clean_train_loss"], color=C_BLUE, lw=1.6, label="Clean train loss (40% run)")
    ax2.plot(ep, tr["noisy_memorisation_loss"], color=C_ORANGE, lw=1.6, label="Noisy train loss (40% run)")
    ax2.plot(ep, tr["val_loss"], color="black", lw=1.8, label="Clean val loss (40% run)")
    ax2.plot(ep, ctr["val_loss"], color=C_GRAY, lw=1.4, ls="--", label="Clean val loss (0% control)")
    ax2.axvline(t_val, color="black", ls=":", lw=1.1)

    ax2.set_title("(b) Cross-Entropy Loss Trajectory")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig2_q1b_memorisation_trajectory")


def make_fig3_q2_spatial(q2: dict) -> None:
    data = load_cifar10_splits(normalized=False)
    sample = data["x_test"][:1]  # First test image (cat)
    sample_lbl = CIFAR10_CLASSES[int(data["y_test"][0])]
    s_clean = np.transpose(sample[0], (1, 2, 0))
    s_patch = np.transpose(apply_patch8_permutation(sample, data["patch8_perm"])[0], (1, 2, 0))
    s_pix = np.transpose(apply_pixel_permutation(sample, data["pixel_perm"])[0], (1, 2, 0))

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.05, 1.15], hspace=0.42, wspace=0.28)

    # Panel (a): 3 transformations visual
    sub_gs = gs[0, 0].subgridspec(1, 3, wspace=0.08)
    for idx, (img, ttl) in enumerate([(s_clean, f"Clean\n({sample_lbl})"), (s_patch, "8×8 Patch\nShuffled"), (s_pix, "Pixel\nPermuted")]):
        ax = fig.add_subplot(sub_gs[0, idx])
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(ttl, fontsize=7.8)
        ax.axis("off")
    fig.text(0.11, 0.93, "(a) Exact Spatial Transformations (Train/Val/Test)", fontsize=9.0, fontweight="bold")

    # Panel (b): Grouped bar chart CNN vs MLP across 3 conditions
    ax_b = fig.add_subplot(gs[0, 1])
    sc = q2["summary_comparison"]
    conds = ["Clean", "8×8 Patch\nShuffled", "Pixel\nPermuted"]
    cnn_vals = [sc["cnn_clean_test_acc"] * 100, sc["cnn_patch8_perm_test_acc"] * 100, sc["cnn_pixel_perm_test_acc"] * 100]
    mlp_vals = [sc["mlp_clean_test_acc"] * 100, sc["mlp_patch8_perm_test_acc"] * 100, sc["mlp_pixel_perm_test_acc"] * 100]
    x = np.arange(3)
    w = 0.35
    b1 = ax_b.bar(x - w / 2, cnn_vals, w, color=C_BLUE, label="CNN-Fair (390.2K)")
    b2 = ax_b.bar(x + w / 2, mlp_vals, w, color=C_ORANGE, label="MLP-Reg (392.4K)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.9)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(conds)
    ax_b.set_ylim(0, 109)
    ax_b.set_ylabel("Official Test Accuracy (%)")
    ax_b.set_title("(b) Test Accuracy Across Spatial Conditions")
    ax_b.legend(loc="upper right", frameon=True, fontsize=6.8)

    # Panel (c): Per-class CNN accuracy across 3 conditions
    ax_c = fig.add_subplot(gs[1, :])
    pcs = sc["per_class_cnn_sensitivity"]
    classes_sorted = sorted(CIFAR10_CLASSES, key=lambda c: pcs[c]["drop_clean_to_patch8"])
    xc = np.arange(len(classes_sorted))
    w3 = 0.26
    ax_c.bar(xc - w3, [pcs[c]["cnn_clean"] * 100 for c in classes_sorted], w3, color=C_BLUE, label="CNN Clean")
    ax_c.bar(xc, [pcs[c]["cnn_patch8"] * 100 for c in classes_sorted], w3, color=C_GREEN, label="CNN 8×8 Patch-Shuffled")
    ax_c.bar(xc + w3, [pcs[c]["cnn_pixel"] * 100 for c in classes_sorted], w3, color=C_ORANGE, label="CNN Pixel-Permuted")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(classes_sorted, rotation=15, ha="right")
    ax_c.set_ylim(0, 114)
    ax_c.set_ylabel("Per-Class Test Acc (%)")
    ax_c.set_title("(c) Per-Class CNN Sensitivity (Ordered Left→Right by Increasing Global-Shape Dependence)")
    ax_c.legend(loc="upper right", ncol=3, frameon=True, fontsize=7.0)

    save_fig(fig, "fig3_q2_spatial_experiments")


def make_fig4_q2_confidence(q2: dict) -> None:
    conds = q2["conditions"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    # Panel (a): Reliability diagrams
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect calibration")
    series = [
        ("CNN Clean", conds["clean"]["cnn_fair"]["test_metrics"], C_BLUE, "o-"),
        ("CNN 8×8 Patch", conds["patch8_permuted"]["cnn_fair"]["test_metrics"], C_GREEN, "s-"),
        ("CNN Pixel Perm", conds["pixel_permuted"]["cnn_fair"]["test_metrics"], C_ORANGE, "^-"),
        ("MLP Clean", conds["clean"]["mlp_reg"]["test_metrics"], C_PURPLE, "d--"),
    ]
    for lbl, tm, col, fmt in series:
        bins = [b for b in tm["reliability"]["bins"] if b["count"] >= 20]
        xs = [b["confidence"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ax1.plot(xs, ys, fmt, color=col, lw=1.4, ms=3.5, label=f"{lbl} (ECE={tm['ece']:.3f})")
    ax1.set_title("(a) Test Reliability Diagrams (15 Bins)")
    ax1.set_xlabel("Mean Predicted Confidence")
    ax1.set_ylabel("Empirical Accuracy")
    ax1.set_xlim(0.15, 1.02)
    ax1.set_ylim(0.15, 1.02)
    ax1.legend(loc="upper left", fontsize=6.5, frameon=True)

    # Panel (b): Confidence on Correct vs Errors + High-Confidence Error Fraction
    labels_b = ["CNN\nClean", "CNN\n8×8 Patch", "CNN\nPixel Perm", "MLP\nClean"]
    tms = [
        conds["clean"]["cnn_fair"]["test_metrics"],
        conds["patch8_permuted"]["cnn_fair"]["test_metrics"],
        conds["pixel_permuted"]["cnn_fair"]["test_metrics"],
        conds["clean"]["mlp_reg"]["test_metrics"],
    ]
    c_corr = [m["mean_confidence_correct"] * 100 for m in tms]
    c_err = [m["mean_confidence_incorrect"] * 100 for m in tms]
    hc_err = [m["high_conf_error_frac_given_error_080"] * 100 for m in tms]

    xb = np.arange(len(labels_b))
    w = 0.26
    ax2.bar(xb - w, c_corr, w, color=C_BLUE, label="Mean Conf (Correct)")
    ax2.bar(xb, c_err, w, color=C_ORANGE, label="Mean Conf (Errors)")
    ax2.bar(xb + w, hc_err, w, color=C_PURPLE, label="Errors w/ Conf ≥ 0.80")
    for i in range(len(labels_b)):
        ax2.text(xb[i] - w, c_corr[i] + 1.2, f"{c_corr[i]:.0f}", ha="center", fontsize=6.4)
        ax2.text(xb[i], c_err[i] + 1.2, f"{c_err[i]:.0f}", ha="center", fontsize=6.4)
        ax2.text(xb[i] + w, hc_err[i] + 1.2, f"{hc_err[i]:.0f}", ha="center", fontsize=6.4)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Correct vs. Error Confidence")
    ax2.legend(loc="upper right", fontsize=6.4, frameon=True)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig4_q2_confidence_error_analysis")


def make_fig5_q3_reconstructions() -> None:
    npz = np.load(CACHE_DIR / "q3_visual_samples.npz")
    rows = [
        ("Clean\nTarget", npz["clean"]),
        ("AE-32\n(d=32)", npz["recon_ae_32"]),
        ("AE-128\n(d=128)", npz["recon_ae_128"]),
        ("AE-512\n(d=512)", npz["recon_ae_512"]),
        ("Corrupted\n(σ=0.15)", npz["corrupted"]),
        ("Clean-AE\non Noisy", npz["recon_clean_ae_on_corrupted"]),
        ("DAE-512\non Noisy", npz["recon_dae_on_corrupted"]),
    ]
    labels = npz["labels"]
    n_rows, n_cols = len(rows), len(labels)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.2, 5.2), gridspec_kw={"wspace": 0.05, "hspace": 0.08})

    for r, (row_lbl, imgs) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            im = np.transpose(np.clip(imgs[c], 0, 1), (1, 2, 0))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(CIFAR10_CLASSES[int(labels[c])], fontsize=7.5, pad=3)
            if c == 0:
                ax.set_ylabel(row_lbl, fontsize=7.2, rotation=0, labelpad=30, va="center", fontweight="bold")

    fig.suptitle("Q3 Qualitative Reconstructions Across Bottlenecks (Rows 2–4) and Gaussian Denoising (Rows 5–7)", fontsize=9.2, fontweight="bold", y=0.98)
    save_fig(fig, "fig5_q3_autoencoder_reconstructions")


def make_fig6_q3_denoising_probes(q3: dict) -> None:
    q3b = q3["q3b_denoising"]
    q3c = q3["q3c_representation_vs_reconstruction"]["probes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))

    # Panel (a): Q3(b) Fixed CNN test acc vs Recon PSNR
    tc = q3b["test_classification_comparison"]
    tr = q3b["test_reconstruction_comparison"]
    cond_lbls = ["Clean\n(Ref)", "Corrupted\n(σ=0.15)", "Clean-AE\nRecon", "DAE-512\nRecon"]
    accs = [
        tc["clean_images_reference"]["accuracy"] * 100,
        tc["corrupted_images"]["accuracy"] * 100,
        tc["clean_ae_reconstructions"]["accuracy"] * 100,
        tc["dae_reconstructions"]["accuracy"] * 100,
    ]
    colors = [C_GRAY, C_ORANGE, C_SKY, C_GREEN]
    xb = np.arange(4)
    bars = ax1.bar(xb, accs, width=0.55, color=colors)
    psnr_tags = ["∞ dB", f"{tr['corrupted_input_psnr']:.1f} dB", f"{tr['clean_ae_on_corrupted_psnr']:.1f} dB", f"{tr['dae_on_corrupted_psnr']:.1f} dB"]
    for i, b in enumerate(bars):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%\n({psnr_tags[i]})", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(cond_lbls)
    ax1.set_ylim(0, 98)
    ax1.set_ylabel("Fixed CNN-Fair Test Accuracy (%)")
    ax1.set_title("(a) Fixed-CNN Recovery (Gaussian σ=0.15)")

    # Panel (b): Q3(c) Test Reconstruction PSNR vs Frozen Linear Probe Test Accuracy
    clean_keys = [("ae_32", "AE-32 (d=32)"), ("ae_128", "AE-128 (d=128)"), ("ae_512", "AE-512 (d=512)")]
    psnrs_c = [q3c[k]["test_recon_psnr"] for k, _ in clean_keys]
    accs_c = [q3c[k]["test_acc"] * 100 for k, _ in clean_keys]
    ax2.plot(psnrs_c, accs_c, "o-", color=C_BLUE, lw=1.8, ms=6, label="Clean AEs (clean input)")
    offsets_c = [(4, 7), (-18, 7), (4, -15)]
    for (k, lbl), px, py, off in zip(clean_keys, psnrs_c, accs_c, offsets_c):
        ax2.annotate(lbl, (px, py), textcoords="offset points", xytext=off, ha="center", fontsize=6.7, color=C_BLUE)

    dae_c = q3c["dae_512_clean_input"]
    dae_n = q3c["dae_512_noisy_input"]
    ax2.scatter([dae_c["test_recon_psnr"]], [dae_c["test_acc"] * 100], color=C_GREEN, marker="s", s=55, zorder=5, label="DAE-512 (clean input)")
    ax2.annotate("DAE-512\n(clean in)", (dae_c["test_recon_psnr"], dae_c["test_acc"] * 100), textcoords="offset points", xytext=(14, 7), ha="center", fontsize=6.6, color=C_GREEN)

    ax2.scatter([dae_n["test_recon_psnr"]], [dae_n["test_acc"] * 100], color=C_ORANGE, marker="^", s=55, zorder=5, label="DAE-512 (noisy input)")
    ax2.annotate("DAE-512\n(noisy in)", (dae_n["test_recon_psnr"], dae_n["test_acc"] * 100), textcoords="offset points", xytext=(-24, 6), ha="center", fontsize=6.6, color=C_ORANGE)

    ax2.set_title("(b) PSNR vs. Frozen Linear Probe")
    ax2.set_xlabel("Test Reconstruction Quality — PSNR (dB)")
    ax2.set_ylabel("Frozen Linear-Probe Test Acc (%)")
    ax2.set_ylim(min(accs_c + [dae_n["test_acc"] * 100]) - 6, max(accs_c + [dae_c["test_acc"] * 100]) + 7.5)
    ax2.set_xlim(min(psnrs_c) - 1.5, max(psnrs_c) + 2.6)
    ax2.legend(loc="lower right", fontsize=6.4, frameon=True)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig6_q3_denoising_and_probes")


def make_fig7_q4a_svm(q4: dict) -> None:
    rows = q4["q4a_svm_sweep"]["sweep_table"]
    sel = q4["q4a_svm_sweep"]["selected_by_val"]
    test_acc = q4["q4a_svm_sweep"]["test_accuracy"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75))
    k_styles = [
        ("linear", "Linear", C_ORANGE, "s"),
        ("rbf", "RBF", C_BLUE, "o"),
        ("poly", "Poly (deg=3)", C_GREEN, "^"),
    ]

    for kern, lbl, col, mk in k_styles:
        sub = sorted([r for r in rows if r["kernel"] == kern], key=lambda d: d["C"])
        cs = [r["C"] for r in sub]
        va = [r["val_acc"] * 100 for r in sub]
        tr = [r["train_acc"] * 100 for r in sub]
        sv = [r["sv_fraction"] * 100 for r in sub]

        ax1.plot(cs, va, marker=mk, color=col, lw=1.8, ms=4.5, label=f"{lbl} (Val)")
        ax1.plot(cs, tr, marker=mk, color=col, lw=1.0, ms=3.0, ls="--", alpha=0.55)
        ax2.plot(cs, sv, marker=mk, color=col, lw=1.8, ms=4.5, label=lbl)

    # Highlight validation-selected model and official test acc
    ax1.scatter([sel["C"]], [sel["val_acc"] * 100], s=110, facecolors="none", edgecolors="black", lw=1.6, zorder=6, label=f"Selected ({sel['kernel']}, C={sel['C']})")
    ax1.axhline(test_acc, color="black", ls=":", lw=1.1, label=f"Selected Test ({test_acc:.2f}%)")

    ax1.set_xscale("log")
    ax1.set_title("(a) Val (solid) & Train (dashed) Acc vs. C")
    ax1.set_xlabel("Regularisation Parameter C (log scale)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(70, 102.5)
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.62), fontsize=6.2, frameon=True, framealpha=0.94)

    ax2.set_xscale("log")
    ax2.set_title("(b) Support Vector Fraction vs. C")
    ax2.set_xlabel("Regularisation Parameter C (log scale)")
    ax2.set_ylabel("Support Vectors (% of 10k Train)")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig7_q4a_svm_sweep")


def make_fig8_q4b_boundary(q4: dict) -> None:
    pairs = q4["q4b_difficult_pairs"]
    npz = np.load(CACHE_DIR / "q4_boundary_examples.npz")

    # 3 pairs -> 3 rows, 14 columns: [4 SV class i] + [4 SV class j] + spacer + [6 boundary test]
    n_pairs = len(pairs)
    fig = plt.figure(figsize=(7.2, 4.35))
    outer = fig.add_gridspec(n_pairs, 1, hspace=0.55)

    for p_idx, pair in enumerate(pairs):
        prefix = pair["visual_key_prefix"]
        sv_i_imgs = npz[f"{prefix}_sv_i_imgs"]
        sv_j_imgs = npz[f"{prefix}_sv_j_imgs"]
        te_imgs = npz[f"{prefix}_test_imgs"]

        sv_i_meta = pair["training_support_vectors_i"]
        sv_j_meta = pair["training_support_vectors_j"]
        te_meta = pair["near_boundary_test_examples"]

        inner = outer[p_idx].subgridspec(1, 15, width_ratios=[1]*4 + [1]*4 + [0.4] + [1]*6, wspace=0.14)
        ci, cj = pair["class_i"], pair["class_j"]

        # Title strip above row
        ax_title = fig.add_subplot(outer[p_idx])
        ax_title.axis("off")
        ax_title.set_title(
            f"Pair {pair['rank']}: {ci} (+f) vs. {cj} (−f)  |  Mutual Test Errors: {pair['total_mutual_test_errors']} "
            f"({pair['test_i_as_j']} + {pair['test_j_as_i']})  |  Left: Training SVs  |  Right: Closest Test Boundary Points",
            fontsize=7.6, fontweight="bold", pad=6, loc="left",
        )

        # 4 SVs of class i
        for k in range(4):
            ax = fig.add_subplot(inner[0, k])
            ax.imshow(np.transpose(np.clip(sv_i_imgs[k], 0, 1), (1, 2, 0)))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_edgecolor(C_BLUE); sp.set_linewidth(1.2)
            ax.set_xlabel(f"SV:{ci[:3]}\n{sv_i_meta[k]['ovo_decision_score']:+.2f}", fontsize=5.3, labelpad=2)

        # 4 SVs of class j
        for k in range(4):
            ax = fig.add_subplot(inner[0, 4 + k])
            ax.imshow(np.transpose(np.clip(sv_j_imgs[k], 0, 1), (1, 2, 0)))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_edgecolor(C_ORANGE); sp.set_linewidth(1.2)
            ax.set_xlabel(f"SV:{cj[:3]}\n{sv_j_meta[k]['ovo_decision_score']:+.2f}", fontsize=5.3, labelpad=2)

        # 6 Near-boundary test images
        for k in range(6):
            ax = fig.add_subplot(inner[0, 9 + k])
            ax.imshow(np.transpose(np.clip(te_imgs[k], 0, 1), (1, 2, 0)))
            ax.set_xticks([]); ax.set_yticks([])
            m = te_meta[k]
            col_b = "#CC0000" if m["is_error"] else C_GREEN
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_edgecolor(col_b); sp.set_linewidth(1.4)
            ax.set_xlabel(
                f"{m['true_class'][:3]}→{m['pred_class'][:3]}\n{m['ovo_decision_score']:+.2f}",
                fontsize=5.2, labelpad=2, color=col_b, fontweight="bold" if m["is_error"] else "normal",
            )

    save_fig(fig, "fig8_q4b_boundary_examples")


def make_fig9_q4c_clustering(q4: dict) -> None:
    q4c = q4["q4c_clustering"]
    cont = np.array(q4c["test_contingency_table"], dtype=np.int64)
    sel = q4c["selected_by_val"]
    k = cont.shape[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel (a): Cluster-to-Class Contingency Table Heatmap
    im = ax1.imshow(cont, cmap="Blues", aspect="auto")
    ax1.set_xticks(range(10))
    ax1.set_xticklabels([c[:4] for c in CIFAR10_CLASSES], rotation=30, ha="right", fontsize=7.0)
    ax1.set_yticks(range(k))
    ax1.set_yticklabels([f"C{i} ({q4c['cluster_summary'][i]['purity']*100:.0f}%)" for i in range(k)], fontsize=6.8)
    thresh = cont.max() * 0.52
    for r in range(k):
        for c in range(10):
            val = int(cont[r, c])
            if val > 0:
                ax1.text(c, r, str(val), ha="center", va="center", fontsize=6.0, color="white" if val > thresh else "black")
    ax1.set_xlabel("Official Test Ground-Truth Class")
    ax1.set_ylabel("Cluster ID (Purity)")
    ax1.set_title(f"(a) Test Contingency (ARI={q4c['test_ari']:.3f}, NMI={q4c['test_nmi']:.3f})", fontsize=8.8)
    ax1.grid(False)

    # Panel (b): SVM F1 vs Unsupervised Dominant-Cluster Share & Purity per class
    pcd = q4c["per_class_svm_vs_clustering"]
    cls_names = [d["class"] for d in pcd]
    svm_f1 = [d["svm_f1"] * 100 for d in pcd]
    dom_share = [d["dominant_cluster_share_of_class"] * 100 for d in pcd]
    dom_pur = [d["dominant_cluster_purity_for_class"] * 100 for d in pcd]

    y = np.arange(len(cls_names))
    h = 0.27
    ax2.barh(y - h, svm_f1, h, color=C_BLUE, label="SVM F1")
    ax2.barh(y, dom_share, h, color=C_GREEN, label="Cluster Share")
    ax2.barh(y + h, dom_pur, h, color=C_ORANGE, label="Cluster Purity")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cls_names, fontsize=7.2)
    ax2.set_xlim(0, 104)
    ax2.set_ylim(-0.7, 10.6)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_title("(b) SVM F1 vs. Cluster Share & Purity", fontsize=8.8)
    ax2.legend(loc="upper center", ncol=3, fontsize=5.8, frameon=True, handlelength=1.2, columnspacing=0.8)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig9_q4c_clustering_vs_svm")


def main() -> None:
    print("Generating all CVPR figures...")
    q1 = load_json(RESULTS_DIR / "q1_results.json")
    q2 = load_json(RESULTS_DIR / "q2_results.json")
    q3 = load_json(RESULTS_DIR / "q3_results.json")
    q4 = load_json(RESULTS_DIR / "q4_results.json")

    make_fig1_q1a(q1)
    make_fig2_q1b(q1)
    make_fig3_q2_spatial(q2)
    make_fig4_q2_confidence(q2)
    make_fig5_q3_reconstructions()
    make_fig6_q3_denoising_probes(q3)
    make_fig7_q4a_svm(q4)
    make_fig8_q4b_boundary(q4)
    make_fig9_q4c_clustering(q4)
    print(f"All 9 figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()

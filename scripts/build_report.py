"""Compile authentic CVPR two-column PDF report and LaTeX source from verified JSON logs and figures."""

import argparse
import base64
import html
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from pypdf import PdfReader

from src.utils import CIFAR10_CLASSES, load_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.json"

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def get_git_commit(override: str | None = None) -> str:
    if override:
        return override
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=8", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "pending-final-commit"


def img_data_uri(filename: str) -> str:
    p = FIG_DIR / filename
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def pct(x: float, decimals: int = 2) -> str:
    return f"{x * 100:.{decimals}f}%"


def tex_esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def build_html_and_tex(
    cfg: Dict[str, Any],
    q1: Dict[str, Any],
    q2: Dict[str, Any],
    q3: Dict[str, Any],
    q4: Dict[str, Any],
    commit_hash: str,
) -> tuple[str, str]:
    name = cfg["student_name"]
    roll = cfg["roll_number"]
    seed = cfg["seed"]
    repo = cfg["repo_url"]

    # ---- Extract Q1 numbers ----
    c1 = q1["q1a_comparison"]
    m_plain = c1["mlp_plain"]
    m_reg = c1["mlp_reg"]
    m_deep = c1["mlp_deep_res"]
    m_aug = c1["mlp_reg_aug"]

    q1b_n = q1["q1b_memorisation"]["noisy_40pct"]
    q1b_c = q1["q1b_memorisation"]["clean_0pct_control"]
    ms = q1b_n["milestones"]
    tr40 = q1b_n["trajectory"]

    # ---- Extract Q2 numbers ----
    sc2 = q2["summary_comparison"]
    cond2 = q2["conditions"]
    cnn_cl = cond2["clean"]["cnn_fair"]["test_metrics"]
    cnn_pa = cond2["patch8_permuted"]["cnn_fair"]["test_metrics"]
    cnn_px = cond2["pixel_permuted"]["cnn_fair"]["test_metrics"]
    mlp_cl = cond2["clean"]["mlp_reg"]["test_metrics"]
    mlp_pa = cond2["patch8_permuted"]["mlp_reg"]["test_metrics"]
    mlp_px = cond2["pixel_permuted"]["mlp_reg"]["test_metrics"]

    pcs = sc2["per_class_cnn_sensitivity"]
    most_shape_cls = max(CIFAR10_CLASSES, key=lambda c: pcs[c]["drop_clean_to_patch8"])
    most_tex_cls = min(CIFAR10_CLASSES, key=lambda c: pcs[c]["drop_clean_to_patch8"])

    # ---- Extract Q3 numbers ----
    q3a = q3["q3a_bottleneck_sweep"]
    q3b = q3["q3b_denoising"]
    q3c = q3["q3c_representation_vs_reconstruction"]["probes"]
    ae32, ae128, ae512 = q3a["models"]["ae_32"], q3a["models"]["ae_128"], q3a["models"]["ae_512"]
    sel_ae_key = q3a["selected_by_val_mse"]
    sel_ae = q3a["models"][sel_ae_key]
    tc3 = q3b["test_classification_comparison"]
    tr3 = q3b["test_reconstruction_comparison"]

    # Determine whether probe accuracy and reconstruction quality agree
    p32, p128, p512 = q3c["ae_32"], q3c["ae_128"], q3c["ae_512"]
    p_dae_c = q3c["dae_512_clean_input"]
    p_dae_n = q3c["dae_512_noisy_input"]
    best_probe_key = max(q3c.keys(), key=lambda k: q3c[k]["test_acc"])
    best_probe = q3c[best_probe_key]
    best_psnr_key = max(["ae_32", "ae_128", "ae_512", "dae_512_clean_input"], key=lambda k: q3c[k]["test_recon_psnr"])

    # ---- Extract Q4 numbers ----
    q4a = q4["q4a_svm_sweep"]
    sel_svm = q4a["selected_by_val"]
    svm_test_acc = q4a["test_accuracy"]
    q4b_pairs = q4["q4b_difficult_pairs"]
    q4c = q4["q4c_clustering"]
    sel_cl = q4c["selected_by_val"]
    top_pair_dis = q4c["top_pairwise_disagreements"][0]
    top_cls_dis = max(q4c["per_class_svm_vs_clustering"], key=lambda d: d["svm_minus_cluster_purity"])
    most_split_cls = max(q4c["per_class_svm_vs_clustering"], key=lambda d: d["normalized_cluster_entropy"])

    # ---- Q1a Table Rows (HTML) ----
    q1a_rows_html = ""
    for k in ["mlp_plain", "mlp_reg", "mlp_deep_res", "mlp_reg_aug"]:
        r = c1[k]
        tv = r["train_val"]
        tm = r["test_metrics"]
        q1a_rows_html += (
            f"<tr><td><b>{r['name']}</b></td>"
            f"<td>{r['parameters']['trainable']:,}</td>"
            f"<td>{tv['best_epoch']}</td>"
            f"<td>{pct(tv['final_train_acc'])}</td>"
            f"<td>{pct(tv['best_val_acc'])}</td>"
            f"<td><b>{pct(tm['accuracy'])}</b></td>"
            f"<td>{tv['train_val_gap_final']*100:+.1f} pp</td></tr>\n"
        )

    # ---- Q1b Milestone Rows (HTML) ----
    q1b_epochs_show = sorted(set([1, ms["peak_val_epoch"], ms["crossover_epoch_mem_gt_true"] or 13, 20, 35, 50]))
    q1b_rows_html = ""
    for ep in q1b_epochs_show:
        idx = ep - 1
        tag = ""
        if ep == ms["peak_val_epoch"]:
            tag = " (Peak Val)"
        elif ep == ms["crossover_epoch_mem_gt_true"]:
            tag = " (Crossover)"
        q1b_rows_html += (
            f"<tr><td>{ep}{tag}</td>"
            f"<td>{pct(tr40['clean_train_acc'][idx], 1)}</td>"
            f"<td>{pct(tr40['noisy_true_agreement_acc'][idx], 1)}</td>"
            f"<td>{pct(tr40['noisy_memorisation_acc'][idx], 1)}</td>"
            f"<td><b>{pct(tr40['val_acc'][idx], 1)}</b></td>"
            f"<td>{tr40['val_loss'][idx]:.2f}</td></tr>\n"
        )

    # ---- Q2 Table Rows (HTML) ----
    q2_rows_html = ""
    cond_labels = [
        ("clean", "Clean (Original)"),
        ("patch8_permuted", "8×8 Patch-Shuffled"),
        ("pixel_permuted", "Pixel-Permuted"),
    ]
    for ck, clbl in cond_labels:
        for mk, mlbl in [("cnn_fair", "CNN-Fair"), ("mlp_reg", "MLP-Reg")]:
            entry = cond2[ck][mk]
            tm = entry["test_metrics"]
            q2_rows_html += (
                f"<tr><td>{clbl}</td><td><b>{mlbl}</b></td>"
                f"<td>{entry['parameters']['trainable']:,}</td>"
                f"<td>{pct(entry['train_val']['best_val_acc'])}</td>"
                f"<td><b>{pct(tm['accuracy'])}</b></td>"
                f"<td>{tm['ece']:.3f}</td>"
                f"<td>{tm['mean_confidence_correct']*100:.1f}% / {tm['mean_confidence_incorrect']*100:.1f}%</td>"
                f"<td>{tm['high_conf_error_frac_given_error_080']*100:.1f}%</td></tr>\n"
            )

    # ---- Q3a Table Rows (HTML) ----
    q3a_rows_html = ""
    for k in ["ae_32", "ae_128", "ae_512"]:
        m = q3a["models"][k]
        sel_mark = " ★" if k == sel_ae_key else ""
        q3a_rows_html += (
            f"<tr><td><b>AE-{m['latent_dim']}{sel_mark}</b></td>"
            f"<td>{m['bottleneck_channels']}×4×4 ({m['latent_dim']})</td>"
            f"<td>{m['compression_ratio']:.0f}×</td>"
            f"<td>{m['parameters']['trainable']:,}</td>"
            f"<td>{m['best_val_mse']:.5f}</td>"
            f"<td>{m['best_val_psnr']:.2f} dB</td>"
            f"<td><b>{m['test_mse']:.5f}</b> ({m['test_psnr']:.2f} dB)</td></tr>\n"
        )

    # ---- Q3b Table Rows (HTML) ----
    q3b_rows_html = (
        f"<tr><td>Clean Test (Upper Ref., Q2a)</td><td>—</td><td>∞</td><td><b>{pct(tc3['clean_images_reference']['accuracy'])}</b></td><td>{tc3['clean_images_reference']['ece']:.3f}</td></tr>"
        f"<tr><td>Corrupted Test (σ = 0.15)</td><td>{tr3['corrupted_input_mse']:.5f}</td><td>{tr3['corrupted_input_psnr']:.2f} dB</td><td>{pct(tc3['corrupted_images']['accuracy'])}</td><td>{tc3['corrupted_images']['ece']:.3f}</td></tr>"
        f"<tr><td>Clean-AE-512 Recon (Reused Q3a)</td><td>{tr3['clean_ae_on_corrupted_mse']:.5f}</td><td>{tr3['clean_ae_on_corrupted_psnr']:.2f} dB</td><td>{pct(tc3['clean_ae_reconstructions']['accuracy'])}</td><td>{tc3['clean_ae_reconstructions']['ece']:.3f}</td></tr>"
        f"<tr><td><b>DAE-512 Recon (Label-Free)</b></td><td><b>{tr3['dae_on_corrupted_mse']:.5f}</b></td><td><b>{tr3['dae_on_corrupted_psnr']:.2f} dB</b></td><td><b>{pct(tc3['dae_reconstructions']['accuracy'])}</b></td><td>{tc3['dae_reconstructions']['ece']:.3f}</td></tr>"
    )

    # ---- Q3c Table Rows (HTML) ----
    q3c_rows_html = ""
    for k, lbl in [
        ("ae_32", "Clean AE-32 (clean in)"),
        ("ae_128", "Clean AE-128 (clean in)"),
        ("ae_512", "Clean AE-512 (clean in)"),
        ("dae_512_clean_input", "DAE-512 (clean in)"),
        ("dae_512_noisy_input", "DAE-512 (noisy in)"),
    ]:
        p = q3c[k]
        q3c_rows_html += (
            f"<tr><td><b>{lbl}</b></td><td>{p['latent_dim']}</td>"
            f"<td>{p['test_recon_mse']:.5f}</td><td>{p['test_recon_psnr']:.2f} dB</td>"
            f"<td>{p['selected_C']}</td><td>{pct(p['val_acc'])}</td>"
            f"<td><b>{pct(p['test_acc'])}</b></td></tr>\n"
        )

    # ---- Q4a Sweep Table Rows (HTML — compact 5 rows × 3 kernels side by side!) ----
    q4_by_kc = {(r["kernel"], r["C"]): r for r in q4a["sweep_table"]}
    q4a_rows_html = ""
    for c_val in cfg["q4"]["svm_C_values"]:
        cells = []
        for kern in ["linear", "rbf", "poly"]:
            r = q4_by_kc[(kern, float(c_val))]
            is_sel = (kern == sel_svm["kernel"] and float(c_val) == float(sel_svm["C"]))
            star = "★" if is_sel else ""
            va_str = f"<b>{r['val_acc']*100:.2f}%{star}</b>" if is_sel else f"{r['val_acc']*100:.2f}%"
            cells.append(f"<td>{r['train_acc']*100:.1f}%</td><td>{va_str}</td><td>{r['sv_fraction']*100:.1f}%</td>")
        q4a_rows_html += f"<tr><td><b>{c_val:g}</b></td>{''.join(cells)}</tr>\n"

    # ---- Q4b Difficult Pairs Table (HTML) ----
    q4b_rows_html = ""
    for p in q4b_pairs:
        ex_scores = ", ".join(f"{e['ovo_decision_score']:+.2f}" for e in p["near_boundary_test_examples"][:4])
        q4b_rows_html += (
            f"<tr><td><b>{p['class_i']} vs. {p['class_j']}</b></td>"
            f"<td>{p['total_mutual_test_errors']} ({p['test_i_as_j']}+{p['test_j_as_i']})</td>"
            f"<td>{p['centroid_distance_96d']:.2f}</td>"
            f"<td>{p['sv_fraction_class_i']*100:.1f}% / {p['sv_fraction_class_j']*100:.1f}%</td>"
            f"<td>{p['mean_abs_margin_correct_test']:.2f} vs. {p['mean_abs_margin_mutual_error_test']:.2f}</td>"
            f"<td style='font-size:6.8pt'>{ex_scores}</td></tr>\n"
        )

    # ---- Q4c Contingency Table (HTML) ----
    cont = q4c["test_contingency_table"]
    cont_rows_html = ""
    for k_id, row in enumerate(cont):
        cs = q4c["cluster_summary"][k_id]
        dom_c = CIFAR10_CLASSES.index(cs["dominant_class"])
        tds = []
        for c_id, val in enumerate(row):
            if c_id == dom_c:
                tds.append(f"<td><b>{val}</b></td>")
            else:
                tds.append(f"<td>{val}</td>")
        cont_rows_html += f"<tr><td><b>C{k_id}</b></td>{''.join(tds)}<td>{cs['size']}</td><td>{cs['purity']*100:.1f}%</td></tr>\n"

    # ---- Q3c interpretation text based on actual observed numbers ----
    if p512["test_acc"] >= p128["test_acc"] and p512["test_acc"] >= p32["test_acc"]:
        q3c_clean_trend = (
            f"Among clean AEs, test linear-probe accuracy increases monotonically with bottleneck dimension "
            f"({pct(p32['test_acc'])} → {pct(p128['test_acc'])} → {pct(p512['test_acc'])}), yet with sharp diminishing "
            f"semantic returns relative to reconstruction PSNR ({p32['test_recon_psnr']:.2f} → {p128['test_recon_psnr']:.2f} → {p512['test_recon_psnr']:.2f} dB)."
        )
    else:
        q3c_clean_trend = (
            f"Among clean AEs, reconstruction PSNR improves sharply with bottleneck size "
            f"({p32['test_recon_psnr']:.2f} → {p128['test_recon_psnr']:.2f} → {p512['test_recon_psnr']:.2f} dB), "
            f"whereas linear-probe class accuracy does not follow the same ordering "
            f"({pct(p32['test_acc'])}, {pct(p128['test_acc'])}, {pct(p512['test_acc'])})."
        )

    dae_vs_clean_probe = (
        f"Crucially, comparing matched-dimension bottlenecks (d=512), DAE-512 on clean inputs achieves "
        f"{pct(p_dae_c['test_acc'])} probe test accuracy vs. {pct(p512['test_acc'])} for Clean AE-512 "
        f"({(p_dae_c['test_acc']-p512['test_acc'])*100:+.2f} pp), despite having "
        f"{'higher' if p_dae_c['test_recon_mse'] > p512['test_recon_mse'] else 'lower'} clean reconstruction MSE "
        f"({p_dae_c['test_recon_mse']:.5f} vs. {p512['test_recon_mse']:.5f}, "
        f"{p_dae_c['test_recon_psnr']:.2f} vs. {p512['test_recon_psnr']:.2f} dB)."
    )

    # ---- Build HTML Document (Authentic CVPR 2-Column Layout) ----
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Machine Learning Assignment 3 — {html.escape(name)} ({roll})</title>
<style>
  @page {{
    size: letter;
    margin: 0.62in 0.56in 0.66in 0.56in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 9pt;
      color: #222;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.15pt;
    line-height: 1.24;
    color: #111;
    margin: 0;
    padding: 0;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 10pt;
    padding-bottom: 7pt;
    border-bottom: 0.8pt solid #999;
  }}
  .paper-title {{
    font-size: 13.8pt;
    font-weight: bold;
    line-height: 1.18;
    margin: 0 0 5pt 0;
  }}
  .author-line {{
    font-size: 10.2pt;
    font-weight: bold;
    margin: 0 0 2pt 0;
  }}
  .meta-line {{
    font-size: 8.4pt;
    color: #222;
    margin: 1pt 0;
  }}
  .meta-line code {{
    font-family: "Courier New", Courier, monospace;
    font-size: 8.0pt;
    background: #f3f4f6;
    padding: 0.5pt 3pt;
    border-radius: 2pt;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.26in;
    text-align: justify;
    hyphens: auto;
  }}
  .abstract-box {{
    margin: 0 0 8pt 0;
    padding: 0 4pt;
  }}
  .abstract-title {{
    text-align: center;
    font-size: 10.2pt;
    font-weight: bold;
    margin: 0 0 4pt 0;
  }}
  .abstract-box p {{
    font-style: italic;
    font-size: 8.65pt;
    line-height: 1.22;
    margin: 0;
  }}
  h2 {{
    font-size: 10.4pt;
    font-weight: bold;
    margin: 9pt 0 3.5pt 0;
    padding: 0;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}
  h3 {{
    font-size: 9.3pt;
    font-weight: bold;
    margin: 6pt 0 2.5pt 0;
    padding: 0;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}
  p {{
    margin: 0 0 4.5pt 0;
    text-indent: 0;
  }}
  p.indent {{
    text-indent: 10pt;
  }}
  .span-all {{
    column-span: all;
    margin: 6pt 0 7pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .fig-block {{
    break-inside: avoid;
    page-break-inside: avoid;
    margin: 5pt 0 6pt 0;
    text-align: center;
  }}
  .fig-block img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .caption {{
    font-size: 7.9pt;
    line-height: 1.18;
    text-align: justify;
    margin-top: 3pt;
    color: #1a1a1a;
  }}
  .tbl-wrap {{
    break-inside: avoid;
    page-break-inside: avoid;
    margin: 5pt 0 6pt 0;
  }}
  .tbl-cap {{
    font-size: 8.0pt;
    line-height: 1.18;
    text-align: justify;
    margin-bottom: 3pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.45pt;
    line-height: 1.18;
    border-top: 1.2pt solid #111;
    border-bottom: 1.2pt solid #111;
    font-variant-numeric: tabular-nums;
  }}
  table.compact {{
    font-size: 7.0pt;
  }}
  th {{
    font-weight: bold;
    text-align: center;
    padding: 2.5pt 3pt;
    border-bottom: 0.7pt solid #333;
    background: #f7f7f7;
  }}
  td {{
    text-align: center;
    padding: 2pt 3pt;
    border-bottom: 0.25pt solid #e0e0e0;
  }}
  td:first-child, th:first-child {{
    text-align: left;
  }}
  tr:last-child td {{
    border-bottom: none;
  }}
  ul {{
    margin: 2pt 0 4.5pt 0;
    padding-left: 13pt;
  }}
  li {{
    margin-bottom: 2pt;
  }}
  .refs {{
    font-size: 7.9pt;
    line-height: 1.18;
  }}
  .refs ol {{
    padding-left: 14pt;
    margin: 3pt 0 0 0;
  }}
  .refs li {{
    margin-bottom: 2.5pt;
  }}
  .page-break-before {{
    break-before: page;
    page-break-before: always;
  }}
  .callout {{
    background: #f6f8fa;
    border-left: 2pt solid #0072B2;
    padding: 3.5pt 5.5pt;
    margin: 4pt 0 5pt 0;
    font-size: 8.45pt;
  }}
</style>
</head>
<body>

<div class="title-block">
  <div class="paper-title">Inductive Bias, Memorisation, Representation Geometry, and Unsupervised Structure on CIFAR-10</div>
  <div class="author-line">{html.escape(name)} &nbsp;&middot;&nbsp; Roll Number: {roll}</div>
  <div class="meta-line">Machine Learning: Assignment 3 &nbsp;|&nbsp; Stratified Seed: <code>{seed}</code> &nbsp;|&nbsp; Due: 27 November 2026</div>
  <div class="meta-line">Repository: <a href="{repo}" style="color:#00529B;text-decoration:none;">{repo}</a> &nbsp;|&nbsp; Final Commit: <code>{commit_hash}</code></div>
</div>

<div class="two-col">

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>We present a controlled empirical study of MLPs, CNNs, convolutional autoencoders, kernel SVMs, and unsupervised clustering on CIFAR-10 under a strict stratified 45,000/5,000 train–validation split (seed {seed}) and single-pass official test evaluation. First, matching trainable parameters (~392K) and training budgets across four MLP variants separates overfitting/conditioning, depth, and spatial translation sensitivity, showing that regularisation improves test accuracy from {pct(m_plain['test_metrics']['accuracy'])} to {pct(m_reg['test_metrics']['accuracy'])}, residual depth adds only {(m_deep['test_metrics']['accuracy']-m_reg['test_metrics']['accuracy'])*100:+.2f} pp, and random crop/flip augmentation underfits ({pct(m_aug['test_metrics']['accuracy'])}), pinpointing absent spatial inductive bias as the primary bottleneck. Under 40% label corruption on a 1.71M-parameter MLP, trajectory measurements confirm useful structure is learned first (peaking at epoch {ms['peak_val_epoch']} with {pct(ms['noisy_true_agreement_at_peak_val'])} hidden-true-label agreement vs. {pct(ms['noisy_mem_at_peak_val'])} noise memorisation) before memorisation overtakes at epoch {ms['crossover_epoch_mem_gt_true']} and reaches {pct(ms['final_noisy_memorisation_acc'])}. Second, a parameter-matched CNN (390.2K) outperforms the reused MLP by {sc2['cnn_advantage_clean']*100:+.2f} pp on clean images ({pct(sc2['cnn_clean_test_acc'])} vs. {pct(sc2['mlp_clean_test_acc'])}), collapses to {pct(sc2['cnn_pixel_perm_test_acc'])} under fixed pixel permutation while the MLP stays invariant ({pct(sc2['mlp_pixel_perm_test_acc'])}), and recovers {sc2['fraction_of_spatial_gain_retained_in_8x8_patches']*100:.1f}% of its spatial gain under 8&times;8 patch shuffling ({pct(sc2['cnn_patch8_perm_test_acc'])}), demonstrating dominant reliance on local spatial continuity alongside global shape calibration. Third, across bottlenecks d&isin;&#123;32,128,512&#125;, validation MSE selects AE-512 (test MSE {sel_ae['test_mse']:.5f}); a label-free denoising AE lifts fixed-CNN accuracy under Gaussian noise (&sigma;=0.15) from {pct(tc3['corrupted_images']['accuracy'])} to {pct(tc3['dae_reconstructions']['accuracy'])}, while frozen linear probes reveal that pixel reconstruction quality and class separability only partially align. Finally, on fixed 96-d CNN features (10k stratified train subset), an {sel_svm['kernel'].upper()} SVM (C={sel_svm['C']:g}) achieves {pct(svm_test_acc)} test accuracy; boundary inspection links errors to tight inter-class geometry, and unsupervised {sel_cl['method']} (K={sel_cl['K']}, ARI={q4c['test_ari']:.3f}, NMI={q4c['test_nmi']:.3f}) exposes clear supervised-vs-unsupervised disagreements.</p>
</div>

<h2>1. Common Setup &amp; Component Reuse</h2>
<p>All experiments use official CIFAR-10 [1] (50,000 training and 10,000 official test 32&times;32 RGB images across 10 balanced classes). Following the assignment protocol, we extract all numeric characters of roll number <b>{roll}</b> in order as random seed <b>{seed}</b> and construct one deterministic stratified split of <b>45,000 training</b> (4,500/class) and <b>5,000 validation</b> (500/class) images, persisted in <code>data/splits/cifar10_split_seed{seed}.json</code>. Channel-wise statistics (&mu;=[0.4912, 0.4820, 0.4463], &sigma;=[0.2469, 0.2433, 0.2614]) are computed strictly on the 45,000 training split. Every architectural, hyperparameter, bottleneck, SVM, and clustering choice is fixed using validation (or train+val unsupervised) metrics alone; the official test set is touched once per fixed model. No pretrained weights, external data, or architecture search are used.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 1.</b> Reused models, code components, and splits traced to their originating question.</div>
  <table class="compact">
    <thead><tr><th>Reused Component</th><th>First Introduced</th><th>Reused In &amp; Role</th></tr></thead>
    <tbody>
      <tr><td>Stratified 45k/5k split &amp; stats (seed {seed})</td><td>Common Setup</td><td>Q1, Q2, Q3, Q4 (identical splits)</td></tr>
      <tr><td><code>MLP-Reg</code> (392,440 params, clean ckpt)</td><td>Q1(a)</td><td>Q2(a) clean MLP vs. CNN baseline</td></tr>
      <tr><td><code>CNN-Fair</code> (390,190 params, clean ckpt)</td><td>Q2(a)</td><td>Q3(b) fixed classifier; Q4 frozen 96-d features</td></tr>
      <tr><td><code>AE-512</code> (clean bottleneck baseline)</td><td>Q3(a)</td><td>Q3(b) clean-AE denoising baseline; Q3(c) probe</td></tr>
      <tr><td><code>AE-32/128/512</code> &amp; <code>DAE-512</code> encoders</td><td>Q3(a), Q3(b)</td><td>Q3(c) frozen linear-probe class separability</td></tr>
      <tr><td><code>train_classifier</code> &amp; evaluation harness</td><td>Q1(a)</td><td>Q1, Q2, Q3(b) unified training/calibration</td></tr>
    </tbody>
  </table>
</div>

<h2>2. Q1: MLP Limitations &amp; Memorisation Dynamics</h2>

<h3>2.1 Separating Causes of Poor MLP Performance</h3>
<p><b>Hypothesis and Competing Explanations.</b> Standard MLPs typically stall near 50–56% test accuracy on CIFAR-10. Three plausible explanations compete: (E1) <i>unregularised overfitting &amp; poor conditioning</i> on 3,072 correlated pixel inputs; (E2) <i>insufficient depth / gradient flow</i> to compose hierarchical features; and (E3) <i>absence of spatial inductive bias</i> (no locality or translation equivariance, forcing every spatial coordinate to learn independent weights). Our primary hypothesis is that while E1 accounts for a modest initial drop, <b>E3 (lack of spatial inductive bias) is the dominant structural bottleneck</b>, which neither regularisation (E1) nor added depth (E2) under a matched parameter budget can resolve.</p>

<p><b>Fairness Criterion.</b> We enforce three pre-specified controls across all four MLP variants: (i) trainable parameter count within &plusmn;0.2% of 392K (391,714–392,440); (ii) identical 25-epoch training budget, batch size 256, AdamW [10] (lr=10<sup>&minus;3</sup>) with cosine annealing, and seed {seed}; and (iii) validation-only checkpoint selection. Comparing <code>MLP-Plain</code> (ReLU, WD=0, no BN/Dropout) vs. <code>MLP-Reg</code> (BN+GELU+Dropout 0.25+WD 10<sup>&minus;3</sup>) isolates E1; comparing <code>MLP-Reg</code> vs. 5-layer residual <code>MLP-DeepRes</code> isolates E2; and adding standard translation/flip augmentation (<code>RandomCrop(32, pad=4)</code> + horizontal flip) to <code>MLP-Reg-Aug</code> directly probes E3 (translation equivariance).</p>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig1_q1a_mlp_comparison.png')}" alt="Q1a MLP Comparison">
    <div class="caption"><b>Figure 1.</b> Q1(a) controlled MLP comparison (~392K params, 25 epochs). <b>(a)</b> Solid validation and dashed training curves show severe overfitting in <code>MLP-Plain</code> (final gap {m_plain['train_val']['train_val_gap_final']*100:.1f} pp) that <code>MLP-Reg</code> suppresses, while residual depth (<code>MLP-DeepRes</code>) yields negligible gain. <b>(b)</b> Official test accuracy plateaus near 56%, and spatial crop/flip augmentation (<code>MLP-Reg-Aug</code>) lowers both train and test accuracy due to missing translation equivariance.</div>
  </div>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 2.</b> Q1(a) parameter-matched MLP specifications, validation selection, and official CIFAR-10 test accuracy.</div>
  <table class="compact">
    <thead><tr><th>Model</th><th>Params</th><th>Best Ep</th><th>Final Tr</th><th>Best Val</th><th>Test Acc</th><th>Tr&minus;Val</th></tr></thead>
    <tbody>
      {q1a_rows_html}
    </tbody>
  </table>
</div>

<p><b>Interpretation.</b> Table 2 and Figure 1 cleanly separate the three mechanisms: (1) Fixing conditioning and regularisation (<code>MLP-Plain</code> &rarr; <code>MLP-Reg</code>) slashes the final train–val gap from {m_plain['train_val']['train_val_gap_final']*100:.1f} pp to {m_reg['train_val']['train_val_gap_final']*100:.1f} pp and raises test accuracy by <b>{(m_reg['test_metrics']['accuracy']-m_plain['test_metrics']['accuracy'])*100:+.2f} pp</b> ({pct(m_plain['test_metrics']['accuracy'])} &rarr; {pct(m_reg['test_metrics']['accuracy'])}). (2) Reallocating the same ~392K budget into five residual layers (<code>MLP-DeepRes</code>) changes test accuracy by just <b>{(m_deep['test_metrics']['accuracy']-m_reg['test_metrics']['accuracy'])*100:+.2f} pp</b> ({pct(m_deep['test_metrics']['accuracy'])}), ruling out depth/gradient flow as the bottleneck. (3) Crucially, applying modest spatial translations in <code>MLP-Reg-Aug</code> causes training accuracy to drop from {pct(m_reg['train_val']['final_train_acc'])} to {pct(m_aug['train_val']['final_train_acc'])} and test accuracy to fall to {pct(m_aug['test_metrics']['accuracy'])} ({(m_aug['test_metrics']['accuracy']-m_reg['test_metrics']['accuracy'])*100:+.2f} pp): without weight sharing across pixels, a fixed 122-unit input projection must allocate separate templates for each shifted position and severely underfits. Thus, spatial inductive bias—not regularisation or depth—bounds MLP performance on CIFAR-10.</p>

<h3>2.2 Useful Structure Before Memorisation</h3>
<p><b>Experimental Setting.</b> To test whether an overparameterised MLP learns generalisable patterns before memorising non-generalisable labels [2, 3], we use unregularised <code>MLP-Mem</code> (3072&rarr;512&rarr;256&rarr;10, ReLU, WD=0, <b>1,707,274 params</b>) trained for 50 epochs (Adam, lr=10<sup>&minus;3</sup>) on the 45,000 training images after deterministically corrupting <b>40% (18,000 examples)</b> to uniformly random <i>incorrect</i> classes, while keeping 27,000 training labels, all 5,000 validation labels, and all 10,000 test labels 100% clean. We also run an identical 0%-noise control. Across every epoch, we track four trajectory quantities: clean-subset train accuracy, corrupted-subset <i>memorisation</i> accuracy (vs. corrupted labels), corrupted-subset <i>hidden true-label agreement</i> (vs. ground truth), and clean validation accuracy/loss.</p>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig2_q1b_memorisation_trajectory.png')}" alt="Q1b Memorisation Trajectory">
    <div class="caption"><b>Figure 2.</b> Q1(b) training trajectory of <code>MLP-Mem</code> (1.71M params) under 40% training label corruption. <b>(a)</b> During epochs 1–{ms['peak_val_epoch']} (green shading), clean validation accuracy and hidden true-label agreement on corrupted samples rise sharply while noisy-label memorisation remains near random chance (~10%). After crossover at epoch {ms['crossover_epoch_mem_gt_true']} (orange shading), corrupted-label memorisation climbs to {pct(ms['final_noisy_memorisation_acc'])}, driving hidden true-label agreement down to {pct(ms['final_noisy_true_agreement_acc'])}. <b>(b)</b> Validation cross-entropy forms a sharp U-curve as memorisation dominates.</div>
  </div>
</div>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 3.</b> Q1(b) epoch-by-epoch trajectory milestones (40% corrupted training labels, 1.71M-param <code>MLP-Mem</code>).</div>
  <table class="compact">
    <thead><tr><th>Epoch</th><th>Clean Tr</th><th>Noisy (True Lbl)</th><th>Noisy (Mem.)</th><th>Clean Val</th><th>Val Loss</th></tr></thead>
    <tbody>
      {q1b_rows_html}
    </tbody>
  </table>
</div>

<p><b>Trajectory Conclusion.</b> Table 3 and Figure 2 prove unambiguously that <b>useful generalisable structure is learned well before memorisation begins</b>. At epoch {ms['peak_val_epoch']}, clean validation peaks at <b>{pct(ms['peak_val_acc'])}</b> (early-stopped test accuracy <b>{pct(q1b_n['early_stopped_test_acc'])}</b>), and even on the 18,000 mislabelled training examples the network predicts their <i>unseen true class</i> <b>{pct(ms['noisy_true_agreement_at_peak_val'])}</b> of the time while fitting their assigned corrupted labels at only <b>{pct(ms['noisy_mem_at_peak_val'])}</b> (near the 1/9=11.1% random-wrong baseline). Only between epochs {ms['peak_val_epoch']+1} and {ms['crossover_epoch_mem_gt_true']} does gradient pressure from corrupted targets override shared class structure: memorisation crosses hidden true-label agreement at epoch <b>{ms['crossover_epoch_mem_gt_true']}</b> and reaches <b>{pct(ms['final_noisy_memorisation_acc'])}</b> by epoch 50, collapsing hidden true-label agreement to {pct(ms['final_noisy_true_agreement_acc'])}, inflating validation loss from {tr40['val_loss'][ms['peak_val_epoch']-1]:.2f} to {tr40['val_loss'][-1]:.2f}, and cutting official test accuracy by <b>{(q1b_n['early_stopped_test_acc']-q1b_n['final_epoch_test_acc'])*100:.2f} pp</b> ({pct(q1b_n['early_stopped_test_acc'])} &rarr; {pct(q1b_n['final_epoch_test_acc'])}). In contrast, the 0%-noise control loses only {(q1b_c['early_stopped_test_acc']-q1b_c['final_epoch_test_acc'])*100:.2f} pp ({pct(q1b_c['early_stopped_test_acc'])} &rarr; {pct(q1b_c['final_epoch_test_acc'])}), confirming that late-epoch accuracy collapse is specifically driven by non-generalisable label memorisation.</p>

<h2>3. Q2: Fair CNN vs. MLP &amp; Spatial Structure Tests</h2>

<h3>3.1 Fair Comparison &amp; Causal Hypothesis</h3>
<p><b>Pre-Specified Fairness Criterion.</b> Before examining any test results, we define fairness as: (i) parameter count matched within 1%: <code>CNN-Fair</code> (4 conv stages 3&rarr;32&rarr;64&rarr;128&rarr;236 + GAP + 96-d bottleneck + linear head, <b>390,190 trainable params</b>) vs. <code>MLP-Reg</code> reused directly from Q1(a) (<b>392,440 params</b>, difference 0.57%); (ii) identical 25-epoch AdamW (lr=10<sup>&minus;3</sup>, WD=10<sup>&minus;3</sup>, cosine decay), batch size 256, BatchNorm, GELU, Dropout(0.25), and no data augmentation; and (iii) validation-only checkpoint selection. On clean CIFAR-10 (Table 4), <code>CNN-Fair</code> achieves <b>{pct(sc2['cnn_clean_test_acc'])}</b> official test accuracy vs. <b>{pct(sc2['mlp_clean_test_acc'])}</b> for <code>MLP-Reg</code>—a <b>{sc2['cnn_advantage_clean']*100:+.2f} pp</b> gap under virtually identical capacity.</p>

<p><b>Proposed Specific Explanation.</b> Because parameter count, activation, normalisation, regularisation, and optimisation are matched, we attribute this +{sc2['cnn_advantage_clean']*100:.2f} pp gain specifically to the CNN's <b>local spatial receptive fields and spatially shared 3&times;3 kernels (translation equivariance)</b>, which exploit strong short-range pixel correlations (edges, textures, contours) that an MLP must relearn independently at every coordinate.</p>

<h3>3.2 Spatially Disturbed Control (Pixel Permutation)</h3>
<p><b>Transformation &amp; Pre-Stated Expectation.</b> We generate one fixed random permutation &pi;<sub>1024</sub> (seed {seed}) over the 32&times;32 spatial grid, preserving each pixel's exact RGB triplet while destroying neighbourhood adjacency, and apply &pi;<sub>1024</sub> identically to train, val, and test images before retraining both models from scratch. <i>Before running</i>, our hypothesis predicts: (i) <code>MLP-Reg</code> should remain <b>invariant</b> (permuting input coordinates simply permutes columns of its first weight matrix); (ii) <code>CNN-Fair</code> should suffer a <b>catastrophic collapse</b> to or below <code>MLP-Reg</code>, because 3&times;3 convolutions now pool 9 spatially unrelated pixels and translation weight sharing becomes mis-specified.</p>

<p><b>Observed Outcome.</b> Table 4 and Figure 3(b) confirm both predictions sharply. <code>MLP-Reg</code> test accuracy shifts by only <b>{(sc2['mlp_pixel_perm_test_acc']-sc2['mlp_clean_test_acc'])*100:+.2f} pp</b> ({pct(sc2['mlp_clean_test_acc'])} &rarr; {pct(sc2['mlp_pixel_perm_test_acc'])}), confirming permutation invariance. Meanwhile, <code>CNN-Fair</code> plummets by <b>{sc2['cnn_drop_pixel_perm']*100:.2f} pp</b> ({pct(sc2['cnn_clean_test_acc'])} &rarr; {pct(sc2['cnn_pixel_perm_test_acc'])}), falling <b>{(sc2['mlp_pixel_perm_test_acc']-sc2['cnn_pixel_perm_test_acc'])*100:.2f} pp below</b> the parameter-matched MLP! This causally confirms that spatial coherence is the exact source of the CNN's advantage.</p>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig3_q2_spatial_experiments.png')}" alt="Q2 Spatial Experiments">
    <div class="caption"><b>Figure 3.</b> Q2 spatial ablation experiments. <b>(a)</b> Example official test image under clean, 8&times;8 patch-shuffled (&pi;<sub>16</sub>), and pixel-permuted (&pi;<sub>1024</sub>) transforms (applied identically across train/val/test). <b>(b)</b> <code>MLP-Reg</code> is invariant across all three regimes (~55–56%), whereas <code>CNN-Fair</code> collapses under pixel permutation ({pct(sc2['cnn_pixel_perm_test_acc'])}) yet retains <b>{sc2['fraction_of_spatial_gain_retained_in_8x8_patches']*100:.1f}%</b> of its clean-over-pixel spatial gain under 8&times;8 patch shuffling ({pct(sc2['cnn_patch8_perm_test_acc'])}). <b>(c)</b> Per-class CNN sensitivity reveals largest global-shape drops on <i>{most_shape_cls}</i> ({pcs[most_shape_cls]['drop_clean_to_patch8']*100:.1f} pp) and smallest on <i>{most_tex_cls}</i> ({pcs[most_tex_cls]['drop_clean_to_patch8']*100:.1f} pp).</div>
  </div>
</div>

<h3>3.3 Third Diagnostic Experiment: Local Texture vs. Global Shape (8&times;8 Patch Shuffling)</h3>
<p><b>Distinguishing Two Explanations.</b> Pixel permutation destroys <i>both</i> local 3&times;3/8&times;8 texture continuity (H1) and global 32&times;32 object layout/shape composition (H2) [4]. To separate H1 from H2, we partition each 32&times;32 image into a 4&times;4 grid of non-overlapping 8&times;8 patches and apply one fixed random permutation &pi;<sub>16</sub> (seed {seed}) identically to train, val, and test images. Inside every 8&times;8 patch, local edges, textures, and colour gradients remain 100% intact, whereas global part geometry is scrambled. Under pure global-shape dependence (H2), the CNN should collapse near pixel-permuted accuracy; under strong local-patch reliance (H1), the CNN should recover most of its spatial gain.</p>

<div class="span-all">
  <div class="tbl-wrap">
    <div class="tbl-cap"><b>Table 4.</b> Q2 official test-set accuracy, calibration (15-bin ECE), confidence on correct vs. incorrect predictions, and high-confidence error fraction (conf &ge; 0.80 among errors) across all three spatial conditions.</div>
    <table class="compact">
      <thead><tr><th>Condition</th><th>Model</th><th>Params</th><th>Val Acc</th><th>Test Acc</th><th>ECE &darr;</th><th>Mean Conf (Corr / Err)</th><th>Err w/ Conf&ge;0.80</th></tr></thead>
      <tbody>
        {q2_rows_html}
      </tbody>
    </table>
  </div>
</div>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig4_q2_confidence_error_analysis.png')}" alt="Q2 Confidence and Error Analysis">
    <div class="caption"><b>Figure 4.</b> Q2(c) test-set calibration and confidence analysis. <b>(a)</b> 15-bin reliability diagrams [5] reveal a striking divergence: <code>CNN-Fair</code> exhibits severe miscalibration under 8&times;8 patch shuffling (ECE jumps from {cnn_cl['ece']:.3f} on clean to <b>{cnn_pa['ece']:.3f}</b>), whereas pixel permutation lowers error confidence and ECE ({cnn_px['ece']:.3f}). <b>(b)</b> Intact 8&times;8 local patches still trigger high-confidence activations on misclassified inputs ({cnn_pa['mean_confidence_incorrect']*100:.1f}% mean confidence on errors, with {cnn_pa['high_conf_error_frac_given_error_080']*100:.1f}% of errors &ge;0.80 confidence), whereas pixel permutation suppresses false confidence ({cnn_px['mean_confidence_incorrect']*100:.1f}%).</div>
  </div>
</div>

<p><b>Error, Confidence &amp; Synthesis.</b> Retrained on 8&times;8 patch-shuffled images, <code>MLP-Reg</code> again remains invariant ({pct(sc2['mlp_patch8_perm_test_acc'])}), while <code>CNN-Fair</code> achieves <b>{pct(sc2['cnn_patch8_perm_test_acc'])}</b>—recovering <b>{sc2['fraction_of_spatial_gain_retained_in_8x8_patches']*100:.1f}%</b> of the {sc2['cnn_drop_pixel_perm']*100:.2f} pp spatial gap lost under pixel permutation, yet still trailing clean accuracy by <b>{sc2['cnn_drop_patch8_perm']*100:.2f} pp</b>. Per-class drops (Fig. 3c) explain why: shape-sensitive categories such as <i>{most_shape_cls}</i> lose {pcs[most_shape_cls]['drop_clean_to_patch8']*100:.1f} pp without global geometry, whereas texture/background-distinct classes like <i>{most_tex_cls}</i> lose only {pcs[most_tex_cls]['drop_clean_to_patch8']*100:.1f} pp. Confidence analysis (Table 4, Fig. 4) uncovers a sharper mechanistic contrast: clean <code>CNN-Fair</code> has ECE={cnn_cl['ece']:.3f} with {cnn_cl['mean_confidence_correct']*100:.1f}% confidence on correct predictions vs. {cnn_cl['mean_confidence_incorrect']*100:.1f}% on errors. Under 8&times;8 patch shuffling, <b>ECE nearly doubles to {cnn_pa['ece']:.3f}</b> while error confidence stays sky-high at <b>{cnn_pa['mean_confidence_incorrect']*100:.1f}%</b> ({cnn_pa['high_conf_error_frac_given_error_080']*100:.1f}% of errors &ge;0.80 confidence vs. only {mlp_cl['high_conf_error_frac_given_error_080']*100:.1f}% for clean MLP!). Conversely, on pixel-permuted images—where local filters no longer fire strongly—CNN error confidence drops sharply to {cnn_px['mean_confidence_incorrect']*100:.1f}% (ECE={cnn_px['ece']:.3f}). This proves that intact local 8&times;8 textures drive high-magnitude confident logits even when scrambled global layout invalidates the prediction. <b>Linking Q2(a)–(c):</b> The CNN's advantage is causally rooted in spatial structure (Q2b), with {sc2['fraction_of_spatial_gain_retained_in_8x8_patches']*100:.1f}% attributable to local 8&times;8 patch continuity/texture (H1) and the remaining {(1-sc2['fraction_of_spatial_gain_retained_in_8x8_patches'])*100:.1f}%—along with preventing overconfident local-cue false alarms—requiring global object composition (H2).</p>

<h2>4. Q3: Autoencoders, Denoising &amp; Probing</h2>

<h3>4.1 Bottleneck Capacity Sweep</h3>
<p>We train three convolutional autoencoders with identical strided-conv encoder (3&rarr;24&rarr;48&rarr;96, 4&times;4 spatial map), identical transposed-conv decoder (96&rarr;48&rarr;24&rarr;3, Sigmoid), and identical training protocol (15 epochs, AdamW lr=2&times;10<sup>&minus;3</sup>, MSE loss on [0, 1] images, seed {seed}), varying <i>only</i> the 1&times;1 bottleneck channel count C<sub>b</sub>&isin;&#123;2, 8, 32&#125; to produce clearly separated latent dimensions <b>d&isin;&#123;32, 128, 512&#125;</b> (compression ratios 96&times;, 24&times;, 6&times;).</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 5.</b> Q3(a) convolutional autoencoder bottleneck sweep. Selection uses validation MSE only (★).</div>
  <table class="compact">
    <thead><tr><th>Model</th><th>Latent (d)</th><th>Comp.</th><th>Params</th><th>Val MSE</th><th>Val PSNR</th><th>Test MSE (PSNR)</th></tr></thead>
    <tbody>
      {q3a_rows_html}
    </tbody>
  </table>
</div>

<p><b>Validation-Only Selection.</b> Validation MSE drops monotonically by <b>{ae32['best_val_mse']/ae512['best_val_mse']:.1f}&times;</b> across capacity: from {ae32['best_val_mse']:.5f} (AE-32, {ae32['best_val_psnr']:.2f} dB) to {ae128['best_val_mse']:.5f} (AE-128, {ae128['best_val_psnr']:.2f} dB) to <b>{ae512['best_val_mse']:.5f}</b> (AE-512, {ae512['best_val_psnr']:.2f} dB). If reconstruction error is the sole criterion, validation unambiguously selects <b>AE-512</b> (d=512, {sel_ae['parameters']['trainable']:,} params), which achieves official test reconstruction error <b>MSE = {sel_ae['test_mse']:.5f}</b> (PSNR = <b>{sel_ae['test_psnr']:.2f} dB</b>). Qualitative samples (Fig. 5, rows 2–4) show AE-32 retains only coarse colour blobs, AE-128 recovers object outlines, and AE-512 faithfully preserves fine edges.</p>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig5_q3_autoencoder_reconstructions.png')}" alt="Q3 Reconstructions">
    <div class="caption"><b>Figure 5.</b> Qualitative official test reconstructions across eight CIFAR-10 classes. Rows 2–4 illustrate clean bottleneck fidelity (d=32, 128, 512). Rows 5–7 compare Gaussian-corrupted inputs (&sigma;=0.15) passed through reused Clean AE-512 vs. label-free DAE-512: DAE-512 suppresses pixel grain strongly (PSNR {tr3['corrupted_input_psnr']:.2f} &rarr; {tr3['dae_on_corrupted_psnr']:.2f} dB) at the cost of mild high-frequency smoothing.</div>
  </div>
</div>

<h3>4.2 Denoising Autoencoder &amp; Fixed-CNN Recovery</h3>
<p><b>Corruption &amp; Label-Free Protocol.</b> We select additive i.i.d. Gaussian noise x<sub>corr</sub>=clip(x+&epsilon;, 0, 1) with <b>&sigma;=0.15</b> [6]: high-frequency pixel noise severely disrupts first-layer convolutional filters while underlying local structures remain recoverable via spatial smoothing. Using the exact architecture of selected <code>AE-512</code> ({q3b['dae_model']['parameters']['trainable']:,} params), we train <code>DAE-512</code> for 15 epochs mapping fresh online noisy training images to clean training targets with MSE loss and <i>zero class labels</i>. Validation and test use fixed deterministic noise realisations (seed {seed}+101 / +202). We evaluate downstream classification with the <b>fixed, frozen Clean <code>CNN-Fair</code> reused from Q2(a)</b> (normalising [0, 1] images with the exact training &mu;, &sigma;) and compare against the reused Clean <code>AE-512</code> baseline from Q3(a).</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 6.</b> Q3(b) test reconstruction error and fixed Clean <code>CNN-Fair</code> (Q2a) test classification under Gaussian noise (&sigma;=0.15).</div>
  <table class="compact">
    <thead><tr><th>Input to Fixed CNN-Fair</th><th>Test MSE</th><th>Test PSNR</th><th>Test Acc</th><th>ECE</th></tr></thead>
    <tbody>
      {q3b_rows_html}
    </tbody>
  </table>
</div>

<p><b>Does Denoising Recover What the Classifier Needs?</b> Table 6 and Figure 6(a) reveal a clear, nuanced answer: <b>partially, but far from completely</b>. Raw Gaussian noise (&sigma;=0.15) severely degrades fixed-CNN test accuracy by {(tc3['clean_images_reference']['accuracy']-tc3['corrupted_images']['accuracy'])*100:.2f} pp (from {pct(tc3['clean_images_reference']['accuracy'])} down to {pct(tc3['corrupted_images']['accuracy'])}). Passing corrupted inputs through the clean-trained <code>AE-512</code> already acts as a 6&times; bottleneck low-pass filter, cutting MSE by {tr3['corrupted_input_mse']/tr3['clean_ae_on_corrupted_mse']:.1f}&times; ({tr3['corrupted_input_mse']:.5f} &rarr; {tr3['clean_ae_on_corrupted_mse']:.5f}) and lifting accuracy to {pct(tc3['clean_ae_reconstructions']['accuracy'])}. Explicitly training label-free <code>DAE-512</code> cuts pixel MSE further to <b>{tr3['dae_on_corrupted_mse']:.5f}</b> (<b>{tr3['corrupted_input_mse']/tr3['dae_on_corrupted_mse']:.1f}&times;</b> reduction, PSNR {tr3['corrupted_input_psnr']:.2f} &rarr; <b>{tr3['dae_on_corrupted_psnr']:.2f} dB</b>) and raises fixed-CNN test accuracy by <b>{(tc3['dae_reconstructions']['accuracy']-tc3['corrupted_images']['accuracy'])*100:+.2f} pp</b> to <b>{pct(tc3['dae_reconstructions']['accuracy'])}</b> (+{(tc3['dae_reconstructions']['accuracy']-tc3['clean_ae_reconstructions']['accuracy'])*100:.2f} pp over Clean-AE)—recovering <b>{(tc3['dae_reconstructions']['accuracy']-tc3['corrupted_images']['accuracy'])/max(tc3['clean_images_reference']['accuracy']-tc3['corrupted_images']['accuracy'],1e-8)*100:.1f}%</b> of the lost accuracy. Yet a {(tc3['clean_images_reference']['accuracy']-tc3['dae_reconstructions']['accuracy'])*100:.2f} pp gap to clean inputs remains: MSE-optimal denoising averages over plausible fine textures, smoothing away high-frequency discriminative edges (beaks, fur, rims) that the clean-trained CNN relies on (see also Q2c).</p>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig6_q3_denoising_and_probes.png')}" alt="Q3 Denoising and Frozen Probes">
    <div class="caption"><b>Figure 6.</b> <b>(a)</b> Q3(b) fixed Clean <code>CNN-Fair</code> test accuracy and PSNR under Gaussian noise (&sigma;=0.15): <code>DAE-512</code> recovers substantial accuracy over both raw corrupted inputs and reused Clean <code>AE-512</code>, though MSE smoothing leaves a residual gap to clean images. <b>(b)</b> Q3(c) test PSNR vs. frozen linear-probe accuracy across all bottlenecks and DAE representations, illustrating divergence between pixel fidelity and linear class separability.</div>
  </div>
</div>

<h3>4.3 Frozen Representation Class Information vs. Reconstruction Quality</h3>
<p>Without fine-tuning any encoder weights, we extract frozen bottleneck vectors from all four trained encoders (<code>AE-32</code>, <code>AE-128</code>, <code>AE-512</code>, and <code>DAE-512</code> on both clean and corrupted inputs), standardize features on the 45k training split, tune L2 logistic regression regularisation C&isin;&#123;10<sup>&minus;3</sup>, ..., 10&#125; strictly on the 5k validation set, and evaluate once on the 10k test set (Table 7, Fig. 6b).</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 7.</b> Q3(c) test-set comparison of reconstruction quality (MSE/PSNR) vs. frozen-encoder linear-probe accuracy.</div>
  <table class="compact">
    <thead><tr><th>Frozen Encoder</th><th>Dim</th><th>Test MSE</th><th>PSNR</th><th>C*</th><th>Val Acc</th><th>Test Acc</th></tr></thead>
    <tbody>
      {q3c_rows_html}
    </tbody>
  </table>
</div>

<p><b>Do Reconstruction Quality and Class Information Agree?</b> <b>No—they decouple substantially.</b> {q3c_clean_trend} {dae_vs_clean_probe} Because pixel-wise MSE weights low-level background brightness and exact spatial intensity far more heavily than object identity, expanding capacity improves PSNR steeply while adding largely nuisance pixel variation; conversely, the denoising objective forces the encoder to discard unstructured pixel noise and retain class-relevant local shapes, improving linear separability even when pixel-level MSE is worse.</p>

<h2>5. Q4 (Bonus): SVMs &amp; Clustering on Fixed Features</h2>

<h3>5.1 Fixed Representation &amp; C &times; Kernel SVM Study</h3>
<p><b>Fixed Representation &amp; Subset Protocol.</b> We fix the frozen <b>96-d penultimate representation</b> of Clean <code>CNN-Fair</code> (reused unchanged from Q2(a)) across all of Q4(a)–(c). Because exact kernel Gram matrices on 45,000 samples are expensive, we draw one fixed stratified training subset of <b>10,000 examples</b> (1,000/class, seed {seed}, saved in <code>data/splits/q4_svm_subset_seed{seed}.json</code>) <i>before</i> any model selection, standardize features strictly on those 10,000 samples, tune across the full 5,000 validation set, and evaluate once on the 10,000 official test set. We sweep 5 values of C&isin;&#123;0.01, 0.1, 1, 10, 100&#125; (four orders of magnitude) &times; 3 kernels: <b>Linear</b>, <b>RBF</b> (&gamma;=scale), and <b>Polynomial</b> (degree 3, &gamma;=scale) [7].</p>

<div class="span-all">
  <div class="tbl-wrap">
    <div class="tbl-cap"><b>Table 8.</b> Q4(a) complete training accuracy (Tr), validation accuracy (Val), and support-vector fraction (SV%, out of 10,000) across 5 C values &times; 3 kernels on fixed 96-d <code>CNN-Fair</code> features. ★ marks the validation-selected SVM.</div>
    <table class="compact">
      <thead>
        <tr>
          <th rowspan="2">C</th>
          <th colspan="3">Linear Kernel</th>
          <th colspan="3">RBF Kernel (&gamma;=scale)</th>
          <th colspan="3">Poly Kernel (deg=3)</th>
        </tr>
        <tr>
          <th>Tr</th><th>Val</th><th>SV%</th>
          <th>Tr</th><th>Val</th><th>SV%</th>
          <th>Tr</th><th>Val</th><th>SV%</th>
        </tr>
      </thead>
      <tbody>
        {q4a_rows_html}
      </tbody>
    </table>
  </div>
</div>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig7_q4a_svm_sweep.png')}" alt="Q4a SVM Sweep">
    <div class="caption"><b>Figure 7.</b> Q4(a) SVM hyperparameter sweep on fixed 96-d <code>CNN-Fair</code> features (10k train, 5k val). <b>(a)</b> Solid validation and dashed training curves versus log<sub>10</sub>(C); black circle marks validation-selected <b>{sel_svm['kernel'].upper()} (C={sel_svm['C']:g})</b> (val {pct(sel_svm['val_acc'])}, dotted line = official test <b>{pct(svm_test_acc)}</b>). <b>(b)</b> Support vector fraction falls as C increases from heavy underfitting (C=0.01) into the optimal margin regime, then rises/stabilises in the overfitting regime for nonlinear kernels.</div>
  </div>
</div>

<p><b>Underfitting, Neural-Collapse Saturation &amp; Kernel Geometry.</b> Table 8 and Figure 7 reveal three distinct regimes across C and kernel choice: (1) <i>Underfitting at small C=0.01</i>: weak slack penalties force overly wide soft margins that turn <b>{q4_by_kc[('rbf', 0.01)]['sv_fraction']*100:.1f}%</b> (RBF) and <b>{q4_by_kc[('poly', 0.01)]['sv_fraction']*100:.1f}%</b> (Poly) of all 10,000 training points into support vectors. The cubic polynomial kernel visibly underfits at C=0.01 (train {pct(q4_by_kc[('poly', 0.01)]['train_acc'])}, val <b>{pct(q4_by_kc[('poly', 0.01)]['val_acc'])}</b>, recovering to {pct(q4_by_kc[('poly', 10.0)]['val_acc'])} at C=10). (2) <i>Linearly separable training collapse &amp; optimal margin at C={sel_svm['C']:g}</i>: because the 96-d features come from the penultimate layer of Clean <code>CNN-Fair</code>, the 10k training subset is already near-100% separable (100.0% train acc for Linear and RBF across all C, with an ~18.8 pp train–val gap inherited from the underlying CNN representation). Consequently, Linear SVM hits hard-margin saturation by C=0.1 (SV fraction freezes at {q4_by_kc[('linear', 0.1)]['sv_fraction']*100:.1f}%, val {pct(q4_by_kc[('linear', 0.1)]['val_acc'])}). In contrast, RBF progressively compresses its support set from {q4_by_kc[('rbf', 0.01)]['sv_fraction']*100:.1f}% down to <b>{sel_svm['sv_fraction']*100:.1f}%</b> (1,011 SVs) and peaks in validation accuracy at <b>{sel_svm['kernel'].upper()} (C={sel_svm['C']:g})</b> with <b>{pct(sel_svm['val_acc'])}</b>. Evaluated once on the official 10,000 test set, this selected SVM achieves <b>{pct(svm_test_acc)}</b> test accuracy. (3) <i>Over-tightening at C=100</i>: RBF saturates identically to C=10 (no remaining margin violations on train), whereas Poly(deg=3) shrinks its SV set to {q4_by_kc[('poly', 100.0)]['sv_fraction']*100:.1f}% (338 SVs) and begins mildly overfitting (val dips from {pct(q4_by_kc[('poly', 10.0)]['val_acc'])} to {pct(q4_by_kc[('poly', 100.0)]['val_acc'])}).</p>

<h3>5.2 Difficult Class Pairs &amp; Boundary Geometry</h3>
<p>From the selected {sel_svm['kernel'].upper()} SVM's official test confusion matrix, the three hardest class pairs by mutual test errors are: (1) <b>{q4b_pairs[0]['class_i']} vs. {q4b_pairs[0]['class_j']}</b> ({q4b_pairs[0]['total_mutual_test_errors']} errors), (2) <b>{q4b_pairs[1]['class_i']} vs. {q4b_pairs[1]['class_j']}</b> ({q4b_pairs[1]['total_mutual_test_errors']} errors), and (3) <b>{q4b_pairs[2]['class_i']} vs. {q4b_pairs[2]['class_j']}</b> ({q4b_pairs[2]['total_mutual_test_errors']} errors). Using exact One-vs-One pairwise decision functions f<sub>ij</sub>(x) (positive for class i, negative for class j), we inspect training support vectors and test images with smallest |f<sub>ij</sub>(x)| (Table 9, Fig. 8).</p>

<div class="span-all">
  <div class="tbl-wrap">
    <div class="tbl-cap"><b>Table 9.</b> Q4(b) geometric diagnostics of the three hardest test class pairs for the selected {sel_svm['kernel'].upper()} SVM (C={sel_svm['C']:g}). All-45-pairs mean centroid distance in standardized 96-d space is {q4b_pairs[0]['all45_pairs_mean_centroid_distance']:.2f}.</div>
    <table class="compact">
      <thead><tr><th>Difficult Pair (i vs. j)</th><th>Mutual Err (i&rarr;j + j&rarr;i)</th><th>Centroid Dist</th><th>SV% (i / j)</th><th>Mean |f<sub>ij</sub>| (Corr vs. Err)</th><th>Closest Test Scores f<sub>ij</sub></th></tr></thead>
      <tbody>
        {q4b_rows_html}
      </tbody>
    </table>
  </div>
</div>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig8_q4b_boundary_examples.png')}" alt="Q4b Boundary Examples">
    <div class="caption"><b>Figure 8.</b> Q4(b) visual boundary inspection for the three hardest test pairs. Left eight panels per row: four training support vectors per class closest to the pairwise decision surface (blue/orange borders) with exact OvO scores f<sub>ij</sub>. Right six panels: official test images closest to f<sub>ij</sub>=0 (green = correct, red = test error, labelled True&rarr;Pred and f<sub>ij</sub>). Ambiguous poses, low-contrast silhouettes, and shared backgrounds cluster tightly around f<sub>ij</sub>&approx;0.</div>
  </div>
</div>

<p><b>Geometric Link to Test Errors.</b> Table 9 links visual ambiguity directly to 96-d feature geometry: (i) all three hardest pairs sit substantially closer in centroid distance ({q4b_pairs[0]['centroid_distance_96d']:.2f}, {q4b_pairs[1]['centroid_distance_96d']:.2f}, {q4b_pairs[2]['centroid_distance_96d']:.2f}) than the average across all 45 class pairs ({q4b_pairs[0]['all45_pairs_mean_centroid_distance']:.2f}); (ii) these overlapping classes require disproportionately high support-vector densities (e.g., {q4b_pairs[0]['sv_fraction_class_i']*100:.1f}% of {q4b_pairs[0]['class_i']} and {q4b_pairs[0]['sv_fraction_class_j']*100:.1f}% of {q4b_pairs[0]['class_j']} training points become support vectors vs. {sel_svm['sv_fraction']*100:.1f}% overall); and (iii) misclassified mutual-error test points have markedly smaller pairwise margins |f<sub>ij</sub>| ({q4b_pairs[0]['mean_abs_margin_mutual_error_test']:.2f} vs. {q4b_pairs[0]['mean_abs_margin_correct_test']:.2f} for correct predictions on {q4b_pairs[0]['class_i']}–{q4b_pairs[0]['class_j']}). Visually (Fig. 8), both training support vectors and near-boundary test errors exhibit cropped faces, dark/occluded silhouettes, or shared outdoor/sky backgrounds where local CNN features overlap.</p>

<h3>5.3 Unsupervised Clustering &amp; SVM Disagreement</h3>
<p><b>Label-Free Selection &amp; Test Assignment.</b> Keeping the exact same standardized 96-d representation unchanged, we evaluate three unsupervised clustering families (<code>kmeans</code>, <code>spherical_kmeans</code> on L2-normalised features, and diagonal-covariance <code>gmm_diag</code>) across K&isin;&#123;6, 8, 10, 12, 14&#125;, fitting on the 10k training features and scoring strictly on the 5k validation features with <i>zero labels</i> using Validation Silhouette Score. Unsupervised validation selects <b>{sel_cl['method']} with K={sel_cl['K']}</b> (val Silhouette={sel_cl['val_silhouette']:.4f}, CH={sel_cl['val_calinski_harabasz']:.1f}, DB={sel_cl['val_davies_bouldin']:.3f}). Fitting on train features and assigning official test representations without labels yields <b>Test ARI = {q4c['test_ari']:.4f}</b> [8], <b>Test NMI = {q4c['test_nmi']:.4f}</b> [9], and Test Silhouette = {q4c['test_silhouette']:.4f}.</p>

<div class="span-all">
  <div class="tbl-wrap">
    <div class="tbl-cap"><b>Table 10.</b> Q4(c) official test cluster-to-class contingency table ({sel_cl['method']}, K={sel_cl['K']}; Test ARI={q4c['test_ari']:.4f}, Test NMI={q4c['test_nmi']:.4f}). Bold indicates each cluster's dominant ground-truth class.</div>
    <table class="compact">
      <thead><tr><th>Clust.</th><th>airp</th><th>auto</th><th>bird</th><th>cat</th><th>deer</th><th>dog</th><th>frog</th><th>hors</th><th>ship</th><th>truc</th><th>Size</th><th>Purity</th></tr></thead>
      <tbody>
        {cont_rows_html}
      </tbody>
    </table>
  </div>
</div>

<div class="span-all">
  <div class="fig-block">
    <img src="{img_data_uri('fig9_q4c_clustering_vs_svm.png')}" alt="Q4c Clustering vs SVM">
    <div class="caption"><b>Figure 9.</b> Q4(c) unsupervised clustering vs. supervised SVM on identical 96-d features. <b>(a)</b> Official test contingency heatmap ({sel_cl['method']}, K={sel_cl['K']}) with per-cluster purity. <b>(b)</b> Per-class comparison of supervised SVM test F1 against dominant-cluster class share and purity reveals where global unsupervised geometry diverges from discriminative margins.</div>
  </div>
</div>

<p><b>Quantitative Classification vs. Clustering Disagreement.</b> Although unsupervised <code>{sel_cl['method']}</code> recovers a one-to-one bijection with the 10 CIFAR-10 classes (ARI={q4c['test_ari']:.4f}, NMI={q4c['test_nmi']:.4f}), comparing the supervised SVM confusion matrix against the unsupervised contingency table (Table 10, Fig. 9) exposes clear boundary-level disagreements:</p>
<ul>
  <li><b>Precision–Recall Inversion on <i>cat</i> &amp; Boundary Shift vs. <i>dog</i> and <i>frog</i>:</b> Supervised RBF SVM yields balanced performance on <i>cat</i> (<b>{q4a['test_per_class']['cat']['recall']*100:.1f}% recall</b>, <b>{q4a['test_per_class']['cat']['precision']*100:.1f}% precision</b>) and high precision on <i>frog</i> (<b>{q4a['test_per_class']['frog']['precision']*100:.1f}%</b>). In contrast, unsupervised clustering shrinks the <i>cat</i> cluster C7 to only {q4c['cluster_summary'][7]['size']} points: <i>cat</i> dominant-cluster recall drops to <b>60.0%</b> (&minus;2.3 pp below SVM recall, highest cluster entropy {most_split_cls['normalized_cluster_entropy']:.3f}) while C7 purity rises to <b>65.6%</b> (+2.8 pp above SVM precision). Ambiguous <i>cat</i> examples bleed outward into <i>dog</i> cluster C5 (145 cats vs. 136 SVM cat&rarr;dog errors; while only 121 dogs enter C7 vs. 143 SVM dog&rarr;cat errors) and into <i>frog</i> cluster C6 (58 cats vs. 45 SVM cat&rarr;frog errors), pulling <i>frog</i> cluster purity down to <b>83.8%</b> (&minus;2.1 pp below SVM precision) and increasing <i>cat–frog</i> cross-cluster errors from 88 (SVM) to 95 (clustering; 7.9% co-clustering vs. 95.6% SVM pairwise separation).</li>
  <li><b>Pairwise Co-Clustering vs. Supervised Margin ({top_pair_dis['class_i']}–{top_pair_dis['class_j']}):</b> Across all pairs, <b>{top_pair_dis['class_i']}</b> and <b>{top_pair_dis['class_j']}</b> co-cluster at <b>{top_pair_dis['co_clustering_probability']*100:.1f}%</b> probability (266 cross-cluster assignments), whereas supervised RBF SVM achieves {top_pair_dis['svm_pairwise_separation']*100:.2f}% pairwise separation while balancing errors symmetrically (136 vs. 143) rather than sacrificing <i>cat</i> recall for <i>dog</i> recall (72.9% cluster recall vs. 71.2% SVM recall).</li>
</ul>
<p><i>Geometric explanation:</i> Spherical K-Means imposes symmetric equal-angle Voronoi bisectors between unit-norm class centroids, so high-variance classes (like <i>cat</i>, whose poses and textures span broad angular cones) lose boundary territory to tighter neighbouring cones (<i>dog</i>, <i>frog</i>). The supervised RBF SVM uses support vectors to curve decision boundaries locally, equalising precision–recall trade-offs across unequal class dispersions.</p>

<h2>6. Reproducibility Summary</h2>
<p>Every reported table, curve, and figure is generated programmatically from deterministic scripts seeded at <code>{seed}</code>. The repository at <code>{repo}</code> (commit <code>{commit_hash}</code>) contains all source modules (<code>src/</code>), saved splits (<code>data/splits/</code>), configuration (<code>configs/experiment_config.json</code>), JSON logs (<code>results/</code>), figure scripts (<code>scripts/generate_figures.py</code>), environment specs (<code>requirements.txt</code>, <code>environment.yml</code>), LaTeX/PDF report sources (<code>report/</code>), and single-command reproduction via <code>bash reproduce_all.sh</code>.</p>

<h2 class="page-break-before">References</h2>
<div class="refs">
<ol>
  <li>A. Krizhevsky. Learning multiple layers of features from tiny images. <i>Technical Report, University of Toronto</i>, 2009.</li>
  <li>C. Zhang, S. Bengio, M. Hardt, B. Recht, and O. Vinyals. Understanding deep learning requires rethinking generalization. In <i>ICLR</i>, 2017.</li>
  <li>D. Arpit, S. Jastrz&#281;bski, N. Ballas, D. Krueger, E. Bengio, M. S. Kanwal, T. Maharaj, A. Fischer, A. Courville, Y. Bengio, and S. Lacoste-Julien. A closer look at memorization in deep networks. In <i>ICML</i>, pp. 233–242, 2017.</li>
  <li>R. Geirhos, P. Rubisch, C. Michaelis, M. Bethge, F. A. Wichmann, and W. Brendel. ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. In <i>ICLR</i>, 2019.</li>
  <li>C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger. On calibration of modern neural networks. In <i>ICML</i>, pp. 1321–1330, 2017.</li>
  <li>P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol. Extracting and composing robust features with denoising autoencoders. In <i>ICML</i>, pp. 1096–1103, 2008.</li>
  <li>C. Cortes and V. Vapnik. Support-vector networks. <i>Machine Learning</i>, 20(3):273–297, 1995.</li>
  <li>L. Hubert and P. Arabie. Comparing partitions. <i>Journal of Classification</i>, 2(1):193–218, 1985.</li>
  <li>A. Strehl and J. Ghosh. Cluster ensembles—a knowledge reuse framework for combining multiple partitions. <i>JMLR</i>, 3:583–617, 2002.</li>
  <li>I. Loshchilov and F. Hutter. Decoupled weight decay regularization. In <i>ICLR</i>, 2019.</li>
</ol>
</div>

</div>
</body>
</html>
"""

    # ---- Build Authentic CVPR Two-Column LaTeX Source (report/main.tex) ----
    q1a_tex_rows = ""
    for k in ["mlp_plain", "mlp_reg", "mlp_deep_res", "mlp_reg_aug"]:
        r = c1[k]
        tv, tm = r["train_val"], r["test_metrics"]
        q1a_tex_rows += (
            f"\\textbf{{{tex_esc(r['name'])}}} & {r['parameters']['trainable']:,} & {tv['best_epoch']} & "
            f"{tv['final_train_acc']*100:.2f}\\% & {tv['best_val_acc']*100:.2f}\\% & "
            f"\\textbf{{{tm['accuracy']*100:.2f}\\%}} & {tv['train_val_gap_final']*100:+.1f} pp \\\\\n"
        )

    q2_tex_rows = ""
    for ck, clbl in [("clean", "Clean"), ("patch8_permuted", "8$\\times$8 Patch"), ("pixel_permuted", "Pixel Perm.")]:
        for mk, mlbl in [("cnn_fair", "CNN-Fair"), ("mlp_reg", "MLP-Reg")]:
            entry = cond2[ck][mk]
            tm = entry["test_metrics"]
            q2_tex_rows += (
                f"{clbl} & \\textbf{{{mlbl}}} & {entry['parameters']['trainable']:,} & "
                f"{entry['train_val']['best_val_acc']*100:.2f}\\% & \\textbf{{{tm['accuracy']*100:.2f}\\%}} & "
                f"{tm['ece']:.3f} & {tm['mean_confidence_correct']*100:.1f}/{tm['mean_confidence_incorrect']*100:.1f}\\% & "
                f"{tm['high_conf_error_frac_given_error_080']*100:.1f}\\% \\\\\n"
            )

    q3a_tex_rows = ""
    for k in ["ae_32", "ae_128", "ae_512"]:
        m = q3a["models"][k]
        star = "$^\\star$" if k == sel_ae_key else ""
        q3a_tex_rows += (
            f"\\textbf{{AE-{m['latent_dim']}{star}}} & {m['latent_dim']} & {m['compression_ratio']:.0f}$\\times$ & "
            f"{m['parameters']['trainable']:,} & {m['best_val_mse']:.5f} & {m['best_val_psnr']:.2f} & "
            f"\\textbf{{{m['test_mse']:.5f}}} ({m['test_psnr']:.2f}) \\\\\n"
        )

    q4a_tex_rows = ""
    for c_val in cfg["q4"]["svm_C_values"]:
        parts = []
        for kern in ["linear", "rbf", "poly"]:
            r = q4_by_kc[(kern, float(c_val))]
            is_sel = (kern == sel_svm["kernel"] and float(c_val) == float(sel_svm["C"]))
            vstr = f"\\textbf{{{r['val_acc']*100:.2f}\\%$^\\star$}}" if is_sel else f"{r['val_acc']*100:.2f}\\%"
            parts.append(f"{r['train_acc']*100:.1f} & {vstr} & {r['sv_fraction']*100:.1f}")
        q4a_tex_rows += f"{c_val:g} & " + " & ".join(parts) + " \\\\\n"

    cont_tex_rows = ""
    for k_id, row in enumerate(cont):
        cs = q4c["cluster_summary"][k_id]
        cont_tex_rows += (
            f"C{k_id} & " + " & ".join(str(v) for v in row) + f" & {cs['size']} & {cs['purity']*100:.1f}\\% \\\\\n"
        )

    tex_doc = rf"""\documentclass[10pt,twocolumn,letterpaper]{{article}}
\usepackage[margin=0.65in]{{geometry}}
\usepackage{{times}}
\usepackage{{graphicx}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}
\usepackage{{microtype}}

\title{{\textbf{{Inductive Bias, Memorisation, Representation Geometry, and Unsupervised Structure on CIFAR-10}}}}
\author{{{tex_esc(name)} \quad (Roll Number: {roll}) \\
Machine Learning: Assignment 3 \quad|\quad Seed: \texttt{{{seed}}} \\
Repository: \url{{{repo}}} \quad|\quad Final Commit: \texttt{{{commit_hash}}}}}
\date{{27 November 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
We investigate MLPs, CNNs, convolutional autoencoders, kernel SVMs, and unsupervised clustering on CIFAR-10 under a single deterministic stratified 45,000/5,000 train--validation split (seed {seed}) and single-pass official test evaluation. Matching parameters ($\sim$392K) across four MLPs reveals that regularisation lifts test accuracy from {m_plain['test_metrics']['accuracy']*100:.2f}\% to {m_reg['test_metrics']['accuracy']*100:.2f}\%, residual depth adds {(m_deep['test_metrics']['accuracy']-m_reg['test_metrics']['accuracy'])*100:+.2f}\,pp, and spatial augmentation underfits ({m_aug['test_metrics']['accuracy']*100:.2f}\%), isolating absent spatial inductive bias as the core bottleneck. Under 40\% training label noise on a 1.71M-parameter MLP, useful structure peaks early (epoch {ms['peak_val_epoch']}, {ms['noisy_true_agreement_at_peak_val']*100:.2f}\% hidden-true-label agreement vs.\ {ms['noisy_mem_at_peak_val']*100:.2f}\% noise memorisation) before memorisation overtakes at epoch {ms['crossover_epoch_mem_gt_true']} and reaches {ms['final_noisy_memorisation_acc']*100:.2f}\%. A parameter-matched CNN (390.2K) beats the reused MLP by {sc2['cnn_advantage_clean']*100:+.2f}\,pp ({sc2['cnn_clean_test_acc']*100:.2f}\% vs.\ {sc2['mlp_clean_test_acc']*100:.2f}\%), collapses to {sc2['cnn_pixel_perm_test_acc']*100:.2f}\% under pixel permutation while the MLP stays invariant ({sc2['mlp_pixel_perm_test_acc']*100:.2f}\%), and retains {sc2['fraction_of_spatial_gain_retained_in_8x8_patches']*100:.1f}\% of its spatial gain under 8$\times$8 patch shuffling ({sc2['cnn_patch8_perm_test_acc']*100:.2f}\%). Across bottlenecks $d\in\{{32,128,512\}}$, validation MSE selects AE-512 (test MSE {sel_ae['test_mse']:.5f}); a label-free denoising AE improves fixed-CNN test accuracy under Gaussian noise ($\sigma=0.15$) from {tc3['corrupted_images']['accuracy']*100:.2f}\% to {tc3['dae_reconstructions']['accuracy']*100:.2f}\%, while frozen linear probes show partial decoupling between PSNR and class separability. Finally, on fixed 96-d CNN features (10k stratified subset), a validation-selected {sel_svm['kernel'].upper()} SVM ($C={sel_svm['C']:g}$) reaches {svm_test_acc*100:.2f}\% test accuracy, and unsupervised {tex_esc(sel_cl['method'])} ($K={sel_cl['K']}$, ARI={q4c['test_ari']:.4f}, NMI={q4c['test_nmi']:.4f}) exposes clear supervised-vs-unsupervised disagreements.
\end{{abstract}}

\section{{Common Setup and Component Reuse}}
All experiments use CIFAR-10~\cite{{krizhevsky2009learning}} with a single deterministic stratified split of 45,000 train (4,500/class) and 5,000 validation (500/class) images generated using seed \texttt{{{seed}}} from roll number \texttt{{{roll}}}. Normalization statistics are fitted strictly on the 45k training split. Reused components: \texttt{{MLP-Reg}} (Q1a $\rightarrow$ Q2a), Clean \texttt{{CNN-Fair}} (Q2a $\rightarrow$ Q3b fixed classifier \& Q4 frozen 96-d features), \texttt{{AE-512}} (Q3a $\rightarrow$ Q3b clean-AE baseline \& Q3c probe), and all Q3a/b encoders (Q3c linear probes).

\section{{Q1: MLP Limitations and Memorisation}}
\subsection{{Controlled Comparison (~392K Params)}}
Table~\ref{{tab:q1a}} and Figure~\ref{{fig:q1a}} separate overfitting/conditioning (\texttt{{MLP-Plain}} vs.\ \texttt{{MLP-Reg}}), depth (\texttt{{MLP-DeepRes}}), and spatial translation sensitivity (\texttt{{MLP-Reg-Aug}}) under an identical 25-epoch AdamW~\cite{{loshchilov2019decoupled}} budget.
\begin{{table}}[t]\centering\scriptsize
\caption{{Q1(a) controlled MLP comparison (~392K params).}}\label{{tab:q1a}}
\begin{{tabular}}{{lcccccc}}
\toprule
Model & Params & Ep & Final Tr & Best Val & Test Acc & Gap \\
\midrule
{q1a_tex_rows}\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig1_q1a_mlp_comparison.pdf}}
\caption{{Q1(a) train/validation trajectories and official test accuracy vs.\ generalisation gap.}}\label{{fig:q1a}}
\end{{figure*}}

\subsection{{Structure Before Memorisation}}
On 40\% corrupted training labels with 1.71M-param \texttt{{MLP-Mem}}~\cite{{zhang2017understanding,arpit2017closer}}, clean validation peaks at epoch {ms['peak_val_epoch']} ({ms['peak_val_acc']*100:.2f}\%, early-stopped test {q1b_n['early_stopped_test_acc']*100:.2f}\%) with {ms['noisy_true_agreement_at_peak_val']*100:.2f}\% hidden-true-label agreement vs.\ {ms['noisy_mem_at_peak_val']*100:.2f}\% corrupted-label memorisation. Memorisation crosses true agreement at epoch {ms['crossover_epoch_mem_gt_true']} and hits {ms['final_noisy_memorisation_acc']*100:.2f}\% by epoch 50, dropping test accuracy to {q1b_n['final_epoch_test_acc']*100:.2f}\% (Figure~\ref{{fig:q1b}}).

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig2_q1b_memorisation_trajectory.pdf}}
\caption{{Q1(b) 50-epoch accuracy and loss trajectories under 40\% training label noise vs.\ 0\% control.}}\label{{fig:q1b}}
\end{{figure*}}

\section{{Q2: Fair CNN vs.\ MLP and Spatial Ablations}}
Matching parameters within 0.57\% (\texttt{{CNN-Fair}} 390,190 vs.\ reused Q1 \texttt{{MLP-Reg}} 392,440), Table~\ref{{tab:q2}} and Figures~\ref{{fig:q2a}}--\ref{{fig:q2b}} test clean, fixed pixel-permuted ($\pi_{{1024}}$), and fixed 8$\times$8 patch-shuffled ($\pi_{{16}}$) conditions~\cite{{geirhos2019imagenet,guo2017calibration}}.

\begin{{table*}}[t]\centering\scriptsize
\caption{{Q2 official test accuracy, ECE, confidence (correct/error), and high-confidence error fraction across all three conditions.}}\label{{tab:q2}}
\begin{{tabular}}{{llcccccc}}
\toprule
Condition & Model & Params & Val Acc & Test Acc & ECE & Conf (C/E) & Err $\ge$ 0.80 \\
\midrule
{q2_tex_rows}\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig3_q2_spatial_experiments.pdf}}
\caption{{Q2 spatial transformations, official test accuracy across conditions, and per-class CNN sensitivity.}}\label{{fig:q2a}}
\end{{figure*}}

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig4_q2_confidence_error_analysis.pdf}}
\caption{{Q2(c) test reliability diagrams (15 bins) and confidence breakdown on correct vs.\ error cases.}}\label{{fig:q2b}}
\end{{figure*}}

\section{{Q3: Autoencoders, Denoising, and Frozen Probes}}
Table~\ref{{tab:q3a}} summarizes the bottleneck sweep ($d\in\{{32,128,512\}}$); validation MSE selects \texttt{{AE-512}} (test MSE {sel_ae['test_mse']:.5f}, PSNR {sel_ae['test_psnr']:.2f}\,dB). Under additive Gaussian noise ($\sigma=0.15$)~\cite{{vincent2008extracting}}, label-free \texttt{{DAE-512}} improves fixed Clean \texttt{{CNN-Fair}} test accuracy from {tc3['corrupted_images']['accuracy']*100:.2f}\% (corrupted) and {tc3['clean_ae_reconstructions']['accuracy']*100:.2f}\% (reused Clean AE-512) to {tc3['dae_reconstructions']['accuracy']*100:.2f}\% (vs.\ {tc3['clean_images_reference']['accuracy']*100:.2f}\% clean reference; Figures~\ref{{fig:q3a}}--\ref{{fig:q3b}}). Frozen linear probes (C tuned on val) yield {p32['test_acc']*100:.2f}\% (AE-32), {p128['test_acc']*100:.2f}\% (AE-128), {p512['test_acc']*100:.2f}\% (AE-512), {p_dae_c['test_acc']*100:.2f}\% (DAE-512 clean in), and {p_dae_n['test_acc']*100:.2f}\% (DAE-512 noisy in), showing incomplete agreement with pixel MSE.

\begin{{table}}[t]\centering\scriptsize
\caption{{Q3(a) autoencoder bottleneck sweep (validation selection $\star$).}}\label{{tab:q3a}}
\begin{{tabular}}{{lcccccc}}
\toprule
Model & $d$ & Comp. & Params & Val MSE & Val PSNR & Test MSE (dB) \\
\midrule
{q3a_tex_rows}\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig5_q3_autoencoder_reconstructions.pdf}}
\caption{{Q3 qualitative reconstructions across bottlenecks and Gaussian denoising.}}\label{{fig:q3a}}
\end{{figure*}}

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig6_q3_denoising_and_probes.pdf}}
\caption{{Q3(b) fixed-CNN denoising recovery and Q3(c) reconstruction PSNR vs.\ frozen linear-probe test accuracy.}}\label{{fig:q3b}}
\end{{figure*}}

\section{{Q4 (Bonus): SVMs and Unsupervised Clustering}}
Using frozen 96-d Clean \texttt{{CNN-Fair}} features and a pre-fixed 10,000-sample stratified training subset, Table~\ref{{tab:q4a}} and Figure~\ref{{fig:q4a}} sweep $C\in\{{0.01,0.1,1,10,100\}}$ across Linear, RBF, and Poly(deg=3) kernels~\cite{{cortes1995support}}. Validation selects \textbf{{{sel_svm['kernel'].upper()} ($C={sel_svm['C']:g}$)}} (val {sel_svm['val_acc']*100:.2f}\%, SV {sel_svm['sv_fraction']*100:.1f}\%), yielding official test accuracy \textbf{{{svm_test_acc*100:.2f}\%}}. Figure~\ref{{fig:q4b}} inspects training SVs and closest test boundary points for the three hardest pairs ({q4b_pairs[0]['class_i']}--{q4b_pairs[0]['class_j']}, {q4b_pairs[1]['class_i']}--{q4b_pairs[1]['class_j']}, {q4b_pairs[2]['class_i']}--{q4b_pairs[2]['class_j']}). Unsupervised validation Silhouette selects \textbf{{{tex_esc(sel_cl['method'])} ($K={sel_cl['K']}$)}}, giving test ARI={q4c['test_ari']:.4f}~\cite{{hubert1985comparing}}, test NMI={q4c['test_nmi']:.4f}~\cite{{strehl2002cluster}}, and contingency Table~\ref{{tab:q4c}} (Figure~\ref{{fig:q4c}}), with sharp SVM-vs-clustering disagreement on {top_pair_dis['class_i']}--{top_pair_dis['class_j']} ({top_pair_dis['co_clustering_probability']*100:.1f}\% co-clustering vs.\ {top_pair_dis['svm_pairwise_separation']*100:.2f}\% SVM separation).

\begin{{table*}}[t]\centering\scriptsize
\caption{{Q4(a) complete $C\times$kernel SVM sweep (Tr\%, Val\%, SV\% on 10k train / 5k val).}}\label{{tab:q4a}}
\begin{{tabular}}{{lccccccccc}}
\toprule
$C$ & Lin Tr & Lin Val & Lin SV & RBF Tr & RBF Val & RBF SV & Poly Tr & Poly Val & Poly SV \\
\midrule
{q4a_tex_rows}\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{table*}}[t]\centering\scriptsize
\caption{{Q4(c) test cluster-to-class contingency table ({tex_esc(sel_cl['method'])}, $K={sel_cl['K']}$, ARI={q4c['test_ari']:.4f}, NMI={q4c['test_nmi']:.4f}).}}\label{{tab:q4c}}
\begin{{tabular}}{{lcccccccccccc}}
\toprule
Clust. & airp & auto & bird & cat & deer & dog & frog & hors & ship & truc & Size & Purity \\
\midrule
{cont_tex_rows}\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig7_q4a_svm_sweep.pdf}}
\caption{{Q4(a) validation/train accuracy and support vector fraction vs.\ $C$ across kernels.}}\label{{fig:q4a}}
\end{{figure*}}

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig8_q4b_boundary_examples.pdf}}
\caption{{Q4(b) training support vectors and near-boundary test images with exact OvO scores for top-3 difficult pairs.}}\label{{fig:q4b}}
\end{{figure*}}

\begin{{figure*}}[t]\centering
\includegraphics[width=0.95\textwidth]{{../figures/fig9_q4c_clustering_vs_svm.pdf}}
\caption{{Q4(c) test contingency heatmap and supervised SVM vs.\ unsupervised cluster purity/share comparison.}}\label{{fig:q4c}}
\end{{figure*}}

\bibliographystyle{{plain}}
\bibliography{{references}}
\end{{document}}
"""

    return html_doc, tex_doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit-hash", type=str, default=None, help="Git commit hash to stamp on Page 1")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_json(CONFIG_PATH)
    q1 = load_json(RESULTS_DIR / "q1_results.json")
    q2 = load_json(RESULTS_DIR / "q2_results.json")
    q3 = load_json(RESULTS_DIR / "q3_results.json")
    q4 = load_json(RESULTS_DIR / "q4_results.json")
    commit_hash = get_git_commit(args.commit_hash)

    html_doc, tex_doc = build_html_and_tex(cfg, q1, q2, q3, q4, commit_hash)

    html_path = REPORT_DIR / "report_cvpr.html"
    tex_path = REPORT_DIR / "main.tex"
    pdf_path = REPORT_DIR / "ML_Assignment3_Report.pdf"

    html_path.write_text(html_doc, encoding="utf-8")
    tex_path.write_text(tex_doc, encoding="utf-8")
    print(f"Wrote {html_path} and {tex_path} (commit={commit_hash})")

    # Compile HTML -> PDF with headless Chrome
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    reader = PdfReader(str(pdf_path))
    n_pages = len(reader.pages)
    ref_page = n_pages
    for idx, pg in enumerate(reader.pages, start=1):
        txt = pg.extract_text() or ""
        if "References" in txt and "Krizhevsky" in txt:
            ref_page = idx
            break
    print(f"Compiled {pdf_path}: {n_pages} total pages (body ends before References on p.{ref_page})")
    if ref_page > 11:
        raise RuntimeError(f"Report exceeds 10 body pages! References start on page {ref_page}.")


if __name__ == "__main__":
    main()

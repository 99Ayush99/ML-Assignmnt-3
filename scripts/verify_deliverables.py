"""Automated integrity and deliverable verification script for ML Assignment 3."""

import json
from pathlib import Path
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def check(cond: bool, msg: str) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {msg}")
    if not cond:
        raise AssertionError(msg)


def main() -> None:
    print("=== Verifying ML Assignment 3 Deliverables ===")

    # 1. Split integrity
    split = json.loads((PROJECT_ROOT / "data/splits/cifar10_split_seed26001.json").read_text())
    check(split["roll_number"] == "M26CSE001" and split["seed"] == 26001, "Roll number M26CSE001 -> seed 26001")
    check(split["n_train"] == 45000 and split["n_val"] == 5000, "Exact 45,000 train / 5,000 val split")
    check(all(v == 4500 for v in split["train_class_counts"].values()), "Stratified train split (4,500/class)")
    check(all(v == 500 for v in split["val_class_counts"].values()), "Stratified val split (500/class)")
    check(len(set(split["train_indices"]).intersection(set(split["val_indices"]))) == 0, "Zero train-val overlap")

    q4_sub = json.loads((PROJECT_ROOT / "data/splits/q4_svm_subset_seed26001.json").read_text())
    check(q4_sub["n_subset"] == 10000 and all(v == 1000 for v in q4_sub["subset_class_counts"].values()), "Q4 fixed stratified 10,000 subset (1,000/class)")

    # 2. Q1 deliverables
    q1 = json.loads((PROJECT_ROOT / "results/q1_results.json").read_text())
    check(len(q1["q1a_comparison"]) >= 3, f"Q1(a) controlled comparison has {len(q1['q1a_comparison'])} models")
    for k, m in q1["q1a_comparison"].items():
        check("trainable" in m["parameters"] and "accuracy" in m["test_metrics"], f"Q1(a) {k} param count & test acc")
        check(len(m["train_val"]["history"]["val_acc"]) >= 20, f"Q1(a) {k} train/val curves recorded")
    q1b = q1["q1b_memorisation"]["noisy_40pct"]
    check(len(q1b["trajectory"]["epoch"]) == 50, "Q1(b) 50-epoch memorisation trajectory logged")
    check("milestones" in q1b, "Q1(b) trajectory milestones computed")

    # 3. Q2 deliverables
    q2 = json.loads((PROJECT_ROOT / "results/q2_results.json").read_text())
    for cond in ["clean", "pixel_permuted", "patch8_permuted"]:
        check(cond in q2["conditions"], f"Q2 condition '{cond}' present")
        for m in ["mlp_reg", "cnn_fair"]:
            tm = q2["conditions"][cond][m]["test_metrics"]
            check("accuracy" in tm and "ece" in tm and "confusion_matrix" in tm, f"Q2 {cond}/{m} test acc, ECE, CM")
    check(q2["conditions"]["clean"]["mlp_reg"]["reused_from"] == "Q1(a) MLP-Reg", "Q2(a) explicitly reuses Q1(a) MLP-Reg")

    # 4. Q3 deliverables
    q3 = json.loads((PROJECT_ROOT / "results/q3_results.json").read_text())
    check(len(q3["q3a_bottleneck_sweep"]["models"]) == 3, "Q3(a) 3 bottleneck autoencoders trained")
    check("selected_test_mse" in q3["q3a_bottleneck_sweep"], "Q3(a) selected clean AE test MSE recorded")
    tc = q3["q3b_denoising"]["test_classification_comparison"]
    for key in ["clean_images_reference", "corrupted_images", "clean_ae_reconstructions", "dae_reconstructions"]:
        check(key in tc, f"Q3(b) fixed CNN test evaluation on '{key}'")
    check(len(q3["q3c_representation_vs_reconstruction"]["probes"]) >= 4, "Q3(c) frozen linear probes for all AEs + DAE")

    # 5. Q4 Bonus deliverables
    q4 = json.loads((PROJECT_ROOT / "results/q4_results.json").read_text())
    check(len(q4["q4a_svm_sweep"]["sweep_table"]) == 15, "Q4(a) 5 C values x 3 kernels (15 settings) complete")
    check("test_accuracy" in q4["q4a_svm_sweep"], "Q4(a) selected SVM official test accuracy")
    check(len(q4["q4b_difficult_pairs"]) == 3, "Q4(b) 3 difficult class pairs with SVs and near-boundary test examples")
    q4c = q4["q4c_clustering"]
    check("test_ari" in q4c and "test_nmi" in q4c and "test_contingency_table" in q4c, "Q4(c) test ARI, NMI, contingency table")
    check(len(q4c["top_pairwise_disagreements"]) >= 1, "Q4(c) quantitative SVM vs clustering disagreement")

    # 6. Figures
    expected_figs = [
        "fig1_q1a_mlp_comparison.png",
        "fig2_q1b_memorisation_trajectory.png",
        "fig3_q2_spatial_experiments.png",
        "fig4_q2_confidence_error_analysis.png",
        "fig5_q3_autoencoder_reconstructions.png",
        "fig6_q3_denoising_and_probes.png",
        "fig7_q4a_svm_sweep.png",
        "fig8_q4b_boundary_examples.png",
        "fig9_q4c_clustering_vs_svm.png",
    ]
    for fn in expected_figs:
        p = PROJECT_ROOT / "figures" / fn
        check(p.exists() and p.stat().st_size > 10_000, f"Figure exists & non-empty: {fn}")

    # 7. CVPR Report PDF & LaTeX
    pdf_path = PROJECT_ROOT / "report/ML_Assignment3_Report.pdf"
    tex_path = PROJECT_ROOT / "report/main.tex"
    check(pdf_path.exists() and tex_path.exists(), "CVPR PDF and LaTeX source exist")
    reader = PdfReader(str(pdf_path))
    n_pages = len(reader.pages)
    p1_text = reader.pages[0].extract_text() or ""
    check("Ayush Pundir" in p1_text and "M26CSE001" in p1_text, "Page 1 contains Name and Roll Number")
    check("github.com/99Ayush99/ML-Assignmnt-3" in p1_text, "Page 1 contains GitHub repository link")
    # Count pages before References section
    ref_page = n_pages
    for idx, pg in enumerate(reader.pages, start=1):
        txt = pg.extract_text() or ""
        if "References" in txt and ("Krizhevsky" in txt or "[1]" in txt):
            ref_page = idx
            break
    check(ref_page <= 10, f"CVPR report body <= 10 pages excl. references (total={n_pages}, references start p.{ref_page})")

    # 8. Environment & reproduction files
    for f in ["README.md", "requirements.txt", "environment.yml", "reproduce_all.sh", "configs/experiment_config.json"]:
        check((PROJECT_ROOT / f).exists(), f"Repository file exists: {f}")

    print("\nALL DELIVERABLES VERIFIED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

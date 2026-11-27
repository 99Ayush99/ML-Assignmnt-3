"""Q4 (Bonus): SVM C x Kernel Sweep, Support Vectors & Near-Boundary Analysis, and Unsupervised Clustering."""

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC

from .data_setup import SEED, load_cifar10_splits
from .models import CNNFair
from .utils import CIFAR10_CLASSES, get_device, load_json, save_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.json"
RESULTS_PATH = PROJECT_ROOT / "results" / "q4_results.json"
CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"
CACHE_DIR = PROJECT_ROOT / "results" / "features_cache"


@torch.no_grad()
def extract_cnn_features(
    model: CNNFair,
    x: np.ndarray,
    batch_size: int = 512,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[i : i + batch_size]).to(device)
        outs.append(model.forward_features(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def ovo_pair_column_index(class_i: int, class_j: int, num_classes: int = 10) -> int:
    """Return column index of pair (i, j) (i < j) in sklearn SVC decision_function_shape='ovo'."""
    assert 0 <= class_i < class_j < num_classes
    pairs = [(a, b) for a in range(num_classes) for b in range(a + 1, num_classes)]
    return pairs.index((class_i, class_j))


def fit_and_predict_clusterer(
    method: str,
    k: int,
    z_train: np.ndarray,
    z_eval: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit unsupervised clusterer on z_train and assign cluster labels to z_train and z_eval."""
    if method == "kmeans":
        km = KMeans(n_clusters=k, n_init=15, random_state=SEED)
        tr_lbl = km.fit_predict(z_train)
        ev_lbl = km.predict(z_eval)
        return tr_lbl, ev_lbl, z_eval
    elif method == "spherical_kmeans":
        z_tr_u = normalize(z_train, norm="l2")
        z_ev_u = normalize(z_eval, norm="l2")
        km = KMeans(n_clusters=k, n_init=15, random_state=SEED)
        tr_lbl = km.fit_predict(z_tr_u)
        ev_lbl = km.predict(z_ev_u)
        return tr_lbl, ev_lbl, z_ev_u
    elif method == "gmm_diag":
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            n_init=3,
            max_iter=200,
            random_state=SEED,
        )
        gmm.fit(z_train)
        tr_lbl = gmm.predict(z_train)
        ev_lbl = gmm.predict(z_eval)
        return tr_lbl, ev_lbl, z_eval
    else:
        raise ValueError(f"Unknown clustering method: {method}")


def main() -> None:
    cfg = load_json(CONFIG_PATH)
    q4_cfg = cfg["q4"]
    device = get_device()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Running Q4 (Bonus) on device={device} (seed={SEED}) ===")

    # Load normalized splits for CNN feature extraction + unnormalized [0,1] splits for saving visual examples
    data_norm = load_cifar10_splits(normalized=True)
    data_raw = load_cifar10_splits(normalized=False)
    q4_idx = data_norm["q4_local_idx"]

    y_train_q4 = data_norm["y_train"][q4_idx]
    y_val = data_norm["y_val"]
    y_test = data_norm["y_test"]

    # Load frozen Clean CNN-Fair from Q2(a)
    cnn_ckpt = CKPT_DIR / "q2_cnn_clean.pt"
    assert cnn_ckpt.exists(), "Run Q2 before Q4 so q2_cnn_clean.pt exists."
    cnn = CNNFair(dropout=cfg["q2"]["dropout"]).to(device)
    cnn.load_state_dict(torch.load(cnn_ckpt, map_location="cpu"))
    cnn.eval()

    print("Extracting frozen 96-d penultimate features from Clean CNN-Fair (Q2a)...")
    z_train_raw = extract_cnn_features(cnn, data_norm["x_train"][q4_idx], device=device)
    z_val_raw = extract_cnn_features(cnn, data_norm["x_val"], device=device)
    z_test_raw = extract_cnn_features(cnn, data_norm["x_test"], device=device)

    # Standardize strictly using Q4 train subset
    scaler = StandardScaler()
    z_train = scaler.fit_transform(z_train_raw).astype(np.float32)
    z_val = scaler.transform(z_val_raw).astype(np.float32)
    z_test = scaler.transform(z_test_raw).astype(np.float32)
    print(f"  Feature shapes: train={z_train.shape}, val={z_val.shape}, test={z_test.shape}")

    # ------------------------------------------------------------------
    # Q4(a): Complete C x Kernel Sweep (Validation Selection ONLY)
    # ------------------------------------------------------------------
    print("\nRunning Q4(a) SVM C x Kernel sweep (15 models)...")
    sweep_rows: List[Dict] = []
    best_val_acc = -1.0
    best_setting = None
    best_svm = None

    for kernel in q4_cfg["svm_kernels"]:
        for c_val in q4_cfg["svm_C_values"]:
            t0 = time.time()
            kwargs = {"C": c_val, "kernel": kernel, "decision_function_shape": "ovo"}
            if kernel == "poly":
                kwargs["degree"] = q4_cfg["poly_degree"]
                kwargs["gamma"] = "scale"
            elif kernel == "rbf":
                kwargs["gamma"] = "scale"

            svm = SVC(**kwargs)
            svm.fit(z_train, y_train_q4)
            tr_acc = float(svm.score(z_train, y_train_q4))
            va_acc = float(svm.score(z_val, y_val))
            n_sv = int(len(svm.support_))
            sv_frac = float(n_sv / len(z_train))
            elapsed = time.time() - t0

            row = {
                "kernel": kernel,
                "C": float(c_val),
                "train_acc": round(tr_acc, 5),
                "val_acc": round(va_acc, 5),
                "train_val_gap": round(tr_acc - va_acc, 5),
                "n_support_vectors": n_sv,
                "sv_fraction": round(sv_frac, 5),
                "fit_time_sec": round(elapsed, 2),
            }
            sweep_rows.append(row)
            print(
                f"  kernel={kernel:6s} C={c_val:<6g} | tr={tr_acc*100:6.2f}% "
                f"val={va_acc*100:6.2f}% | SV={sv_frac*100:5.1f}% ({n_sv:4d}) | {elapsed:.1f}s"
            )

            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_setting = row
                best_svm = svm

    print(
        f"\nSelected SVM (by val acc ONLY): kernel={best_setting['kernel']}, "
        f"C={best_setting['C']} (val_acc={best_setting['val_acc']*100:.2f}%)"
    )

    # Single final evaluation on official 10,000 test set
    test_preds = best_svm.predict(z_test)
    test_acc = float((test_preds == y_test).mean())
    cm = np.zeros((10, 10), dtype=np.int64)
    for yt, yp in zip(y_test, test_preds):
        cm[int(yt), int(yp)] += 1

    per_class_svm = {}
    for c in range(10):
        tp = int(cm[c, c])
        fn = int(cm[c].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        per_class_svm[CIFAR10_CLASSES[c]] = {
            "precision": round(prec, 5),
            "recall": round(rec, 5),
            "f1": round(f1, 5),
            "correct": tp,
            "total": int(cm[c].sum()),
        }

    print(f"Selected SVM Official Test Accuracy: {test_acc*100:.2f}%")

    # ------------------------------------------------------------------
    # Q4(b): Top-3 Difficult Class Pairs, Training SVs & Near-Boundary Test Examples
    # ------------------------------------------------------------------
    print("\nRunning Q4(b) Difficult Class Pairs & Decision-Boundary Inspection...")
    all_pairs = []
    # Pairwise class centroid distances in standardized 96-d space
    centroids = np.array([z_train[y_train_q4 == c].mean(axis=0) for c in range(10)])
    pairwise_dists = {}
    for i in range(10):
        for j in range(i + 1, 10):
            dist = float(np.linalg.norm(centroids[i] - centroids[j]))
            pairwise_dists[(i, j)] = dist
            sym_err = int(cm[i, j] + cm[j, i])
            all_pairs.append((sym_err, i, j))
    mean_centroid_dist_all45 = float(np.mean(list(pairwise_dists.values())))

    all_pairs.sort(key=lambda t: t[0], reverse=True)
    top3_pairs = all_pairs[: q4_cfg["n_difficult_pairs"]]

    # OvO pairwise decision scores for training SVs and test set
    train_ovo = best_svm.decision_function(z_train)
    test_ovo = best_svm.decision_function(z_test)
    sv_indices = best_svm.support_
    sv_mask = np.zeros(len(z_train), dtype=bool)
    sv_mask[sv_indices] = True

    x_train_q4_01 = data_raw["x_train"][q4_idx]
    x_test_01 = data_raw["x_test"]

    difficult_pairs_out = []
    visual_payload = {}

    for rank, (sym_err, ci, cj) in enumerate(top3_pairs, start=1):
        col = ovo_pair_column_index(ci, cj, num_classes=10)
        tr_scores = train_ovo[:, col]
        te_scores = test_ovo[:, col]

        # Verify sign convention: positive favors ci, negative favors cj
        mean_ci = float(tr_scores[y_train_q4 == ci].mean())
        mean_cj = float(tr_scores[y_train_q4 == cj].mean())
        sign = 1.0 if mean_ci >= mean_cj else -1.0
        tr_scores = tr_scores * sign
        te_scores = te_scores * sign

        # Training SVs for class ci and cj closest to pairwise boundary (|f_ij| smallest)
        n_sv_each = q4_cfg["n_sv_per_class"]
        sv_ci_pool = np.where(sv_mask & (y_train_q4 == ci))[0]
        sv_cj_pool = np.where(sv_mask & (y_train_q4 == cj))[0]
        sv_ci_chosen = sv_ci_pool[np.argsort(np.abs(tr_scores[sv_ci_pool]))[:n_sv_each]]
        sv_cj_chosen = sv_cj_pool[np.argsort(np.abs(tr_scores[sv_cj_pool]))[:n_sv_each]]

        # Near-boundary test images belonging to {ci, cj} (smallest |f_ij|)
        te_pair_pool = np.where((y_test == ci) | (y_test == cj))[0]
        te_order = te_pair_pool[np.argsort(np.abs(te_scores[te_pair_pool]))]
        n_te_show = q4_cfg["n_boundary_test_per_pair"]
        te_chosen = te_order[:n_te_show]

        # Margin stats on all test points in {ci, cj}
        te_pair_correct = test_preds[te_pair_pool] == y_test[te_pair_pool]
        te_pair_mutual_err = ((y_test[te_pair_pool] == ci) & (test_preds[te_pair_pool] == cj)) | (
            (y_test[te_pair_pool] == cj) & (test_preds[te_pair_pool] == ci)
        )
        mean_abs_score_correct = float(np.abs(te_scores[te_pair_pool][te_pair_correct]).mean())
        mean_abs_score_mutual_err = (
            float(np.abs(te_scores[te_pair_pool][te_pair_mutual_err]).mean())
            if te_pair_mutual_err.any()
            else 0.0
        )

        # Save RGB images for visual grid
        prefix = f"pair{rank}_{CIFAR10_CLASSES[ci]}_{CIFAR10_CLASSES[cj]}"
        visual_payload[f"{prefix}_sv_i_imgs"] = x_train_q4_01[sv_ci_chosen]
        visual_payload[f"{prefix}_sv_j_imgs"] = x_train_q4_01[sv_cj_chosen]
        visual_payload[f"{prefix}_test_imgs"] = x_test_01[te_chosen]

        pair_record = {
            "rank": rank,
            "class_i_id": int(ci),
            "class_j_id": int(cj),
            "class_i": CIFAR10_CLASSES[ci],
            "class_j": CIFAR10_CLASSES[cj],
            "test_i_as_j": int(cm[ci, cj]),
            "test_j_as_i": int(cm[cj, ci]),
            "total_mutual_test_errors": int(sym_err),
            "centroid_distance_96d": round(pairwise_dists[(ci, cj)], 4),
            "all45_pairs_mean_centroid_distance": round(mean_centroid_dist_all45, 4),
            "sv_fraction_class_i": round(float(len(sv_ci_pool) / 1000.0), 4),
            "sv_fraction_class_j": round(float(len(sv_cj_pool) / 1000.0), 4),
            "mean_abs_margin_correct_test": round(mean_abs_score_correct, 4),
            "mean_abs_margin_mutual_error_test": round(mean_abs_score_mutual_err, 4),
            "training_support_vectors_i": [
                {
                    "q4_train_local_idx": int(idx),
                    "true_class": CIFAR10_CLASSES[ci],
                    "ovo_decision_score": round(float(tr_scores[idx]), 4),
                }
                for idx in sv_ci_chosen
            ],
            "training_support_vectors_j": [
                {
                    "q4_train_local_idx": int(idx),
                    "true_class": CIFAR10_CLASSES[cj],
                    "ovo_decision_score": round(float(tr_scores[idx]), 4),
                }
                for idx in sv_cj_chosen
            ],
            "near_boundary_test_examples": [
                {
                    "test_idx": int(idx),
                    "true_class": CIFAR10_CLASSES[int(y_test[idx])],
                    "pred_class": CIFAR10_CLASSES[int(test_preds[idx])],
                    "is_error": bool(test_preds[idx] != y_test[idx]),
                    "ovo_decision_score": round(float(te_scores[idx]), 4),
                }
                for idx in te_chosen
            ],
            "visual_key_prefix": prefix,
        }
        difficult_pairs_out.append(pair_record)
        print(
            f"  Pair #{rank}: {CIFAR10_CLASSES[ci]} vs {CIFAR10_CLASSES[cj]} | "
            f"mutual_err={sym_err} ({cm[ci,cj]}+{cm[cj,ci]}) | "
            f"centroid_dist={pairwise_dists[(ci,cj)]:.2f} (avg={mean_centroid_dist_all45:.2f}) | "
            f"mean|f| corr={mean_abs_score_correct:.2f} vs err={mean_abs_score_mutual_err:.2f}"
        )

    np.savez(CACHE_DIR / "q4_boundary_examples.npz", **visual_payload)

    # ------------------------------------------------------------------
    # Q4(c): Unsupervised Clustering (Train/Val Unsupervised Selection -> Test Eval)
    # ------------------------------------------------------------------
    print("\nRunning Q4(c) Unsupervised Clustering Sweep (ZERO labels used for fitting/selection)...")
    cluster_sweep = []
    best_val_sil = -2.0
    best_cluster_cfg = None

    for method in q4_cfg["clustering_methods"]:
        for k in q4_cfg["clustering_K_values"]:
            tr_lbl, va_lbl, z_va_space = fit_and_predict_clusterer(method, k, z_train, z_val)
            metric_name = "cosine" if method == "spherical_kmeans" else "euclidean"
            val_sil = float(silhouette_score(z_va_space, va_lbl, metric=metric_name))
            val_ch = float(calinski_harabasz_score(z_va_space, va_lbl))
            val_db = float(davies_bouldin_score(z_va_space, va_lbl))

            row = {
                "method": method,
                "K": int(k),
                "val_silhouette": round(val_sil, 5),
                "val_calinski_harabasz": round(val_ch, 2),
                "val_davies_bouldin": round(val_db, 4),
            }
            cluster_sweep.append(row)
            print(
                f"  method={method:16s} K={k:2d} | val_sil={val_sil:.4f} | "
                f"val_CH={val_ch:7.1f} | val_DB={val_db:.3f}"
            )
            if val_sil > best_val_sil:
                best_val_sil = val_sil
                best_cluster_cfg = row

    sel_method = best_cluster_cfg["method"]
    sel_k = best_cluster_cfg["K"]
    print(f"\nSelected Clustering (by val Silhouette ONLY): method={sel_method}, K={sel_k} (val_sil={best_val_sil:.4f})")

    # Fit selected clustering model on Q4 train representations and assign official test representations WITHOUT labels
    _, test_clusters, z_te_space = fit_and_predict_clusterer(sel_method, sel_k, z_train, z_test)

    # Use test labels ONLY NOW for evaluation
    test_ari = float(adjusted_rand_score(y_test, test_clusters))
    test_nmi = float(normalized_mutual_info_score(y_test, test_clusters))
    test_sil = float(
        silhouette_score(z_te_space, test_clusters, metric=("cosine" if sel_method == "spherical_kmeans" else "euclidean"))
    )

    # Build K x 10 contingency table (rows = clusters, cols = true CIFAR-10 classes)
    contingency = np.zeros((sel_k, 10), dtype=np.int64)
    for cl, yt in zip(test_clusters, y_test):
        contingency[int(cl), int(yt)] += 1

    # Per-cluster purity and dominant class
    cluster_stats = []
    for k_id in range(sel_k):
        row_cnt = contingency[k_id]
        total_k = int(row_cnt.sum())
        dom_c = int(np.argmax(row_cnt))
        purity = float(row_cnt[dom_c] / max(total_k, 1))
        cluster_stats.append({
            "cluster_id": k_id,
            "size": total_k,
            "dominant_class": CIFAR10_CLASSES[dom_c],
            "dominant_count": int(row_cnt[dom_c]),
            "purity": round(purity, 4),
        })

    # Per-class clustering concentration vs SVM performance
    per_class_disagreement = []
    for c in range(10):
        col_cnt = contingency[:, c]
        total_c = int(col_cnt.sum())
        probs_k = col_cnt / max(total_c, 1)
        dom_k = int(np.argmax(col_cnt))
        dom_share = float(probs_k[dom_k])
        second_k = int(np.argsort(col_cnt)[-2])
        second_share = float(probs_k[second_k])
        # Normalized entropy of a class across clusters
        nz = probs_k[probs_k > 0]
        ent = float(-(nz * np.log(nz)).sum() / np.log(sel_k))
        # Purity of the class's dominant cluster
        dom_cluster_purity = float(contingency[dom_k, c] / max(contingency[dom_k].sum(), 1))
        svm_f1 = per_class_svm[CIFAR10_CLASSES[c]]["f1"]
        svm_rec = per_class_svm[CIFAR10_CLASSES[c]]["recall"]

        per_class_disagreement.append({
            "class": CIFAR10_CLASSES[c],
            "svm_f1": round(svm_f1, 4),
            "svm_recall": round(svm_rec, 4),
            "dominant_cluster": dom_k,
            "dominant_cluster_share_of_class": round(dom_share, 4),
            "dominant_cluster_purity_for_class": round(dom_cluster_purity, 4),
            "second_cluster": second_k,
            "second_cluster_share_of_class": round(second_share, 4),
            "normalized_cluster_entropy": round(ent, 4),
            "svm_minus_cluster_purity": round(svm_f1 - dom_cluster_purity, 4),
            "svm_minus_cluster_recall": round(svm_rec - dom_share, 4),
        })

    # Pairwise co-clustering overlap vs SVM pairwise separation
    pair_disagreements = []
    for i in range(10):
        p_i = contingency[:, i] / max(contingency[:, i].sum(), 1)
        for j in range(i + 1, 10):
            p_j = contingency[:, j] / max(contingency[:, j].sum(), 1)
            # Probability a random test item of class i and a random test item of class j get the same cluster
            co_cluster_prob = float(np.sum(p_i * p_j))
            # Shared dominant cluster?
            same_dom = bool(int(np.argmax(p_i)) == int(np.argmax(p_j)))
            svm_err_rate = float((cm[i, j] + cm[j, i]) / 2000.0)
            svm_pair_acc = 1.0 - svm_err_rate
            pair_disagreements.append({
                "class_i": CIFAR10_CLASSES[i],
                "class_j": CIFAR10_CLASSES[j],
                "same_dominant_cluster": same_dom,
                "co_clustering_probability": round(co_cluster_prob, 4),
                "svm_mutual_errors": int(cm[i, j] + cm[j, i]),
                "svm_pairwise_separation": round(svm_pair_acc, 4),
                "disagreement_score": round(co_cluster_prob - svm_err_rate, 4),
            })
    pair_disagreements.sort(key=lambda d: d["disagreement_score"], reverse=True)

    print(f"Test Clustering -> ARI={test_ari:.4f}, NMI={test_nmi:.4f}, Sil={test_sil:.4f}")
    print("Top SVM-vs-Clustering Pairwise Disagreements:")
    for d in pair_disagreements[:5]:
        print(
            f"  {d['class_i']:10s} vs {d['class_j']:10s} | same_dom={str(d['same_dominant_cluster']):5s} | "
            f"co_cluster={d['co_clustering_probability']:.3f} | SVM_err={d['svm_mutual_errors']:3d} "
            f"(sep={d['svm_pairwise_separation']*100:.2f}%)"
        )

    results = {
        "seed": SEED,
        "representation": {
            "source": "CNN-Fair (Clean) from Q2(a) [results/checkpoints/q2_cnn_clean.pt]",
            "dim": int(z_train.shape[1]),
            "preprocessing": "StandardScaler fitted strictly on fixed 10,000-sample stratified Q4 train subset",
            "q4_train_subset_file": "data/splits/q4_svm_subset_seed26001.json",
            "n_train": int(len(z_train)),
            "n_val": int(len(z_val)),
            "n_test": int(len(z_test)),
        },
        "q4a_svm_sweep": {
            "sweep_table": sweep_rows,
            "selected_by_val": best_setting,
            "test_accuracy": round(test_acc, 5),
            "test_per_class": per_class_svm,
            "test_confusion_matrix": cm.tolist(),
        },
        "q4b_difficult_pairs": difficult_pairs_out,
        "q4c_clustering": {
            "selection_criterion": "Unsupervised validation Silhouette Score (zero labels used in fitting or selection)",
            "sweep_table": cluster_sweep,
            "selected_by_val": best_cluster_cfg,
            "test_ari": round(test_ari, 5),
            "test_nmi": round(test_nmi, 5),
            "test_silhouette": round(test_sil, 5),
            "test_contingency_table": contingency.tolist(),
            "cluster_summary": cluster_stats,
            "per_class_svm_vs_clustering": per_class_disagreement,
            "top_pairwise_disagreements": pair_disagreements[:8],
        },
    }
    save_json(results, RESULTS_PATH)
    print(f"\nSaved Q4 results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

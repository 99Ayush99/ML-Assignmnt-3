"""Q2: Fair CNN vs MLP Comparison, Spatial Disturbance (Pixel Permuted), and Diagnostic 8x8 Patch Shuffling."""

from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .data_setup import (
    SEED,
    apply_patch8_permutation,
    apply_pixel_permutation,
    load_cifar10_splits,
)
from .models import CNNFair, MLPReg
from .run_q1 import predict_logits, train_classifier
from .utils import (
    CIFAR10_CLASSES,
    count_parameters,
    evaluate_predictions,
    get_device,
    load_json,
    save_json,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.json"
Q1_RESULTS_PATH = PROJECT_ROOT / "results" / "q1_results.json"
RESULTS_PATH = PROJECT_ROOT / "results" / "q2_results.json"
CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"


def _top_confused_pairs(cm: list, top_k: int = 5) -> list:
    arr = np.array(cm, dtype=np.int64)
    pairs = []
    for i in range(10):
        for j in range(i + 1, 10):
            sym_err = int(arr[i, j] + arr[j, i])
            pairs.append({
                "class_a": CIFAR10_CLASSES[i],
                "class_b": CIFAR10_CLASSES[j],
                "a_as_b": int(arr[i, j]),
                "b_as_a": int(arr[j, i]),
                "total_mutual_errors": sym_err,
            })
    pairs.sort(key=lambda d: d["total_mutual_errors"], reverse=True)
    return pairs[:top_k]


def main() -> None:
    cfg = load_json(CONFIG_PATH)
    q2_cfg = cfg["q2"]
    device = get_device()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Running Q2 on device={device} (seed={SEED}) ===")

    data = load_cifar10_splits(normalized=True)
    x_train_clean, y_train = data["x_train"], data["y_train"]
    x_val_clean, y_val = data["x_val"], data["y_val"]
    x_test_clean, y_test = data["x_test"], data["y_test"]
    pixel_perm = data["pixel_perm"]
    patch8_perm = data["patch8_perm"]

    # Build the 3 exact conditions (same deterministic transform applied to train, val, and test)
    datasets_by_cond = {
        "clean": (x_train_clean, x_val_clean, x_test_clean),
        "pixel_permuted": (
            apply_pixel_permutation(x_train_clean, pixel_perm),
            apply_pixel_permutation(x_val_clean, pixel_perm),
            apply_pixel_permutation(x_test_clean, pixel_perm),
        ),
        "patch8_permuted": (
            apply_patch8_permutation(x_train_clean, patch8_perm),
            apply_patch8_permutation(x_val_clean, patch8_perm),
            apply_patch8_permutation(x_test_clean, patch8_perm),
        ),
    }

    q1_results = load_json(Q1_RESULTS_PATH) if Q1_RESULTS_PATH.exists() else None
    mlp_clean_ckpt = CKPT_DIR / "q1_mlp_reg.pt"

    conditions_out: Dict[str, Dict] = {}

    for cond_name, (x_tr, x_va, x_te) in datasets_by_cond.items():
        print(f"\n--- Q2 Condition: {cond_name} ---")
        cond_entry = {}

        # 1. MLP-Reg (reuse directly from Q1 for clean condition if available; run MLPs on CPU for speed)
        mlp_device = torch.device("cpu")
        mlp = MLPReg(dropout=q2_cfg["dropout"])
        mlp_params = count_parameters(mlp)
        if cond_name == "clean" and mlp_clean_ckpt.exists() and q1_results is not None:
            print("  Reusing Q1(a) MLP-Reg checkpoint (exact same budget & seed=26001)...")
            mlp.load_state_dict(torch.load(mlp_clean_ckpt, map_location="cpu"))
            mlp = mlp.to(mlp_device)
            mlp_train_val = q1_results["q1a_comparison"]["mlp_reg"]["train_val"]
            reused_from = "Q1(a) MLP-Reg"
            mlp_ckpt_rel = str(mlp_clean_ckpt.relative_to(PROJECT_ROOT))
        else:
            print(f"  Training MLP-Reg on {cond_name} ({mlp_params['trainable']:,} params, device={mlp_device})...")
            mlp_train_val, best_state = train_classifier(
                model=mlp,
                x_train=x_tr,
                y_train=y_train,
                x_val=x_va,
                y_val=y_val,
                epochs=q2_cfg["epochs"],
                batch_size=q2_cfg["batch_size"],
                lr=q2_cfg["lr"],
                weight_decay=q2_cfg["weight_decay"],
                seed=SEED,
                augment=False,
                use_cosine=True,
                device=mlp_device,
            )
            ckpt_p = CKPT_DIR / f"q2_mlp_{cond_name}.pt"
            torch.save(best_state, ckpt_p)
            mlp.load_state_dict(best_state)
            reused_from = None
            mlp_ckpt_rel = str(ckpt_p.relative_to(PROJECT_ROOT))

        mlp_test_logits = predict_logits(mlp, x_te, device=mlp_device)
        mlp_test_eval = evaluate_predictions(mlp_test_logits, y_test)
        mlp_test_eval["top_confused_pairs"] = _top_confused_pairs(mlp_test_eval["confusion_matrix"])
        print(
            f"  -> MLP-Reg [{cond_name}]: val={mlp_train_val['best_val_acc']*100:.2f}% | "
            f"test={mlp_test_eval['accuracy']*100:.2f}% | ECE={mlp_test_eval['ece']:.4f} | "
            f"conf(err)={mlp_test_eval['mean_confidence_incorrect']:.3f}"
        )

        cond_entry["mlp_reg"] = {
            "name": "MLP-Reg",
            "reused_from": reused_from,
            "parameters": mlp_params,
            "checkpoint": mlp_ckpt_rel,
            "train_val": mlp_train_val,
            "test_metrics": mlp_test_eval,
        }

        # 2. CNN-Fair
        cnn = CNNFair(dropout=q2_cfg["dropout"])
        cnn_params = count_parameters(cnn)
        print(f"  Training CNN-Fair on {cond_name} ({cnn_params['trainable']:,} params)...")
        cnn_train_val, cnn_best_state = train_classifier(
            model=cnn,
            x_train=x_tr,
            y_train=y_train,
            x_val=x_va,
            y_val=y_val,
            epochs=q2_cfg["epochs"],
            batch_size=q2_cfg["batch_size"],
            lr=q2_cfg["lr"],
            weight_decay=q2_cfg["weight_decay"],
            seed=SEED,
            augment=False,
            use_cosine=True,
            device=device,
        )
        cnn_ckpt_p = CKPT_DIR / f"q2_cnn_{cond_name}.pt"
        torch.save(cnn_best_state, cnn_ckpt_p)
        cnn.load_state_dict(cnn_best_state)

        cnn_test_logits = predict_logits(cnn, x_te, device=device)
        cnn_test_eval = evaluate_predictions(cnn_test_logits, y_test)
        cnn_test_eval["top_confused_pairs"] = _top_confused_pairs(cnn_test_eval["confusion_matrix"])
        print(
            f"  -> CNN-Fair [{cond_name}]: val={cnn_train_val['best_val_acc']*100:.2f}% | "
            f"test={cnn_test_eval['accuracy']*100:.2f}% | ECE={cnn_test_eval['ece']:.4f} | "
            f"conf(err)={cnn_test_eval['mean_confidence_incorrect']:.3f}"
        )

        cond_entry["cnn_fair"] = {
            "name": "CNN-Fair",
            "reused_from": None,
            "parameters": cnn_params,
            "checkpoint": str(cnn_ckpt_p.relative_to(PROJECT_ROOT)),
            "train_val": cnn_train_val,
            "test_metrics": cnn_test_eval,
        }

        conditions_out[cond_name] = cond_entry

    # Compute comparative summary deltas
    c_clean = conditions_out["clean"]["cnn_fair"]["test_metrics"]["accuracy"]
    c_pix = conditions_out["pixel_permuted"]["cnn_fair"]["test_metrics"]["accuracy"]
    c_pat = conditions_out["patch8_permuted"]["cnn_fair"]["test_metrics"]["accuracy"]
    m_clean = conditions_out["clean"]["mlp_reg"]["test_metrics"]["accuracy"]
    m_pix = conditions_out["pixel_permuted"]["mlp_reg"]["test_metrics"]["accuracy"]
    m_pat = conditions_out["patch8_permuted"]["mlp_reg"]["test_metrics"]["accuracy"]

    per_class_drops = {}
    for cls in CIFAR10_CLASSES:
        a_cl = conditions_out["clean"]["cnn_fair"]["test_metrics"]["per_class_accuracy"][cls]
        a_pa = conditions_out["patch8_permuted"]["cnn_fair"]["test_metrics"]["per_class_accuracy"][cls]
        a_px = conditions_out["pixel_permuted"]["cnn_fair"]["test_metrics"]["per_class_accuracy"][cls]
        per_class_drops[cls] = {
            "cnn_clean": round(a_cl, 5),
            "cnn_patch8": round(a_pa, 5),
            "cnn_pixel": round(a_px, 5),
            "drop_clean_to_patch8": round(a_cl - a_pa, 5),
            "drop_clean_to_pixel": round(a_cl - a_px, 5),
            "recovery_patch8_over_pixel": round(a_pa - a_px, 5),
        }

    results = {
        "seed": SEED,
        "fairness_criterion": {
            "parameter_budget": "Matched within 0.57% (CNN-Fair: 390,190 vs MLP-Reg: 392,440 trainable params)",
            "training_budget": f"{q2_cfg['epochs']} epochs, batch_size={q2_cfg['batch_size']}, AdamW lr={q2_cfg['lr']}, wd={q2_cfg['weight_decay']}, CosineAnnealingLR, no augmentation",
            "regularization": f"Identical BatchNorm, GELU, Dropout({q2_cfg['dropout']}), validation-only checkpoint selection",
        },
        "models_table": {
            "mlp_reg": {
                "spec": "3072 -> 122 -> 128 -> 10 (BN, GELU, Dropout 0.25); reused from Q1(a)",
                "trainable_params": conditions_out["clean"]["mlp_reg"]["parameters"]["trainable"],
            },
            "cnn_fair": {
                "spec": "Conv(3->32)->MP->Conv(32->64)->MP->Conv(64->128)->MP->Conv(128->236)->GAP->FC(236->96)->BN->GELU->Drop(0.25)->FC(96->10)",
                "trainable_params": conditions_out["clean"]["cnn_fair"]["parameters"]["trainable"],
            },
        },
        "summary_comparison": {
            "cnn_clean_test_acc": round(c_clean, 5),
            "cnn_pixel_perm_test_acc": round(c_pix, 5),
            "cnn_patch8_perm_test_acc": round(c_pat, 5),
            "mlp_clean_test_acc": round(m_clean, 5),
            "mlp_pixel_perm_test_acc": round(m_pix, 5),
            "mlp_patch8_perm_test_acc": round(m_pat, 5),
            "cnn_advantage_clean": round(c_clean - m_clean, 5),
            "cnn_advantage_pixel_perm": round(c_pix - m_pix, 5),
            "cnn_advantage_patch8_perm": round(c_pat - m_pat, 5),
            "cnn_drop_pixel_perm": round(c_clean - c_pix, 5),
            "cnn_drop_patch8_perm": round(c_clean - c_pat, 5),
            "fraction_of_spatial_gain_retained_in_8x8_patches": round(
                (c_pat - c_pix) / max(c_clean - c_pix, 1e-8), 5
            ),
            "per_class_cnn_sensitivity": per_class_drops,
        },
        "conditions": conditions_out,
    }
    save_json(results, RESULTS_PATH)
    print(f"\nSaved Q2 results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

"""Shared utilities for seeding, parameter counting, calibration/confidence analysis, and I/O."""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def set_seed(seed: int) -> None:
    """Fix all random seeds for deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select compute device (honors TORCH_DEVICE env override, else CUDA > MPS > CPU)."""
    override = os.environ.get("TORCH_DEVICE", "").strip().lower()
    if override in ("cpu", "mps", "cuda"):
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, Dict[str, Any]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info = []
    n = len(labels)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (count / n) * abs(bin_acc - bin_conf)
        else:
            bin_acc = 0.0
            bin_conf = 0.0
        bins_info.append({
            "bin_lower": float(lo),
            "bin_upper": float(hi),
            "count": count,
            "accuracy": bin_acc,
            "confidence": bin_conf,
        })

    return float(ece), {"n_bins": n_bins, "bins": bins_info}


def evaluate_predictions(logits: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """Compute full accuracy, loss, calibration, confidence, entropy, per-class acc, and confusion matrix."""
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()
    loss = float(F.cross_entropy(logits_t, labels_t).item())
    probs = F.softmax(logits_t, dim=1).numpy()

    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct_mask = preds == labels
    incorrect_mask = ~correct_mask

    eps = 1e-12
    entropies = -(probs * np.log(np.clip(probs, eps, 1.0))).sum(axis=1)

    ece, reliability = compute_ece(probs, labels, n_bins=15)

    cm = np.zeros((10, 10), dtype=np.int64)
    for y_t, y_p in zip(labels, preds):
        cm[int(y_t), int(y_p)] += 1

    per_class_acc = {}
    for idx, cls_name in enumerate(CIFAR10_CLASSES):
        total_cls = int(cm[idx].sum())
        per_class_acc[cls_name] = float(cm[idx, idx] / total_cls) if total_cls > 0 else 0.0

    # Top-k error confidence stats
    high_conf_err_80 = float((confs[incorrect_mask] >= 0.80).mean()) if incorrect_mask.any() else 0.0
    high_conf_err_90 = float((confs[incorrect_mask] >= 0.90).mean()) if incorrect_mask.any() else 0.0
    overall_high_conf_err_80 = float(((incorrect_mask) & (confs >= 0.80)).mean())

    return {
        "accuracy": float(correct_mask.mean()),
        "error_rate": float(incorrect_mask.mean()),
        "loss": loss,
        "ece": ece,
        "reliability": reliability,
        "mean_confidence_all": float(confs.mean()),
        "mean_confidence_correct": float(confs[correct_mask].mean()) if correct_mask.any() else 0.0,
        "mean_confidence_incorrect": float(confs[incorrect_mask].mean()) if incorrect_mask.any() else 0.0,
        "mean_entropy_all": float(entropies.mean()),
        "mean_entropy_correct": float(entropies[correct_mask].mean()) if correct_mask.any() else 0.0,
        "mean_entropy_incorrect": float(entropies[incorrect_mask].mean()) if incorrect_mask.any() else 0.0,
        "high_conf_error_frac_given_error_080": high_conf_err_80,
        "high_conf_error_frac_given_error_090": high_conf_err_90,
        "high_conf_error_frac_overall_080": overall_high_conf_err_80,
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm.tolist(),
    }


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON with pretty formatting and parent directory creation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> Any:
    """Load JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs(*dirs: str | Path) -> None:
    """Create directories if they do not exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)

"""CIFAR-10 dataset loading, deterministic stratified splitting (seed=26001), and spatial transforms."""

from pathlib import Path
from typing import Dict, Tuple
import os

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision import datasets

try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

from .utils import CIFAR10_CLASSES, load_json, save_json

ROLL_NUMBER = "M26CSE001"
SEED = int("".join(ch for ch in ROLL_NUMBER if ch.isdigit()))  # 26001
assert SEED == 26001

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
SPLIT_JSON = SPLITS_DIR / f"cifar10_split_seed{SEED}.json"
SPLIT_NPZ = SPLITS_DIR / f"cifar10_split_seed{SEED}.npz"
Q4_SUBSET_JSON = SPLITS_DIR / f"q4_svm_subset_seed{SEED}.json"


def _load_raw_cifar10() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download/load CIFAR-10 as float32 NCHW arrays in [0, 1] and int64 labels."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_ds = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True)
    test_ds = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True)

    # Raw .data is (N, 32, 32, 3) uint8 -> transpose to (N, 3, 32, 32) float32 in [0, 1]
    x_train_full = np.transpose(train_ds.data, (0, 3, 1, 2)).astype(np.float32) / 255.0
    y_train_full = np.array(train_ds.targets, dtype=np.int64)

    x_test = np.transpose(test_ds.data, (0, 3, 1, 2)).astype(np.float32) / 255.0
    y_test = np.array(test_ds.targets, dtype=np.int64)
    return x_train_full, y_train_full, x_test, y_test


def create_or_load_splits() -> Dict:
    """Create and persist the stratified 45k/5k split, Q2 spatial permutations, and Q4 10k subset."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    if SPLIT_JSON.exists() and SPLIT_NPZ.exists() and Q4_SUBSET_JSON.exists():
        split_meta = load_json(SPLIT_JSON)
        q4_meta = load_json(Q4_SUBSET_JSON)
        npz = np.load(SPLIT_NPZ)
        return {
            "train_indices": npz["train_indices"],
            "val_indices": npz["val_indices"],
            "pixel_perm": npz["pixel_perm"],
            "patch8_perm": npz["patch8_perm"],
            "train_mean": np.array(split_meta["train_mean"], dtype=np.float32),
            "train_std": np.array(split_meta["train_std"], dtype=np.float32),
            "q4_train_subset_local_indices": np.array(q4_meta["local_train_indices"], dtype=np.int64),
            "q4_train_subset_global_indices": np.array(q4_meta["global_cifar10_indices"], dtype=np.int64),
        }

    x_train_full, y_train_full, _, _ = _load_raw_cifar10()

    # 1. Stratified 45,000 train / 5,000 val split using exact roll-number numeric seed (26001)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=5000, random_state=SEED)
    train_idx, val_idx = next(sss.split(np.zeros(len(y_train_full)), y_train_full))
    train_idx = np.sort(train_idx).astype(np.int64)
    val_idx = np.sort(val_idx).astype(np.int64)

    # Sanity checks
    assert len(train_idx) == 45000 and len(val_idx) == 5000
    assert len(set(train_idx.tolist()).intersection(set(val_idx.tolist()))) == 0
    train_counts = np.bincount(y_train_full[train_idx], minlength=10)
    val_counts = np.bincount(y_train_full[val_idx], minlength=10)
    assert np.all(train_counts == 4500) and np.all(val_counts == 500)

    # 2. Compute train-only channel mean and std (never using val or test)
    x_tr = x_train_full[train_idx]
    train_mean = x_tr.mean(axis=(0, 2, 3)).astype(np.float32)
    train_std = x_tr.std(axis=(0, 2, 3)).astype(np.float32)

    # 3. Deterministic spatial permutations for Q2 (fixed across train, val, and test)
    rng = np.random.RandomState(SEED)
    pixel_perm = rng.permutation(32 * 32).astype(np.int64)
    patch8_perm = rng.permutation(4 * 4).astype(np.int64)

    # 4. Fixed stratified 10,000-sample training subset for Q4 (1,000/class), chosen BEFORE Q4 tuning
    y_tr = y_train_full[train_idx]
    sss_q4 = StratifiedShuffleSplit(n_splits=1, train_size=10000, random_state=SEED)
    q4_local_idx, _ = next(sss_q4.split(np.zeros(len(y_tr)), y_tr))
    q4_local_idx = np.sort(q4_local_idx).astype(np.int64)
    q4_global_idx = train_idx[q4_local_idx]
    q4_counts = np.bincount(y_tr[q4_local_idx], minlength=10)
    assert len(q4_local_idx) == 10000 and np.all(q4_counts == 1000)

    # Persist split artifacts
    np.savez(
        SPLIT_NPZ,
        train_indices=train_idx,
        val_indices=val_idx,
        pixel_perm=pixel_perm,
        patch8_perm=patch8_perm,
    )

    save_json(
        {
            "roll_number": ROLL_NUMBER,
            "seed": SEED,
            "dataset": "CIFAR-10",
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test_official": 10000,
            "train_class_counts": {CIFAR10_CLASSES[i]: int(train_counts[i]) for i in range(10)},
            "val_class_counts": {CIFAR10_CLASSES[i]: int(val_counts[i]) for i in range(10)},
            "train_mean": [float(v) for v in train_mean],
            "train_std": [float(v) for v in train_std],
            "train_indices": train_idx.tolist(),
            "val_indices": val_idx.tolist(),
            "pixel_perm_1024": pixel_perm.tolist(),
            "patch8_perm_16": patch8_perm.tolist(),
        },
        SPLIT_JSON,
    )

    save_json(
        {
            "roll_number": ROLL_NUMBER,
            "seed": SEED,
            "purpose": "Fixed stratified training subset for Q4 kernel SVM and clustering",
            "n_subset": int(len(q4_local_idx)),
            "subset_class_counts": {CIFAR10_CLASSES[i]: int(q4_counts[i]) for i in range(10)},
            "local_train_indices": q4_local_idx.tolist(),
            "global_cifar10_indices": q4_global_idx.tolist(),
        },
        Q4_SUBSET_JSON,
    )

    return {
        "train_indices": train_idx,
        "val_indices": val_idx,
        "pixel_perm": pixel_perm,
        "patch8_perm": patch8_perm,
        "train_mean": train_mean,
        "train_std": train_std,
        "q4_train_subset_local_indices": q4_local_idx,
        "q4_train_subset_global_indices": q4_global_idx,
    }


def load_cifar10_splits(normalized: bool = True) -> Dict[str, np.ndarray]:
    """Return train (45k), val (5k), and test (10k) float32 NCHW arrays + labels + split metadata."""
    splits = create_or_load_splits()
    x_train_full, y_train_full, x_test, y_test = _load_raw_cifar10()

    x_train = x_train_full[splits["train_indices"]]
    y_train = y_train_full[splits["train_indices"]]
    x_val = x_train_full[splits["val_indices"]]
    y_val = y_train_full[splits["val_indices"]]

    mean = splits["train_mean"].reshape(1, 3, 1, 1)
    std = splits["train_std"].reshape(1, 3, 1, 1)

    if normalized:
        x_train = (x_train - mean) / std
        x_val = (x_val - mean) / std
        x_test = (x_test - mean) / std

    return {
        "x_train": x_train.astype(np.float32),
        "y_train": y_train.astype(np.int64),
        "x_val": x_val.astype(np.float32),
        "y_val": y_val.astype(np.int64),
        "x_test": x_test.astype(np.float32),
        "y_test": y_test.astype(np.int64),
        "train_mean": splits["train_mean"],
        "train_std": splits["train_std"],
        "pixel_perm": splits["pixel_perm"],
        "patch8_perm": splits["patch8_perm"],
        "q4_local_idx": splits["q4_train_subset_local_indices"],
    }


def apply_pixel_permutation(x: np.ndarray, pixel_perm: np.ndarray) -> np.ndarray:
    """Permute the 1024 spatial pixel locations identically across all images, keeping RGB intact."""
    n, c, h, w = x.shape
    flat = x.reshape(n, c, h * w)
    perm_flat = flat[:, :, pixel_perm]
    return perm_flat.reshape(n, c, h, w).copy()


def apply_patch8_permutation(x: np.ndarray, patch8_perm: np.ndarray) -> np.ndarray:
    """Divide 32x32 image into a 4x4 grid of 8x8 patches and apply a fixed permutation of the 16 patches."""
    n, c, h, w = x.shape
    assert h == 32 and w == 32
    # (N, C, 4, 8, 4, 8) -> (N, C, 4, 4, 8, 8) -> (N, C, 16, 8, 8)
    patches = x.reshape(n, c, 4, 8, 4, 8).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, 16, 8, 8)
    perm_patches = patches[:, :, patch8_perm, :, :]
    # Back to (N, C, 32, 32)
    return perm_patches.reshape(n, c, 4, 4, 8, 8).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, 32, 32).copy()


def normalize_tensor_batch(x_01: torch.Tensor, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """Normalize a [0, 1] NCHW tensor batch using train-split channel statistics."""
    mean_t = torch.tensor(mean, dtype=x_01.dtype, device=x_01.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=x_01.dtype, device=x_01.device).view(1, 3, 1, 1)
    return (x_01 - mean_t) / std_t


if __name__ == "__main__":
    info = create_or_load_splits()
    print(f"Created/verified CIFAR-10 split for {ROLL_NUMBER} (seed={SEED}):")
    print(f"  Train: {len(info['train_indices'])}, Val: {len(info['val_indices'])}, Q4 subset: {len(info['q4_train_subset_local_indices'])}")
    print(f"  Train mean: {info['train_mean'].round(4)}, std: {info['train_std'].round(4)}")

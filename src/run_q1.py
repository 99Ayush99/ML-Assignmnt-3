"""Q1: Why MLPs Perform Poorly on CIFAR-10 & Structure Before Memorisation."""

import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_setup import SEED, load_cifar10_splits
from .models import MLPDeepRes, MLPMem, MLPPlain, MLPReg
from .utils import count_parameters, evaluate_predictions, get_device, load_json, save_json, set_seed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.json"
RESULTS_PATH = PROJECT_ROOT / "results" / "q1_results.json"
CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"


def random_crop_and_flip(x_batch: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Fast vectorized RandomCrop(32, pad=4) + RandomHorizontalFlip on a batch tensor (N, C, H, W)."""
    n, c, h, w = x_batch.shape
    # Horizontal flip with p=0.5
    flip_mask = torch.rand(n, device=x_batch.device) < 0.5
    x_aug = x_batch.clone()
    x_aug[flip_mask] = torch.flip(x_aug[flip_mask], dims=[3])
    # Reflect/zero pad and random crop
    x_pad = F.pad(x_aug, (pad, pad, pad, pad), mode="reflect")
    dy = torch.randint(0, 2 * pad + 1, (n,), device=x_batch.device)
    dx = torch.randint(0, 2 * pad + 1, (n,), device=x_batch.device)
    out = torch.empty_like(x_aug)
    for i in range(n):
        out[i] = x_pad[i, :, dy[i] : dy[i] + h, dx[i] : dx[i] + w]
    return out


@torch.no_grad()
def predict_logits(model: nn.Module, x: np.ndarray, batch_size: int = 512, device: torch.device = torch.device("cpu")) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[i : i + batch_size]).to(device)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_classifier(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    augment: bool = False,
    use_cosine: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Dict, Dict]:
    """Train classifier and select best state strictly by validation accuracy."""
    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if use_cosine else None

    x_tr_t = torch.from_numpy(x_train)
    y_tr_t = torch.from_numpy(y_train)
    n_train = len(x_train)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        running_loss = 0.0
        running_correct = 0

        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr_t[idx].to(device)
            yb = y_tr_t[idx].to(device)
            if augment:
                xb = random_crop_and_flip(xb, pad=4)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()

            bs = len(yb)
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=1) == yb).sum().item())

        cur_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / n_train
        train_acc = running_correct / n_train

        val_logits = predict_logits(model, x_val, device=device)
        val_loss = float(F.cross_entropy(torch.from_numpy(val_logits), torch.from_numpy(y_val)).item())
        val_acc = float((val_logits.argmax(axis=1) == y_val).mean())

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["lr"].append(round(cur_lr, 6))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    summary = {
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 5),
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "best_epoch_train_acc": history["train_acc"][best_epoch - 1],
        "train_val_gap_final": round(history["train_acc"][-1] - history["val_acc"][-1], 5),
        "train_time_sec": round(elapsed, 2),
        "history": history,
    }
    return summary, best_state


def run_memorisation_experiment(
    x_train: np.ndarray,
    y_train_true: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    cfg: Dict,
    device: torch.device,
) -> Dict:
    """Q1(b): Track clean structure learning vs label memorisation across every training epoch."""
    epochs = cfg["epochs"]
    batch_size = cfg["batch_size"]
    lr = cfg["lr"]
    noise_frac = cfg["noise_fraction"]

    # Deterministically corrupt exact fraction of training labels to a uniformly random INCORRECT label
    rng = np.random.RandomState(SEED)
    n_train = len(y_train_true)
    n_noisy = int(round(n_train * noise_frac))
    noisy_indices = np.sort(rng.choice(n_train, size=n_noisy, replace=False))
    is_noisy = np.zeros(n_train, dtype=bool)
    is_noisy[noisy_indices] = True
    is_clean = ~is_noisy

    y_train_corrupted = y_train_true.copy()
    for idx in noisy_indices:
        true_c = int(y_train_true[idx])
        choices = [c for c in range(10) if c != true_c]
        y_train_corrupted[idx] = rng.choice(choices)

    def _run_trajectory(y_tr_used: np.ndarray, track_split: bool, label_tag: str) -> Dict:
        set_seed(SEED)
        model = MLPMem().to(device)
        params = count_parameters(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)

        x_tr_t = torch.from_numpy(x_train)
        y_tr_t = torch.from_numpy(y_tr_used)

        traj = {
            "epoch": [],
            "train_overall_acc": [],
            "train_overall_loss": [],
            "val_acc": [],
            "val_loss": [],
        }
        if track_split:
            traj.update({
                "clean_train_acc": [],
                "clean_train_loss": [],
                "noisy_memorisation_acc": [],
                "noisy_memorisation_loss": [],
                "noisy_true_agreement_acc": [],
            })

        best_val_acc = -1.0
        best_val_epoch = 0
        best_state = None
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_train)
            for i in range(0, n_train, batch_size):
                idx = perm[i : i + batch_size]
                xb = x_tr_t[idx].to(device)
                yb = y_tr_t[idx].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                optimizer.step()

            # Evaluate full train and clean val at exact end of epoch (eval mode)
            tr_logits = predict_logits(model, x_train, device=device)
            tr_preds = tr_logits.argmax(axis=1)
            tr_losses = F.cross_entropy(
                torch.from_numpy(tr_logits), torch.from_numpy(y_tr_used), reduction="none"
            ).numpy()

            val_logits = predict_logits(model, x_val, device=device)
            val_loss = float(F.cross_entropy(torch.from_numpy(val_logits), torch.from_numpy(y_val)).item())
            val_acc = float((val_logits.argmax(axis=1) == y_val).mean())

            traj["epoch"].append(epoch)
            traj["train_overall_acc"].append(round(float((tr_preds == y_tr_used).mean()), 5))
            traj["train_overall_loss"].append(round(float(tr_losses.mean()), 5))
            traj["val_acc"].append(round(val_acc, 5))
            traj["val_loss"].append(round(val_loss, 5))

            if track_split:
                clean_acc = float((tr_preds[is_clean] == y_train_true[is_clean]).mean())
                clean_loss = float(tr_losses[is_clean].mean())
                noisy_mem_acc = float((tr_preds[is_noisy] == y_tr_used[is_noisy]).mean())
                noisy_mem_loss = float(tr_losses[is_noisy].mean())
                noisy_true_acc = float((tr_preds[is_noisy] == y_train_true[is_noisy]).mean())

                traj["clean_train_acc"].append(round(clean_acc, 5))
                traj["clean_train_loss"].append(round(clean_loss, 5))
                traj["noisy_memorisation_acc"].append(round(noisy_mem_acc, 5))
                traj["noisy_memorisation_loss"].append(round(noisy_mem_loss, 5))
                traj["noisy_true_agreement_acc"].append(round(noisy_true_acc, 5))

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if epoch in (1, 5, 10, 20, 35, 50):
                extra = ""
                if track_split:
                    extra = (
                        f" | clean_tr={traj['clean_train_acc'][-1]:.3f}"
                        f" noisy_mem={traj['noisy_memorisation_acc'][-1]:.3f}"
                        f" noisy_true={traj['noisy_true_agreement_acc'][-1]:.3f}"
                    )
                print(f"  [Q1b {label_tag}] ep {epoch:02d}/{epochs}: val_acc={val_acc:.4f} val_loss={val_loss:.3f}{extra}")

        elapsed = time.time() - t0
        # Final epoch test accuracy (for diagnostic comparison with early-stopped best-val checkpoint)
        final_test_logits = predict_logits(model, x_test, device=device)
        final_test_acc = float((final_test_logits.argmax(axis=1) == y_test).mean())

        model.load_state_dict(best_state)
        early_test_logits = predict_logits(model, x_test, device=device)
        early_test_acc = float((early_test_logits.argmax(axis=1) == y_test).mean())

        out = {
            "model_spec": "MLPMem (3072 -> 512 -> 256 -> 10, ReLU, no BN/Dropout/WD)",
            "parameters": params,
            "epochs": epochs,
            "train_time_sec": round(elapsed, 2),
            "peak_val_epoch": best_val_epoch,
            "peak_val_acc": round(best_val_acc, 5),
            "final_val_acc": traj["val_acc"][-1],
            "early_stopped_test_acc": round(early_test_acc, 5),
            "final_epoch_test_acc": round(final_test_acc, 5),
            "trajectory": traj,
        }

        if track_split:
            true_arr = np.array(traj["noisy_true_agreement_acc"])
            mem_arr = np.array(traj["noisy_memorisation_acc"])
            peak_true_ep = int(np.argmax(true_arr) + 1)
            cross_epochs = np.where(mem_arr > true_arr)[0]
            cross_ep = int(cross_epochs[0] + 1) if len(cross_epochs) > 0 else None
            out["milestones"] = {
                "peak_val_epoch": best_val_epoch,
                "peak_val_acc": round(best_val_acc, 5),
                "noisy_mem_at_peak_val": traj["noisy_memorisation_acc"][best_val_epoch - 1],
                "noisy_true_agreement_at_peak_val": traj["noisy_true_agreement_acc"][best_val_epoch - 1],
                "clean_train_at_peak_val": traj["clean_train_acc"][best_val_epoch - 1],
                "peak_noisy_true_agreement_epoch": peak_true_ep,
                "peak_noisy_true_agreement_acc": float(true_arr.max()),
                "crossover_epoch_mem_gt_true": cross_ep,
                "final_clean_train_acc": traj["clean_train_acc"][-1],
                "final_noisy_memorisation_acc": traj["noisy_memorisation_acc"][-1],
                "final_noisy_true_agreement_acc": traj["noisy_true_agreement_acc"][-1],
                "val_acc_drop_after_peak": round(best_val_acc - traj["val_acc"][-1], 5),
            }
        return out

    print("\nRunning Q1(b) Memorisation Trajectory (40% corrupted train labels)...")
    noisy_run = _run_trajectory(y_train_corrupted, track_split=True, label_tag="40%-Noise")
    print("\nRunning Q1(b) Clean Control Trajectory (0% noise)...")
    clean_run = _run_trajectory(y_train_true, track_split=False, label_tag="0%-Clean")

    return {
        "noise_fraction": noise_frac,
        "n_clean_train": int(is_clean.sum()),
        "n_noisy_train": int(is_noisy.sum()),
        "noisy_40pct": noisy_run,
        "clean_0pct_control": clean_run,
    }


def main() -> None:
    cfg = load_json(CONFIG_PATH)
    q1_cfg = cfg["q1"]
    device = get_device()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Running Q1 on device={device} (seed={SEED}) ===")

    data = load_cifar10_splits(normalized=True)
    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    x_test, y_test = data["x_test"], data["y_test"]

    # Q1(a): Controlled MLP Comparison
    specs = [
        {
            "key": "mlp_plain",
            "name": "MLP-Plain",
            "spec": "3072 -> 122 -> 128 -> 10 (ReLU, no BN/Dropout, WD=0)",
            "builder": lambda: MLPPlain(),
            "wd": q1_cfg["weight_decay_plain"],
            "augment": False,
        },
        {
            "key": "mlp_reg",
            "name": "MLP-Reg",
            "spec": "3072 -> 122 -> 128 -> 10 (BN + GELU + Dropout 0.25, WD=1e-3)",
            "builder": lambda: MLPReg(dropout=q1_cfg["dropout"]),
            "wd": q1_cfg["weight_decay_reg"],
            "augment": False,
        },
        {
            "key": "mlp_deep_res",
            "name": "MLP-DeepRes",
            "spec": "3072 -> 114 -> [ResBlock(114)]x3 -> 10 (BN + GELU + Dropout 0.25, WD=1e-3)",
            "builder": lambda: MLPDeepRes(dropout=q1_cfg["dropout"]),
            "wd": q1_cfg["weight_decay_reg"],
            "augment": False,
        },
        {
            "key": "mlp_reg_aug",
            "name": "MLP-Reg-Aug",
            "spec": "MLP-Reg + RandomCrop(32, pad=4) & RandomHorizontalFlip (WD=1e-3)",
            "builder": lambda: MLPReg(dropout=q1_cfg["dropout"]),
            "wd": q1_cfg["weight_decay_reg"],
            "augment": True,
        },
    ]

    q1a_results = {}
    for item in specs:
        model = item["builder"]()
        params = count_parameters(model)
        print(f"\nTraining {item['name']} ({params['trainable']:,} params)...")
        summary, best_state = train_classifier(
            model=model,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            epochs=q1_cfg["epochs_comparison"],
            batch_size=q1_cfg["batch_size"],
            lr=q1_cfg["lr"],
            weight_decay=item["wd"],
            seed=SEED,
            augment=item["augment"],
            use_cosine=True,
            device=device,
        )

        # Save checkpoint (MLP-Reg is reused directly in Q2a)
        ckpt_path = CKPT_DIR / f"q1_{item['key']}.pt"
        torch.save(best_state, ckpt_path)

        # Single final test evaluation of the validation-selected checkpoint
        model.load_state_dict(best_state)
        test_logits = predict_logits(model, x_test, device=device)
        test_eval = evaluate_predictions(test_logits, y_test)

        print(
            f"  -> {item['name']}: best_ep={summary['best_epoch']} "
            f"val_acc={summary['best_val_acc']*100:.2f}% | "
            f"test_acc={test_eval['accuracy']*100:.2f}% | "
            f"final_tr={summary['final_train_acc']*100:.2f}% ({summary['train_time_sec']}s)"
        )

        q1a_results[item["key"]] = {
            "name": item["name"],
            "spec": item["spec"],
            "parameters": params,
            "weight_decay": item["wd"],
            "augment": item["augment"],
            "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)),
            "train_val": summary,
            "test_metrics": {
                "accuracy": round(test_eval["accuracy"], 5),
                "loss": round(test_eval["loss"], 5),
                "ece": round(test_eval["ece"], 5),
                "per_class_accuracy": {k: round(v, 5) for k, v in test_eval["per_class_accuracy"].items()},
            },
        }

    # Q1(b): Memorisation Trajectory
    q1b_results = run_memorisation_experiment(
        x_train=x_train,
        y_train_true=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        cfg=q1_cfg["memorisation"],
        device=device,
    )

    results = {
        "seed": SEED,
        "fairness_budget": {
            "parameter_budget_target": "~392K trainable parameters (within +/- 0.2%)",
            "epochs": q1_cfg["epochs_comparison"],
            "batch_size": q1_cfg["batch_size"],
            "optimizer": "AdamW + CosineAnnealingLR",
            "lr": q1_cfg["lr"],
        },
        "q1a_comparison": q1a_results,
        "q1b_memorisation": q1b_results,
    }
    save_json(results, RESULTS_PATH)
    print(f"\nSaved Q1 results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

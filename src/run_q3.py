"""Q3: Convolutional Autoencoders (Bottleneck Sweep), Denoising AE + Fixed CNN Eval, and Frozen Representation Probing."""

import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data_setup import SEED, load_cifar10_splits, normalize_tensor_batch
from .models import CNNFair, ConvAutoencoder
from .utils import (
    CIFAR10_CLASSES,
    count_parameters,
    evaluate_predictions,
    get_device,
    load_json,
    save_json,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.json"
RESULTS_PATH = PROJECT_ROOT / "results" / "q3_results.json"
CKPT_DIR = PROJECT_ROOT / "results" / "checkpoints"
CACHE_DIR = PROJECT_ROOT / "results" / "features_cache"


def mse_to_psnr(mse: float) -> float:
    return float(10.0 * math.log10(1.0 / max(mse, 1e-12)))


def add_gaussian_noise_np(x_01: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    noisy = x_01 + rng.normal(0.0, sigma, size=x_01.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def evaluate_ae_reconstruction(
    model: ConvAutoencoder,
    x_in: np.ndarray,
    x_target: np.ndarray,
    batch_size: int = 512,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float]:
    model.eval()
    total_se = 0.0
    total_elems = 0
    for i in range(0, len(x_in), batch_size):
        xb = torch.from_numpy(x_in[i : i + batch_size]).to(device)
        tb = torch.from_numpy(x_target[i : i + batch_size]).to(device)
        recon, _ = model(xb)
        total_se += float(F.mse_loss(recon, tb, reduction="sum").item())
        total_elems += tb.numel()
    mse = total_se / total_elems
    return float(mse), mse_to_psnr(mse)


@torch.no_grad()
def reconstruct_images(
    model: ConvAutoencoder,
    x_in: np.ndarray,
    batch_size: int = 512,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_in), batch_size):
        xb = torch.from_numpy(x_in[i : i + batch_size]).to(device)
        recon, _ = model(xb)
        outs.append(recon.cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def extract_bottleneck_features(
    model: ConvAutoencoder,
    x_in: np.ndarray,
    batch_size: int = 512,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_in), batch_size):
        xb = torch.from_numpy(x_in[i : i + batch_size]).to(device)
        z = model.encode(xb)
        outs.append(z.cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def classify_01_images_with_cnn(
    cnn: CNNFair,
    x_01: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int = 512,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    cnn.eval()
    outs = []
    for i in range(0, len(x_01), batch_size):
        xb = torch.from_numpy(x_01[i : i + batch_size]).to(device)
        xb_norm = normalize_tensor_batch(xb, mean, std)
        outs.append(cnn(xb_norm).cpu().numpy())
    return np.concatenate(outs, axis=0)


def train_autoencoder(
    bottleneck_channels: int,
    x_train_clean: np.ndarray,
    x_val_in: np.ndarray,
    x_val_target: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    denoising_sigma: float = 0.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[ConvAutoencoder, Dict, Dict]:
    """Train ConvAutoencoder (clean if denoising_sigma==0 else denoising) and select best checkpoint by val MSE."""
    set_seed(seed)
    model = ConvAutoencoder(bottleneck_channels=bottleneck_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_tr_t = torch.from_numpy(x_train_clean)
    n_train = len(x_train_clean)

    history = {"epoch": [], "train_mse": [], "val_mse": [], "val_psnr": []}
    best_val_mse = float("inf")
    best_epoch = 0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        running_loss = 0.0

        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            target = x_tr_t[idx].to(device)
            if denoising_sigma > 0.0:
                inp = torch.clamp(target + torch.randn_like(target) * denoising_sigma, 0.0, 1.0)
            else:
                inp = target

            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(inp)
            loss = F.mse_loss(recon, target)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(idx)

        scheduler.step()
        train_mse = running_loss / n_train
        val_mse, val_psnr = evaluate_ae_reconstruction(model, x_val_in, x_val_target, device=device)

        history["epoch"].append(epoch)
        history["train_mse"].append(round(train_mse, 6))
        history["val_mse"].append(round(val_mse, 6))
        history["val_psnr"].append(round(val_psnr, 3))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 5, 10, epochs):
            print(f"    ep {epoch:02d}/{epochs}: train_mse={train_mse:.6f} | val_mse={val_mse:.6f} | val_psnr={val_psnr:.2f} dB")

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    summary = {
        "bottleneck_channels": bottleneck_channels,
        "latent_dim": model.latent_dim,
        "compression_ratio": round(3072.0 / model.latent_dim, 2),
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_mse": round(best_val_mse, 6),
        "best_val_psnr": round(mse_to_psnr(best_val_mse), 3),
        "train_time_sec": round(elapsed, 2),
        "history": history,
    }
    return model, summary, best_state


def run_linear_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    c_grid: list,
) -> Dict:
    """Standardize frozen representations on train only, tune C on val only, evaluate once on test."""
    scaler = StandardScaler()
    z_tr_s = scaler.fit_transform(z_train)
    z_va_s = scaler.transform(z_val)
    z_te_s = scaler.transform(z_test)

    sweep = []
    best_c = None
    best_val_acc = -1.0
    best_clf = None

    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, max_iter=300, random_state=SEED, solver="lbfgs")
        clf.fit(z_tr_s, y_train)
        tr_acc = float(clf.score(z_tr_s, y_train))
        va_acc = float(clf.score(z_va_s, y_val))
        sweep.append({"C": c_val, "train_acc": round(tr_acc, 5), "val_acc": round(va_acc, 5)})
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_c = c_val
            best_clf = clf

    test_acc = float(best_clf.score(z_te_s, y_test))
    return {
        "latent_dim": int(z_train.shape[1]),
        "selected_C": best_c,
        "val_acc": round(best_val_acc, 5),
        "test_acc": round(test_acc, 5),
        "c_sweep": sweep,
    }


def main() -> None:
    cfg = load_json(CONFIG_PATH)
    q3_cfg = cfg["q3"]
    device = get_device()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Running Q3 on device={device} (seed={SEED}) ===")

    # Load [0, 1] images for autoencoders + train stats for feeding reconstructions to fixed Q2 CNN
    data = load_cifar10_splits(normalized=False)
    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    x_test, y_test = data["x_test"], data["y_test"]
    train_mean, train_std = data["train_mean"], data["train_std"]

    sigma = q3_cfg["corruption_sigma"]
    x_val_noisy = add_gaussian_noise_np(x_val, sigma=sigma, seed=SEED + 101)
    x_test_noisy = add_gaussian_noise_np(x_test, sigma=sigma, seed=SEED + 202)

    # ------------------------------------------------------------------
    # Q3(a): Three Convolutional Autoencoders Differing ONLY in Bottleneck
    # ------------------------------------------------------------------
    ae_models: Dict[str, ConvAutoencoder] = {}
    q3a_results: Dict[str, Dict] = {}

    for cb in q3_cfg["bottleneck_channels"]:
        latent_dim = 16 * cb
        key = f"ae_{latent_dim}"
        print(f"\nTraining Clean ConvAE (C_b={cb}, d={latent_dim})...")
        model, summary, best_state = train_autoencoder(
            bottleneck_channels=cb,
            x_train_clean=x_train,
            x_val_in=x_val,
            x_val_target=x_val,
            epochs=q3_cfg["epochs"],
            batch_size=q3_cfg["batch_size"],
            lr=q3_cfg["lr"],
            weight_decay=q3_cfg["weight_decay"],
            seed=SEED,
            denoising_sigma=0.0,
            device=device,
        )
        ckpt_p = CKPT_DIR / f"q3_{key}.pt"
        torch.save(best_state, ckpt_p)
        ae_models[key] = model

        print(
            f"  -> {key} ({summary['parameters']['trainable']:,} params): "
            f"val_mse={summary['best_val_mse']:.6f} | val_psnr={summary['best_val_psnr']:.2f} dB "
            f"({summary['train_time_sec']}s)"
        )
        summary["checkpoint"] = str(ckpt_p.relative_to(PROJECT_ROOT))
        q3a_results[key] = summary

    # Select best clean AE strictly by validation reconstruction MSE
    selected_key = min(q3a_results.keys(), key=lambda k: q3a_results[k]["best_val_mse"])
    selected_cb = q3a_results[selected_key]["bottleneck_channels"]
    selected_latent = q3a_results[selected_key]["latent_dim"]
    print(f"\nSelected Clean AE by validation MSE: {selected_key} (d={selected_latent})")

    # Evaluate test reconstruction error for all three clean AEs (after selection is fixed)
    for key, model in ae_models.items():
        te_mse, te_psnr = evaluate_ae_reconstruction(model, x_test, x_test, device=device)
        q3a_results[key]["test_mse"] = round(te_mse, 6)
        q3a_results[key]["test_psnr"] = round(te_psnr, 3)
        print(f"  [Test Clean Recon] {key}: test_mse={te_mse:.6f}, test_psnr={te_psnr:.2f} dB")

    # ------------------------------------------------------------------
    # Q3(b): Denoising Autoencoder (matched bottleneck to selected clean AE)
    # ------------------------------------------------------------------
    print(f"\nTraining Denoising ConvAE (C_b={selected_cb}, d={selected_latent}, Gaussian sigma={sigma})...")
    dae_model, dae_summary, dae_best_state = train_autoencoder(
        bottleneck_channels=selected_cb,
        x_train_clean=x_train,
        x_val_in=x_val_noisy,
        x_val_target=x_val,
        epochs=q3_cfg["epochs"],
        batch_size=q3_cfg["batch_size"],
        lr=q3_cfg["lr"],
        weight_decay=q3_cfg["weight_decay"],
        seed=SEED,
        denoising_sigma=sigma,
        device=device,
    )
    dae_ckpt = CKPT_DIR / f"q3_dae_{selected_latent}.pt"
    torch.save(dae_best_state, dae_ckpt)
    dae_summary["checkpoint"] = str(dae_ckpt.relative_to(PROJECT_ROOT))

    # Evaluate test reconstruction MSE/PSNR on corrupted test images vs clean test targets
    raw_noisy_test_mse = float(np.mean((x_test_noisy - x_test) ** 2))
    raw_noisy_test_psnr = mse_to_psnr(raw_noisy_test_mse)

    selected_clean_ae = ae_models[selected_key]
    clean_ae_recon_test_noisy = reconstruct_images(selected_clean_ae, x_test_noisy, device=device)
    dae_recon_test_noisy = reconstruct_images(dae_model, x_test_noisy, device=device)
    dae_recon_test_clean = reconstruct_images(dae_model, x_test, device=device)

    clean_ae_denoise_mse = float(np.mean((clean_ae_recon_test_noisy - x_test) ** 2))
    dae_denoise_mse = float(np.mean((dae_recon_test_noisy - x_test) ** 2))
    dae_clean_mse = float(np.mean((dae_recon_test_clean - x_test) ** 2))

    # Fixed Clean CNN Classifier reused from Q2(a)
    cnn_ckpt = CKPT_DIR / "q2_cnn_clean.pt"
    assert cnn_ckpt.exists(), "Run Q2 before Q3 so q2_cnn_clean.pt is available."
    cnn = CNNFair(dropout=cfg["q2"]["dropout"]).to(device)
    cnn.load_state_dict(torch.load(cnn_ckpt, map_location="cpu"))
    cnn.eval()

    print("\nEvaluating fixed Clean CNN-Fair (reused from Q2a) on Q3(b) test conditions...")
    eval_clean = evaluate_predictions(classify_01_images_with_cnn(cnn, x_test, train_mean, train_std, device=device), y_test)
    eval_corrupted = evaluate_predictions(classify_01_images_with_cnn(cnn, x_test_noisy, train_mean, train_std, device=device), y_test)
    eval_clean_ae_rec = evaluate_predictions(classify_01_images_with_cnn(cnn, clean_ae_recon_test_noisy, train_mean, train_std, device=device), y_test)
    eval_dae_rec = evaluate_predictions(classify_01_images_with_cnn(cnn, dae_recon_test_noisy, train_mean, train_std, device=device), y_test)

    print(f"  CNN on Clean test:            acc={eval_clean['accuracy']*100:.2f}%")
    print(f"  CNN on Corrupted test:        acc={eval_corrupted['accuracy']*100:.2f}% | MSE={raw_noisy_test_mse:.6f} ({raw_noisy_test_psnr:.2f} dB)")
    print(f"  CNN on Clean-AE recon(corr):  acc={eval_clean_ae_rec['accuracy']*100:.2f}% | MSE={clean_ae_denoise_mse:.6f} ({mse_to_psnr(clean_ae_denoise_mse):.2f} dB)")
    print(f"  CNN on DAE recon(corr):       acc={eval_dae_rec['accuracy']*100:.2f}% | MSE={dae_denoise_mse:.6f} ({mse_to_psnr(dae_denoise_mse):.2f} dB)")

    # ------------------------------------------------------------------
    # Q3(c): Frozen Encoder Linear Probing vs Reconstruction Quality
    # ------------------------------------------------------------------
    print("\nRunning Q3(c) Frozen Encoder Linear Probes (C tuned on val only)...")
    c_grid = q3_cfg["linear_probe_C_grid"]
    q3c_probes: Dict[str, Dict] = {}

    # 1. Three clean autoencoders (on clean images)
    for key, model in ae_models.items():
        z_tr = extract_bottleneck_features(model, x_train, device=device)
        z_va = extract_bottleneck_features(model, x_val, device=device)
        z_te = extract_bottleneck_features(model, x_test, device=device)
        probe = run_linear_probe(z_tr, y_train, z_va, y_val, z_te, y_test, c_grid)
        probe["test_recon_mse"] = q3a_results[key]["test_mse"]
        probe["test_recon_psnr"] = q3a_results[key]["test_psnr"]
        probe["model_label"] = f"Clean AE (d={model.latent_dim})"
        q3c_probes[key] = probe
        print(
            f"  [Probe] {key:8s} (d={model.latent_dim:3d}): "
            f"C*={probe['selected_C']:<5} val_acc={probe['val_acc']*100:.2f}% | "
            f"test_acc={probe['test_acc']*100:.2f}% | test_mse={probe['test_recon_mse']:.6f}"
        )

    # 2. Denoising AE frozen encoder evaluated on clean images (directly comparable to clean AEs!)
    z_tr_dae = extract_bottleneck_features(dae_model, x_train, device=device)
    z_va_dae = extract_bottleneck_features(dae_model, x_val, device=device)
    z_te_dae = extract_bottleneck_features(dae_model, x_test, device=device)
    probe_dae = run_linear_probe(z_tr_dae, y_train, z_va_dae, y_val, z_te_dae, y_test, c_grid)
    probe_dae["test_recon_mse"] = round(dae_clean_mse, 6)
    probe_dae["test_recon_psnr"] = round(mse_to_psnr(dae_clean_mse), 3)
    probe_dae["test_denoise_mse"] = round(dae_denoise_mse, 6)
    probe_dae["test_denoise_psnr"] = round(mse_to_psnr(dae_denoise_mse), 3)
    probe_dae["model_label"] = f"Denoising AE (d={dae_model.latent_dim}, clean input)"
    q3c_probes[f"dae_{selected_latent}_clean_input"] = probe_dae
    print(
        f"  [Probe] DAE-{selected_latent} (clean in): "
        f"C*={probe_dae['selected_C']:<5} val_acc={probe_dae['val_acc']*100:.2f}% | "
        f"test_acc={probe_dae['test_acc']*100:.2f}% | test_mse(clean)={probe_dae['test_recon_mse']:.6f}"
    )

    # 3. Denoising AE frozen encoder evaluated on corrupted images
    x_tr_noisy_fixed = add_gaussian_noise_np(x_train, sigma=sigma, seed=SEED + 303)
    z_tr_dae_n = extract_bottleneck_features(dae_model, x_tr_noisy_fixed, device=device)
    z_va_dae_n = extract_bottleneck_features(dae_model, x_val_noisy, device=device)
    z_te_dae_n = extract_bottleneck_features(dae_model, x_test_noisy, device=device)
    probe_dae_n = run_linear_probe(z_tr_dae_n, y_train, z_va_dae_n, y_val, z_te_dae_n, y_test, c_grid)
    probe_dae_n["test_recon_mse"] = round(dae_denoise_mse, 6)
    probe_dae_n["test_recon_psnr"] = round(mse_to_psnr(dae_denoise_mse), 3)
    probe_dae_n["model_label"] = f"Denoising AE (d={dae_model.latent_dim}, noisy input)"
    q3c_probes[f"dae_{selected_latent}_noisy_input"] = probe_dae_n
    print(
        f"  [Probe] DAE-{selected_latent} (noisy in): "
        f"C*={probe_dae_n['selected_C']:<5} val_acc={probe_dae_n['val_acc']*100:.2f}% | "
        f"test_acc={probe_dae_n['test_acc']*100:.2f}% | test_mse(denoise)={probe_dae_n['test_recon_mse']:.6f}"
    )

    # Save visual sample grid arrays for 8 diverse test images (one per first 8 classes) for figure generation
    sample_idx = [int(np.where(y_test == c)[0][0]) for c in range(8)]
    np.savez(
        CACHE_DIR / "q3_visual_samples.npz",
        indices=np.array(sample_idx, dtype=np.int64),
        labels=y_test[sample_idx],
        clean=x_test[sample_idx],
        corrupted=x_test_noisy[sample_idx],
        recon_ae_32=reconstruct_images(ae_models["ae_32"], x_test[sample_idx], device=device),
        recon_ae_128=reconstruct_images(ae_models["ae_128"], x_test[sample_idx], device=device),
        recon_ae_512=reconstruct_images(ae_models["ae_512"], x_test[sample_idx], device=device),
        recon_clean_ae_on_corrupted=clean_ae_recon_test_noisy[sample_idx],
        recon_dae_on_corrupted=dae_recon_test_noisy[sample_idx],
    )

    def _compact_eval(ev: Dict) -> Dict:
        return {
            "accuracy": round(ev["accuracy"], 5),
            "loss": round(ev["loss"], 5),
            "ece": round(ev["ece"], 5),
            "mean_confidence_all": round(ev["mean_confidence_all"], 5),
            "mean_confidence_incorrect": round(ev["mean_confidence_incorrect"], 5),
            "per_class_accuracy": {k: round(v, 5) for k, v in ev["per_class_accuracy"].items()},
        }

    results = {
        "seed": SEED,
        "q3a_bottleneck_sweep": {
            "models": q3a_results,
            "selected_by_val_mse": selected_key,
            "selected_test_mse": q3a_results[selected_key]["test_mse"],
            "selected_test_psnr": q3a_results[selected_key]["test_psnr"],
        },
        "q3b_denoising": {
            "corruption": {
                "type": "Additive i.i.d. Gaussian noise clipped to [0, 1]",
                "sigma": sigma,
                "protocol": "Fresh Gaussian noise sampled online per training batch; deterministic fixed realizations on val and test (seed=26001+101 / +202); zero class labels used.",
            },
            "dae_model": dae_summary,
            "fixed_classifier_reused": "CNN-Fair (Clean) from Q2(a) [results/checkpoints/q2_cnn_clean.pt]",
            "clean_ae_baseline_reused": f"{selected_key} from Q3(a)",
            "test_reconstruction_comparison": {
                "corrupted_input_mse": round(raw_noisy_test_mse, 6),
                "corrupted_input_psnr": round(raw_noisy_test_psnr, 3),
                "clean_ae_on_corrupted_mse": round(clean_ae_denoise_mse, 6),
                "clean_ae_on_corrupted_psnr": round(mse_to_psnr(clean_ae_denoise_mse), 3),
                "dae_on_corrupted_mse": round(dae_denoise_mse, 6),
                "dae_on_corrupted_psnr": round(mse_to_psnr(dae_denoise_mse), 3),
            },
            "test_classification_comparison": {
                "clean_images_reference": _compact_eval(eval_clean),
                "corrupted_images": _compact_eval(eval_corrupted),
                "clean_ae_reconstructions": _compact_eval(eval_clean_ae_rec),
                "dae_reconstructions": _compact_eval(eval_dae_rec),
            },
        },
        "q3c_representation_vs_reconstruction": {
            "probe_protocol": "Frozen encoder features -> StandardScaler (train only) -> L2 LogisticRegression (C selected on val only)",
            "probes": q3c_probes,
        },
    }
    save_json(results, RESULTS_PATH)
    print(f"\nSaved Q3 results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

import argparse
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ChestXrayDataset
from src.models.densenet121 import build_densenet121
from src.models.resnet50 import build_resnet50


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    try:
        import torch_directml
        return torch_directml.device(), f"DirectML ({torch_directml.device_name(0)})"
    except ImportError:
        if torch.cuda.is_available():
            return torch.device("cuda"), "CUDA"
        return torch.device("cpu"), "CPU"


def build_model(arch: str, pretrained: bool = True, num_classes: int = 1) -> nn.Module:
    if arch == "densenet121":
        return build_densenet121(pretrained=pretrained, num_classes=num_classes)
    if arch == "resnet50":
        return build_resnet50(pretrained=pretrained, num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {arch}")


def find_optimal_threshold(targets: np.ndarray, probs: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(targets, probs)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx])


def compute_metrics(targets: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 6),
        "auroc": round(float(roc_auc_score(targets, probs)), 4),
        "auprc": round(float(average_precision_score(targets, probs)), 4),
        "sensitivity": round(float(recall_score(targets, preds, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "precision": round(float(precision_score(targets, preds, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(targets, probs)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def predict(model: nn.Module, loader: DataLoader, device, desc: str):
    model.eval()
    all_ids, all_targets, all_logits, all_probs = [], [], [], []
    with torch.no_grad():
        for images, labels, image_ids in tqdm(loader, desc=desc, leave=False):
            images = images.to(device)
            logits = model(images).squeeze(1)
            probs = torch.sigmoid(logits)
            all_ids.extend(image_ids)
            all_targets.extend(labels.numpy().astype(int).tolist())
            all_logits.extend(logits.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
    return (
        all_ids,
        np.array(all_targets, dtype=int),
        np.array(all_logits, dtype=np.float64),
        np.array(all_probs, dtype=np.float64),
    )


def evaluate_epoch(model: nn.Module, loader: DataLoader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets, all_probs = [], []
    with torch.no_grad():
        for images, labels, _ in tqdm(loader, desc="Val", leave=False):
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            all_probs.extend(probs)
            all_targets.extend(labels.cpu().numpy().ravel())
    avg_loss = total_loss / len(loader.dataset)
    auroc = roc_auc_score(all_targets, all_probs)
    auprc = average_precision_score(all_targets, all_probs)
    return avg_loss, auroc, auprc


def train_and_evaluate_run(arch: str, seed: int, cfg: dict, device, skip_existing: bool = True) -> dict:
    run_dir = PROJECT_ROOT / "outputs" / "phase1" / arch / f"seed_{seed}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_path = ckpt_dir / f"best_{arch}_seed{seed}.pth"
    meta_path = run_dir / "run_metadata.json"

    if skip_existing and meta_path.exists() and ckpt_path.exists():
        print(f"[SKIP] {arch} seed={seed} already completed -> {meta_path}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    set_seed(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ChestXrayDataset(
        PROJECT_ROOT / cfg["data"]["train_manifest"],
        image_size=cfg["data"]["image_size"],
        is_train=True,
    )
    val_ds = ChestXrayDataset(
        PROJECT_ROOT / cfg["data"]["val_manifest"],
        image_size=cfg["data"]["image_size"],
        is_train=False,
    )
    test_ds = ChestXrayDataset(
        PROJECT_ROOT / cfg["data"]["test_manifest"],
        image_size=cfg["data"]["image_size"],
        is_train=False,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    model = build_model(
        arch=arch,
        pretrained=cfg["model"]["pretrained"],
        num_classes=cfg["model"]["num_classes"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    epochs = cfg["training"]["epochs"]
    best_auroc = -1.0
    best_epoch = -1
    history = []

    print(f"\n============================================================")
    print(f"TRAINING: architecture={arch} | seed={seed} | epochs={epochs}")
    print(f"============================================================")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in tqdm(train_loader, desc=f"[{arch} s={seed}] Epoch {epoch}/{epochs}"):
            images = images.to(device)
            labels = labels.to(device).unsqueeze(1)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_auroc, val_auprc = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_auroc)

        print(
            f"[{arch} s={seed}] Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val AUROC: {val_auroc:.4f} | Val AUPRC: {val_auprc:.4f}"
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auroc": val_auroc,
            "val_auprc": val_auprc,
        })
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> Saved new best checkpoint (Val AUROC: {best_auroc:.4f})")

    # Evaluate best checkpoint on Validation (derive frozen threshold) & Held-Out Test
    eval_model = build_model(arch=arch, pretrained=False, num_classes=cfg["model"]["num_classes"])
    eval_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    eval_model = eval_model.to(device)

    _, val_targets, _, val_probs = predict(eval_model, val_loader, device, desc=f"[{arch} s={seed}] Eval Val")
    frozen_threshold = find_optimal_threshold(val_targets, val_probs)
    val_metrics = compute_metrics(val_targets, val_probs, frozen_threshold)
    pd.DataFrame([val_metrics]).to_csv(run_dir / "validation_metrics.csv", index=False)

    test_ids, test_targets, test_logits, test_probs = predict(eval_model, test_loader, device, desc=f"[{arch} s={seed}] Eval Test")
    test_metrics = compute_metrics(test_targets, test_probs, frozen_threshold)
    pd.DataFrame([test_metrics]).to_csv(run_dir / "test_metrics.csv", index=False)

    test_preds = (test_probs >= frozen_threshold).astype(int)
    test_df = pd.read_csv(PROJECT_ROOT / cfg["data"]["test_manifest"])
    pred_df = pd.DataFrame({
        "image_id": test_ids,
        "logit": test_logits,
        "prob": test_probs,
        "pred": test_preds,
        "correct": (test_preds == test_targets).astype(int),
    })
    test_df.merge(pred_df, on="image_id", how="inner").to_csv(run_dir / "test_predictions.csv", index=False)

    passes_gate = bool(test_metrics["auroc"] >= 0.65)
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    meta = {
        "architecture": arch,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_auroc": round(float(best_auroc), 4),
        "frozen_threshold": round(float(frozen_threshold), 6),
        "test_auroc": test_metrics["auroc"],
        "test_auprc": test_metrics["auprc"],
        "test_sensitivity": test_metrics["sensitivity"],
        "test_specificity": test_metrics["specificity"],
        "test_brier": test_metrics["brier"],
        "passes_min_auroc_0.65_gate": passes_gate,
        "elapsed_minutes": elapsed_min,
        "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT).as_posix()),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\n[{arch} s={seed}] TEST SUMMARY: AUROC={test_metrics['auroc']:.4f} | AUPRC={test_metrics['auprc']:.4f} | "
          f"t={frozen_threshold:.6f} | Gate (>=0.65): {'PASS' if passes_gate else 'FAIL'} | Time={elapsed_min} min")
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--arch", default="all", choices=["all", "densenet121", "resnet50"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2026])
    parser.add_argument("--no-skip", action="store_true")
    args = parser.parse_args()

    with open(PROJECT_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device, device_label = get_device()
    print(f"Using device: {device_label}")

    archs = ["densenet121", "resnet50"] if args.arch == "all" else [args.arch]
    summary_rows = []

    for arch in archs:
        for seed in args.seeds:
            meta = train_and_evaluate_run(arch, seed, cfg, device, skip_existing=not args.no_skip)
            summary_rows.append(meta)
            # Save incremental summary after every completed seed
            out_summary = PROJECT_ROOT / "outputs" / "phase1" / "phase1_classification_summary.csv"
            pd.DataFrame(summary_rows).to_csv(out_summary, index=False)

    print("\n=== PHASE 1 CLASSIFICATION & COMPARATOR GATE SUMMARY ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()

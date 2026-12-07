
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    confusion_matrix,
    precision_score,
    brier_score_loss,
)
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ChestXrayDataset
from src.models.densenet121 import build_densenet121


def get_device():
    try:
        import torch_directml
        return torch_directml.device(), f"DirectML ({torch_directml.device_name(0)})"
    except ImportError:
        if torch.cuda.is_available():
            return torch.device("cuda"), "CUDA"
        return torch.device("cpu"), "CPU"


def predict(model, loader, device, desc="Predict"):
    model.eval()
    all_ids, all_targets, all_logits, all_probs = [], [], [], []

    with torch.no_grad():
        for images, labels, image_ids in tqdm(loader, desc=desc):
            images = images.to(device)
            logits = model(images).squeeze(1)
            probs = torch.sigmoid(logits)

            all_ids.extend(image_ids)
            all_targets.extend(labels.numpy().ravel())
            all_logits.extend(logits.cpu().numpy().ravel())
            all_probs.extend(probs.cpu().numpy().ravel())

    return (
        np.array(all_ids),
        np.array(all_targets, dtype=int),
        np.array(all_logits, dtype=float),
        np.array(all_probs, dtype=float),
    )


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select decision threshold on validation set using Youden's J."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    return float(thresholds[best_idx])


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = precision_score(y_true, y_pred, zero_division=0)

    return {
        "threshold": round(threshold, 6),
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_images": int(len(y_true)),
    }


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Test Set Confusion Matrix (Frozen Val Threshold)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate(config_path: str = "configs/training.yaml") -> None:
    with open(PROJECT_ROOT / config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device, device_label = get_device()
    print(f"Using device: {device_label}")

    out_dir = PROJECT_ROOT / cfg["training"]["output_dir"]
    ckpt_path = out_dir / "checkpoints" / "best_densenet121.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    model = build_densenet121(
        pretrained=False,
        num_classes=cfg["model"]["num_classes"],
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    model = model.to(device)

    val_manifest_path = PROJECT_ROOT / cfg["data"]["val_manifest"]
    test_manifest_path = PROJECT_ROOT / cfg["data"]["test_manifest"]

    val_ds = ChestXrayDataset(val_manifest_path, image_size=cfg["data"]["image_size"], is_train=False)
    test_ds = ChestXrayDataset(test_manifest_path, image_size=cfg["data"]["image_size"], is_train=False)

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

    _, val_targets, _, val_probs = predict(model, val_loader, device, desc="Evaluating Validation")
    frozen_threshold = find_optimal_threshold(val_targets, val_probs)
    val_metrics = compute_metrics(val_targets, val_probs, frozen_threshold)
    pd.DataFrame([val_metrics]).to_csv(out_dir / "validation_metrics.csv", index=False)
    print("Validation metrics:", val_metrics)

    test_ids, test_targets, test_logits, test_probs = predict(model, test_loader, device, desc="Evaluating Test")
    test_metrics = compute_metrics(test_targets, test_probs, frozen_threshold)
    pd.DataFrame([test_metrics]).to_csv(out_dir / "test_metrics.csv", index=False)
    print("Test metrics:", test_metrics)

    test_preds = (test_probs >= frozen_threshold).astype(int)
    save_confusion_matrix(test_targets, test_preds, out_dir / "confusion_matrix.png")

    test_df = pd.read_csv(test_manifest_path)
    pred_df = pd.DataFrame({
        "image_id": test_ids,
        "logit": test_logits,
        "prob": test_probs,
        "pred": test_preds,
        "correct": (test_preds == test_targets).astype(int),
    })
    merged = test_df.merge(pred_df, on="image_id", how="inner")
    merged.to_csv(out_dir / "test_predictions.csv", index=False)

    print(f"Gate 3 deliverables saved to: {out_dir}")


if __name__ == "__main__":
    evaluate()

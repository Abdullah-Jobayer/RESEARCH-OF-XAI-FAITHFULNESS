import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ChestXrayDataset
from src.models.densenet121 import build_densenet121


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    try:
        import torch_directml
        return torch_directml.device(), f"DirectML ({torch_directml.device_name(0)})"
    except ImportError:
        if torch.cuda.is_available():
            return torch.device("cuda"), "CUDA"
        return torch.device("cpu"), "CPU"


def evaluate_epoch(model, loader, criterion, device):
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


def train(config_path: str = "configs/training.yaml") -> None:
    with open(PROJECT_ROOT / config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["experiment"]["seed"])
    device, device_label = get_device()
    print(f"Using device: {device_label}")

    out_dir = PROJECT_ROOT / cfg["training"]["output_dir"]
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save exact configuration used for this run
    with open(out_dir / "model_configuration.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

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

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    model = build_densenet121(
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

    best_auroc = -1.0
    history = []

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        running_loss = 0.0

        for images, labels, _ in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['training']['epochs']}"):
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
            f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val AUROC: {val_auroc:.4f} | Val AUPRC: {val_auprc:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auroc": val_auroc,
            "val_auprc": val_auprc,
        })
        pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            torch.save(model.state_dict(), ckpt_dir / "best_densenet121.pth")
            print(f"  -> Saved new best checkpoint (Val AUROC: {best_auroc:.4f})")


if __name__ == "__main__":
    train()
import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.densenet121 import build_densenet121
from src.models.resnet50 import build_resnet50

ARCHS = ["densenet121", "resnet50"]
SEEDS = [42, 100, 2026]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CheXpertManifestDataset(Dataset):
    def __init__(self, manifest_csv: Path, image_size: int = 224, is_train: bool = False):
        self.df = pd.read_csv(manifest_csv)
        self.paths = self.df["image_path"].tolist()
        self.labels = self.df["label"].to_numpy(dtype=np.float32)
        if is_train:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
        return self.tf(rgb), torch.tensor(self.labels[idx], dtype=np.float32)


def get_training_device():
    try:
        import torch_directml
        return torch_directml.device(), f"DirectML ({torch_directml.device_name(0)})", "directml"
    except Exception:
        if torch.cuda.is_available():
            return torch.device("cuda"), "CUDA", "cuda"
        return torch.device("cpu"), "CPU", "cpu"


def build_model(arch: str) -> nn.Module:
    if arch == "densenet121":
        return build_densenet121(pretrained=True, num_classes=1)
    if arch == "resnet50":
        return build_resnet50(pretrained=True, num_classes=1)
    raise ValueError(f"Unsupported architecture: {arch}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device, backend: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all, labels_all = [], []
    use_cuda_amp = backend == "cuda"
    for x, y in loader:
        x = x.to(device)
        if use_cuda_amp:
            with torch.amp.autocast(device_type="cuda", enabled=True):
                logits = model(x).squeeze(-1)
                probs = torch.sigmoid(logits)
        else:
            logits = model(x).squeeze(-1)
            probs = torch.sigmoid(logits)
        probs_all.append(probs.float().cpu().numpy())
        labels_all.append(y.numpy())
    return np.concatenate(probs_all), np.concatenate(labels_all)


def find_optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    best_idx = int(np.argmax(tpr - fpr))
    t = float(thresholds[best_idx])
    if not np.isfinite(t):
        t = 0.5
    return round(float(np.clip(t, 0.01, 0.99)), 6)


def train_one_model(arch: str, seed: int, device, backend: str, epochs: int = 10, batch_size: int = 32, lr: float = 1e-4) -> dict:
    set_seed(seed)
    run_dir = PROJECT_ROOT / f"outputs/requirement2/{arch}/seed_{seed}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"best_{arch}_chexpert_seed{seed}.pth"
    meta_path = run_dir / "run_metadata.json"

    train_ds = CheXpertManifestDataset(PROJECT_ROOT / "data/manifests/chexpert_train_manifest.csv", image_size=224, is_train=True)
    val_ds = CheXpertManifestDataset(PROJECT_ROOT / "data/manifests/chexpert_val_manifest.csv", image_size=224, is_train=False)
    test_ds = CheXpertManifestDataset(PROJECT_ROOT / "data/manifests/chexpert_test_manifest.csv", image_size=224, is_train=False)

    num_workers = 0 if backend == "directml" else min(4, max(0, (os.cpu_count() or 2) - 2))
    pin = backend == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=pin)

    model = build_model(arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()
    use_cuda_amp = backend == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

    t0 = time.time()
    best_val_auroc = -1.0
    history = []

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_losses = []
        for x, y in tqdm(train_loader, desc=f"{arch} s={seed} ep {ep}/{epochs}", file=sys.stdout, mininterval=5.0):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if use_cuda_amp:
                with torch.amp.autocast(device_type="cuda", enabled=True):
                    logits = model(x).squeeze(-1)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x).squeeze(-1)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
            tr_losses.append(float(loss.detach().cpu()))
        scheduler.step()

        val_probs, val_y = predict_probs(model, val_loader, device, backend)
        val_auroc = float(roc_auc_score(val_y, val_probs))
        val_auprc = float(average_precision_score(val_y, val_probs))
        ep_mins = round((time.time() - ep_t0) / 60.0, 2)
        history.append({"epoch": ep, "train_loss": round(float(np.mean(tr_losses)), 6), "val_auroc": round(val_auroc, 4), "val_auprc": round(val_auprc, 4), "epoch_minutes": ep_mins})
        print(f"  [Epoch {ep}/{epochs}] loss={history[-1]['train_loss']} val_auroc={history[-1]['val_auroc']} time={ep_mins} min", flush=True)
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            torch.save(model.state_dict(), ckpt_path)

    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    val_probs, val_y = predict_probs(model, val_loader, device, backend)
    frozen_thresh = find_optimal_threshold(val_y, val_probs)

    test_probs, test_y = predict_probs(model, test_loader, device, backend)
    test_auroc = float(roc_auc_score(test_y, test_probs))
    test_auprc = float(average_precision_score(test_y, test_probs))
    test_brier = float(brier_score_loss(test_y, test_probs))
    preds = (test_probs >= frozen_thresh).astype(int)
    tp = float(((preds == 1) & (test_y == 1)).sum())
    tn = float(((preds == 0) & (test_y == 0)).sum())
    fp = float(((preds == 1) & (test_y == 0)).sum())
    fn = float(((preds == 0) & (test_y == 1)).sum())

    meta = {
        "dataset": "chexpert_harmonized_consolidation_u_absent",
        "architecture": arch,
        "seed": seed,
        "backend": backend,
        "best_val_auroc": round(best_val_auroc, 4),
        "frozen_threshold": frozen_thresh,
        "test_auroc": round(test_auroc, 4),
        "test_auprc": round(test_auprc, 4),
        "test_sensitivity": round(tp / max(tp + fn, 1.0), 4),
        "test_specificity": round(tn / max(tn + fp, 1.0), 4),
        "test_brier": round(test_brier, 4),
        "passes_min_auroc_0.65_gate": bool(test_auroc >= 0.65),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "checkpoint_path": ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=ARCHS + ["all"], default="all")
    parser.add_argument("--seed", type=str, default="all")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device, label, backend = get_training_device()
    print(f"Training backend: {label} ({device})", flush=True)
    archs = ARCHS if args.arch == "all" else [args.arch]
    seeds = SEEDS if args.seed == "all" else [int(x) for x in args.seed.split(",")]

    for arch in archs:
        for seed in seeds:
            meta = train_one_model(arch, seed, device, backend, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
            print(f"[DONE] {arch} seed={seed} | val_auroc={meta['best_val_auroc']} | test_auroc={meta['test_auroc']} | brier={meta['test_brier']} | time={meta['elapsed_minutes']} min", flush=True)


if __name__ == "__main__":
    main()

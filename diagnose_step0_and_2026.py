import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.model_selection import GroupShuffleSplit
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = Path(r"F:\datasets\chexpert\train.csv")
EVAL_ROOT = PROJECT_ROOT / "outputs" / "chexpert_eval"
REQ2_ROOT = PROJECT_ROOT / "outputs" / "requirement2"


def extract_patient_id(raw_path: str) -> str:
    for part in Path(str(raw_path)).parts:
        if part.startswith("patient"):
            return part
    return str(raw_path)


def resolve_image_path(raw_path: str, csv_path: Path, data_root: Path) -> Path:
    p = Path(str(raw_path).strip())
    if p.is_absolute() and p.exists():
        return p
    for base in [data_root, csv_path.parent, csv_path.parent.parent]:
        c = base / p
        if c.exists():
            return c
    parts = p.parts
    for idx, part in enumerate(parts):
        if part in ("train", "valid", "test"):
            sub = Path(*parts[idx:])
            for base in [data_root, csv_path.parent, csv_path.parent.parent]:
                c = base / sub
                if c.exists():
                    return c
            break
    return data_root / p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_resnet50() -> nn.Module:
    m = models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def cam_layer4_pos_vs_neg(model: nn.Module, x: torch.Tensor, target_class: int = 1) -> np.ndarray:
    """Computes Grad-CAM on layer4 for target_class=1 (positive logit) or target_class=0 (-logit)."""
    model.zero_grad(set_to_none=True)
    h = model.conv1(x)
    h = model.bn1(h)
    h = model.relu(h)
    h = model.maxpool(h)
    h = model.layer1(h)
    h = model.layer2(h)
    h = model.layer3(h)
    feats = model.layer4(h)
    feats.retain_grad()
    pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
    logit = model.fc(pooled).squeeze(-1)
    score = logit if target_class == 1 else -logit
    score.sum().backward()

    weights = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(dim=1))
    cam_7x7 = F.interpolate(cam.unsqueeze(1), size=(7, 7), mode="bilinear", align_corners=False).squeeze(1)
    arr = cam_7x7.detach().cpu().numpy()
    flat = arr.reshape(len(arr), -1)
    mn = flat.min(axis=1, keepdims=True)
    mx = flat.max(axis=1, keepdims=True)
    denom = np.where((mx - mn) > 1e-8, mx - mn, 1.0)
    return ((flat - mn) / denom).reshape(arr.shape).astype(np.float32)


def main():
    df = pd.read_csv(CSV_PATH)
    df["patient_id"] = df["Path"].astype(str).map(extract_patient_id)
    frontal_df = df[df.get("Frontal/Lateral", pd.Series(["Frontal"] * len(df))).astype(str).str.lower() == "frontal"].reset_index(drop=True)

    # Patient-disjoint 15% test split, then ~15% of remainder as val
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    rem_idx, test_idx = next(gss_test.split(frontal_df, groups=frontal_df["patient_id"].to_numpy()))
    rem_df = frontal_df.iloc[rem_idx].reset_index(drop=True)
    test_df = frontal_df.iloc[test_idx].reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_idx, val_idx = next(gss_val.split(rem_df, groups=rem_df["patient_id"].to_numpy()))
    val_df = rem_df.iloc[val_idx].reset_index(drop=True)

    val_raw = pd.to_numeric(val_df["Consolidation"], errors="coerce").fillna(0.0).to_numpy()
    val_pos = int((val_raw == 1.0).sum())
    test_raw = pd.to_numeric(test_df["Consolidation"], errors="coerce").fillna(0.0).to_numpy()
    test_pos = int((test_raw == 1.0).sum())

    print("=== STEP 0B: Frontal Patient-Disjoint Split & Validation Audit ===")
    print(f"Frontal total: {len(frontal_df)} images | {frontal_df['patient_id'].nunique()} patients")
    print(f"Val split:  {len(val_df)} images | {val_df['patient_id'].nunique()} patients | Consolidation==1: {val_pos} ({val_pos/max(len(val_df),1):.4f})")
    print(f"Test split: {len(test_df)} images | {test_df['patient_id'].nunique()} patients | Consolidation==1: {test_pos} ({test_pos/max(len(test_df),1):.4f})")

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # Check ResNet-50 validation probability quantiles across seeds
    print("\n=== STEP 2 PRE-CHECK: ResNet-50 Validation Probabilities (first 2,000 val images) ===")
    val_sub = val_df.iloc[: min(len(val_df), 2000)]
    val_imgs = []
    for p_str in val_sub["Path"].tolist():
        ip = resolve_image_path(p_str, CSV_PATH, Path(r"F:\datasets\chexpert"))
        with Image.open(ip) as im:
            val_imgs.append(tf(im.convert("RGB")))
    val_batch = torch.stack(val_imgs, dim=0)

    for s in [42, 100, 2026]:
        ckpt = REQ2_ROOT / "resnet50" / f"seed_{s}" / "checkpoints" / f"best_resnet50_chexpert_seed{s}.pth"
        m = build_resnet50()
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        m.eval()
        with torch.no_grad():
            vp = torch.sigmoid(m(val_batch).squeeze(-1)).numpy()
        qs = np.percentile(vp, [0, 25, 50, 75, 95, 100])
        print(f"resnet50 seed_{s} | sha256={sha256_file(ckpt)[:16]} | val_prob min={qs[0]:.4f}, q25={qs[1]:.4f}, med={qs[2]:.4f}, q75={qs[3]:.4f}, p95={qs[4]:.4f}, max={qs[5]:.4f}")

    # Step 3: Compare seed 42 vs seed 2026 on 5 known-positive frontal images (target=1 vs target=0)
    pos_rows = frontal_df[pd.to_numeric(frontal_df["Consolidation"], errors="coerce") == 1.0].head(5)
    pos_tensors = []
    for p_str in pos_rows["Path"].tolist():
        ip = resolve_image_path(p_str, CSV_PATH, Path(r"F:\datasets\chexpert"))
        with Image.open(ip) as im:
            pos_tensors.append(tf(im.convert("RGB")))
    pos_batch = torch.stack(pos_tensors, dim=0)

    m42 = build_resnet50()
    m42.load_state_dict(torch.load(REQ2_ROOT / "resnet50" / "seed_42" / "checkpoints" / "best_resnet50_chexpert_seed42.pth", map_location="cpu", weights_only=False))
    m42.eval()

    m2026 = build_resnet50()
    m2026.load_state_dict(torch.load(REQ2_ROOT / "resnet50" / "seed_2026" / "checkpoints" / "best_resnet50_chexpert_seed2026.pth", map_location="cpu", weights_only=False))
    m2026.eval()

    with torch.no_grad():
        p42 = torch.sigmoid(m42(pos_batch).squeeze(-1)).numpy()
        p2026 = torch.sigmoid(m2026(pos_batch).squeeze(-1)).numpy()

    cam42_c1 = cam_layer4_pos_vs_neg(m42, pos_batch, target_class=1)
    cam2026_c1 = cam_layer4_pos_vs_neg(m2026, pos_batch, target_class=1)
    cam2026_c0 = cam_layer4_pos_vs_neg(m2026, pos_batch, target_class=0)

    print("\n=== STEP 3: ResNet-50 Seed 2026 vs Seed 42 on 5 Consolidation==1.0 Images ===")
    for i in range(len(pos_rows)):
        z42 = float(cam42_c1[i].max() <= 1e-8)
        z2026_c1 = float(cam2026_c1[i].max() <= 1e-8)
        z2026_c0 = float(cam2026_c0[i].max() <= 1e-8)
        corr_c1 = float(np.corrcoef(cam42_c1[i].ravel(), cam2026_c1[i].ravel())[0, 1]) if (not z42 and not z2026_c1) else np.nan
        corr_c0 = float(np.corrcoef(cam42_c1[i].ravel(), cam2026_c0[i].ravel())[0, 1]) if (not z42 and not z2026_c0) else np.nan
        print(
            f"img[{i}] prob42={p42[i]:.4f} (zero={int(z42)}) | prob2026={p2026[i]:.4f} "
            f"(zero_c1={int(z2026_c1)}, zero_c0={int(z2026_c0)}) | corr(42_c1, 2026_c1)={corr_c1:.3f}, corr(42_c1, 2026_c0)={corr_c0:.3f}"
        )


if __name__ == "__main__":
    main()

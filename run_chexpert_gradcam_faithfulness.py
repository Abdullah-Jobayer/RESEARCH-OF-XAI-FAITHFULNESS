import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageFilter
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True


def resolve_image_path(raw_path: str, csv_path: Path, data_root: Path | None) -> Path:
    p = Path(str(raw_path).strip())
    if p.is_absolute() and p.exists():
        return p
    bases = [b for b in [data_root, csv_path.parent, csv_path.parent.parent] if b is not None]
    for base in bases:
        c = base / p
        if c.exists():
            return c
    parts = p.parts
    for idx, part in enumerate(parts):
        if part in ("train", "valid", "test"):
            sub = Path(*parts[idx:])
            for base in bases:
                c = base / sub
                if c.exists():
                    return c
            break
    return (bases[0] / p) if bases else p


def extract_patient_id(raw_path: str) -> str:
    for part in Path(str(raw_path)).parts:
        if part.startswith("patient"):
            return part
    return str(raw_path)


def make_patient_disjoint_splits(df: pd.DataFrame, split_seed: int = 42, test_size: float = 0.15, val_size_of_rem: float = 0.15):
    """Patient-disjoint train / val / test split using GroupShuffleSplit."""
    groups = df["patient_id"].to_numpy()
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=split_seed)
    rem_idx, test_idx = next(gss_test.split(df, groups=groups))

    rem_df = df.iloc[rem_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size_of_rem, random_state=split_seed)
    train_idx, val_idx = next(gss_val.split(rem_df, groups=rem_df["patient_id"].to_numpy()))

    train_df = rem_df.iloc[train_idx].reset_index(drop=True)
    val_df = rem_df.iloc[val_idx].reset_index(drop=True)

    assert len(set(train_df["patient_id"]) & set(test_df["patient_id"])) == 0
    assert len(set(val_df["patient_id"]) & set(test_df["patient_id"])) == 0
    assert len(set(train_df["patient_id"]) & set(val_df["patient_id"])) == 0
    return train_df, val_df, test_df


def sample_patient_disjoint_subset(test_df: pd.DataFrame, max_samples: int, seed: int = 42, max_per_patient: int = 2) -> pd.DataFrame:
    """Samples disjoint patients (capped per patient) up to ~max_samples images."""
    rng = np.random.default_rng(seed)
    capped = (
        test_df.sample(frac=1.0, random_state=seed)
        .groupby("patient_id", group_keys=False)
        .head(max_per_patient)
    )
    unique_pats = capped["patient_id"].unique()
    est_pats = max(1, min(len(unique_pats), int(np.ceil(max_samples / max(1.0, max_per_patient * 0.75)))))
    chosen_pats = set(rng.choice(unique_pats, size=est_pats, replace=False).tolist())
    sub = capped[capped["patient_id"].isin(chosen_pats)].copy()
    if len(sub) > max_samples:
        sub = sub.iloc[:max_samples].copy()
    return sub.reset_index(drop=True)


class CheXpertEvalDataset(Dataset):
    """Locks U-Absent policy: 1.0 -> 1, while -1.0 (uncertain), 0.0, and NaN -> 0."""

    def __init__(self, df: pd.DataFrame, csv_path: Path, target_col: str, image_size: int = 224, data_root: Path | None = None):
        self.df = df.reset_index(drop=True)
        self.paths = [resolve_image_path(x, csv_path, data_root) for x in self.df["Path"].tolist()]
        raw = pd.to_numeric(self.df[target_col], errors="coerce").fillna(0.0).to_numpy()
        self.labels = np.where(raw == 1.0, 1.0, 0.0).astype(np.float32)
        self.image_size = image_size
        self.tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB").resize((self.image_size, self.image_size))
        return self.tf(rgb), torch.tensor(self.labels[idx], dtype=torch.float32), idx


def build_backbone(arch: str, num_classes: int = 1) -> nn.Module:
    arch = arch.lower()
    if arch == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        return m
    if arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Unsupported arch: {arch}")


def compute_cam_7x7(model: nn.Module, arch: str, images: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    arch = arch.lower()

    if arch == "densenet121":
        feats = F.relu(model.features(images), inplace=False)
        feats.retain_grad()
        pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
        logits = model.classifier(pooled).squeeze(-1)
    elif arch == "resnet50":
        x = model.conv1(images)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        feats = model.layer4(x)
        feats.retain_grad()
        pooled = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
        logits = model.fc(pooled).squeeze(-1)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    probs = torch.sigmoid(logits).detach()
    logits.sum().backward()

    grads = feats.grad
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(dim=1))
    cam_7x7 = F.interpolate(cam.unsqueeze(1), size=(7, 7), mode="bilinear", align_corners=False).squeeze(1)

    cam_np = cam_7x7.detach().cpu().numpy()
    flat = cam_np.reshape(len(cam_np), -1)
    mn = flat.min(axis=1, keepdims=True)
    mx = flat.max(axis=1, keepdims=True)
    denom = np.where((mx - mn) > 1e-8, mx - mn, 1.0)
    cam_norm = ((flat - mn) / denom).reshape(cam_np.shape).astype(np.float32)
    return cam_norm, probs


@torch.no_grad()
def predict_probs_only(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for images, y, _ in loader:
        images = images.to(device)
        p = torch.sigmoid(model(images).squeeze(-1)).cpu().numpy()
        probs.append(np.atleast_1d(p))
        labels.append(np.atleast_1d(y.numpy()))
    return np.concatenate(probs), np.concatenate(labels)


def calibrate_threshold_youden(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresh = roc_curve(y_true, y_prob)
    j = tpr - fpr
    best_t = float(thresh[int(np.argmax(j))])
    return float(np.clip(best_t, 0.01, 0.99))


@torch.no_grad()
def deletion_curve_auc(
    model: nn.Module,
    images: torch.Tensor,
    scores_7x7: np.ndarray,
    baseline: str,
    device: torch.device,
    steps: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    b, _, h, w = images.shape
    mask_up = torch.from_numpy(scores_7x7)[:, None, :, :].to(device)
    mask_up = F.interpolate(mask_up, size=(h, w), mode="bilinear", align_corners=False).squeeze(1)

    if baseline == "mean_zero":
        repl = torch.zeros_like(images)
    elif baseline == "gaussian_blur":
        blurred = []
        inv_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        inv_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
        for i in range(b):
            px = (images[i] * inv_std + inv_mean).clamp(0.0, 1.0).cpu()
            pil = transforms.ToPILImage()(px).filter(ImageFilter.GaussianBlur(radius=8))
            t = transforms.ToTensor()(pil).to(device)
            blurred.append((t - inv_mean) / inv_std)
        repl = torch.stack(blurred, dim=0)
    else:
        raise ValueError(f"Unknown baseline: {baseline}")

    flat_scores = mask_up.reshape(b, -1)
    order = torch.argsort(flat_scores, dim=1, descending=True)
    n_pix = flat_scores.shape[1]

    aucs, drop30 = [], []
    p0 = torch.sigmoid(model(images).squeeze(-1))

    for i in range(b):
        curve = [float(p0[i].item())]
        val_30 = curve[0]
        for frac in steps[1:]:
            k = int(round(frac * n_pix))
            x_mod = images[i].clone().reshape(images.shape[1], -1)
            r_mod = repl[i].reshape(images.shape[1], -1)
            if k > 0:
                x_mod[:, order[i, :k]] = r_mod[:, order[i, :k]]
            p_k = float(torch.sigmoid(model(x_mod.view_as(images[i]).unsqueeze(0)).squeeze()).item())
            curve.append(p_k)
            if abs(frac - 0.3) < 1e-6:
                val_30 = max(0.0, float(p0[i].item()) - p_k)
        aucs.append(float(np.trapezoid(curve, steps)))
        drop30.append(val_30)

    return np.array(aucs, dtype=np.float64), np.array(drop30, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--arch", required=True, choices=["densenet121", "resnet50"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ckpt-path", required=True)
    ap.add_argument("--meta-path", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-col", default="Consolidation")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--frontal-only", action="store_true")
    ap.add_argument("--recalibrate-val-thresh", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-per-patient", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_path = Path(args.train_csv)
    data_root = Path(args.data_root) if args.data_root else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    df["patient_id"] = df["Path"].astype(str).map(extract_patient_id)
    if args.frontal_only and "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"].astype(str).str.lower() == "frontal"].reset_index(drop=True)

    _, val_df, test_df = make_patient_disjoint_splits(df, split_seed=args.split_seed)
    if args.max_samples:
        test_df = sample_patient_disjoint_subset(test_df, max_samples=args.max_samples, seed=args.split_seed, max_per_patient=args.max_per_patient)

    model = build_backbone(args.arch, num_classes=1).to(device)
    state = torch.load(args.ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()

    thresh = 0.5
    if args.meta_path and Path(args.meta_path).exists():
        meta = json.loads(Path(args.meta_path).read_text(encoding="utf-8"))
        thresh = float(meta.get("frozen_threshold", 0.5))

    val_raw = pd.to_numeric(val_df[args.target_col], errors="coerce").fillna(0.0).to_numpy()
    val_pos_count = int((val_raw == 1.0).sum())

    if args.recalibrate_val_thresh or not (args.meta_path and Path(args.meta_path).exists()):
        val_ds = CheXpertEvalDataset(val_df, csv_path, args.target_col, args.image_size, data_root)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        v_probs, v_labels = predict_probs_only(model, val_loader, device)
        thresh = calibrate_threshold_youden(v_labels, v_probs)

    ds = CheXpertEvalDataset(test_df, csv_path, args.target_col, args.image_size, data_root)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    rng = np.random.default_rng(args.seed)
    rows = []
    all_cams = []

    for images, labels, idxs in tqdm(loader, desc=f"{args.arch} seed={args.seed} (patient-disjoint)"):
        images = images.to(device)
        cams_7x7, probs = compute_cam_7x7(model, args.arch, images)
        all_cams.append(cams_7x7)

        is_zero = (cams_7x7.reshape(len(cams_7x7), -1).max(axis=1) <= 1e-8).astype(int)
        rand_scores = rng.random(size=cams_7x7.shape, dtype=np.float32)

        g_mz, d30_mz = deletion_curve_auc(model, images, cams_7x7, "mean_zero", device)
        r_mz, _ = deletion_curve_auc(model, images, rand_scores, "mean_zero", device)

        g_gb, d30_gb = deletion_curve_auc(model, images, cams_7x7, "gaussian_blur", device)
        r_gb, _ = deletion_curve_auc(model, images, rand_scores, "gaussian_blur", device)

        probs_np = probs.cpu().numpy()
        labels_np = labels.numpy().astype(int)
        preds_np = (probs_np >= thresh).astype(int)

        for j, r_idx in enumerate(idxs.tolist()):
            orig_row = ds.df.iloc[r_idx]
            raw_sex = str(orig_row.get("Sex", orig_row.get("sex", "Unknown"))).strip()
            sex_norm = raw_sex if raw_sex in ("Female", "Male") else "Unknown"
            rows.append({
                "image_id": str(orig_row["Path"]),
                "patient_id": str(orig_row["patient_id"]),
                "sex": sex_norm,
                "age": orig_row.get("Age", np.nan),
                "label": int(labels_np[j]),
                "prob": float(probs_np[j]),
                "pred": int(preds_np[j]),
                "is_zero_map": int(is_zero[j]),
                "gradcam_del_auc": float(g_mz[j]),
                "random_del_auc": float(r_mz[j]),
                "faithfulness_gain": float(r_mz[j] - g_mz[j]),
                "gradcam_drop_30": float(d30_mz[j]),
                "gradcam_del_auc_blur": float(g_gb[j]),
                "random_del_auc_blur": float(r_gb[j]),
                "faithfulness_gain_blur": float(r_gb[j] - g_gb[j]),
                "gradcam_drop_30_blur": float(d30_gb[j]),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_dir / "deletion_scores.csv", index=False)
    np.save(out_dir / "test_gradcam_7x7.npy", np.concatenate(all_cams, axis=0))

    p_arr = out_df["prob"].to_numpy(dtype=float)
    nz_df = out_df[out_df["is_zero_map"] == 0]
    summary = {
        "arch": args.arch,
        "seed": args.seed,
        "split_type": "patient_disjoint_GroupShuffleSplit",
        "frontal_only": bool(args.frontal_only),
        "n_val_images": int(len(val_df)),
        "n_val_pos": int(val_pos_count),
        "n_test": int(len(out_df)),
        "n_patients_test": int(out_df["patient_id"].nunique()),
        "n_pos_test": int((out_df["label"] == 1).sum()),
        "n_nonzero_cam": int(len(nz_df)),
        "n_nonzero_female": int((nz_df["sex"] == "Female").sum()),
        "n_nonzero_male": int((nz_df["sex"] == "Male").sum()),
        "threshold_used": round(float(thresh), 5),
        "frac_ge_thresh": round(float((p_arr >= thresh).mean()), 4),
        "prob_quantiles": {k: round(float(v), 5) for k, v in zip(["min", "q25", "med", "q75", "max"], np.percentile(p_arr, [0, 25, 50, 75, 100]))},
        "auroc": round(float(roc_auc_score(out_df["label"], out_df["prob"])), 4) if out_df["label"].nunique() > 1 else None,
        "brier": round(float(brier_score_loss(out_df["label"], out_df["prob"])), 4),
        "zero_map_rate_pooled": round(float(out_df["is_zero_map"].mean()), 4),
        "zero_map_rate_by_sex": out_df.groupby("sex")["is_zero_map"].mean().round(4).to_dict(),
        "delta_f_mean_zero": round(float(out_df["faithfulness_gain"].mean()), 4),
        "delta_f_gaussian_blur": round(float(out_df["faithfulness_gain_blur"].mean()), 4),
    }
    (out_dir / "chexpert_replication_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def build_backbone(arch: str) -> nn.Module:
    if arch == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, 1)
        return m
    if arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m
    raise ValueError(arch)


def diagnose_step1_dataset():
    print("=== STEP 1: Dataset & Split Size Audit ===")
    if not CSV_PATH.exists():
        print(f"CSV not found at {CSV_PATH}")
        return None
    df = pd.read_csv(CSV_PATH)
    df["patient_id"] = df["Path"].astype(str).map(extract_patient_id)
    frontal_mask = df.get("Frontal/Lateral", pd.Series(["Frontal"] * len(df))).astype(str).str.lower() == "frontal"
    raw_c = pd.to_numeric(df.get("Consolidation", pd.Series([np.nan] * len(df))), errors="coerce")
    pos_c = (raw_c == 1.0).sum()
    unc_c = (raw_c == -1.0).sum()

    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
    overlap_val_test = len(set(val_df["patient_id"]) & set(test_df["patient_id"]))

    print(f"Total CSV rows: {len(df)} | Unique patients: {df['patient_id'].nunique()}")
    print(f"Frontal rows: {frontal_mask.sum()} | Consolidation==1.0: {pos_c} | Consolidation==-1.0: {unc_c}")
    print(f"Row-split sizes (split_seed=42): train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"Val/Test overlapping patient_ids under row split: {overlap_val_test} (confirms row split is NOT patient-disjoint)")
    return df


def diagnose_step2_thresholds_and_probs():
    print("\n=== STEP 2: Threshold Collapse & Probability Distribution Audit ===")
    rows = []
    for arch in ["densenet121", "resnet50"]:
        for seed in [42, 100, 2026]:
            meta_p = REQ2_ROOT / arch / f"seed_{seed}" / "run_metadata.json"
            scores_p = EVAL_ROOT / arch / f"seed_{seed}" / "deletion_scores.csv"
            thresh = 0.5
            meta_present = meta_p.exists()
            if meta_present:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                thresh = float(meta.get("frozen_threshold", 0.5))
            if not scores_p.exists():
                continue
            sdf = pd.read_csv(scores_p)
            p = sdf["prob"].to_numpy(dtype=float)
            frac_above = float((p >= thresh).mean())
            q_min, q1, med, q3, q_max = np.percentile(p, [0, 25, 50, 75, 100])
            rows.append({
                "arch": arch,
                "seed": seed,
                "meta_exists": meta_present,
                "thresh_used": thresh,
                "n_pos_in_200": int((sdf["label"] == 1).sum()),
                "prob_min": round(float(q_min), 5),
                "prob_q1": round(float(q1), 5),
                "prob_med": round(float(med), 5),
                "prob_q3": round(float(q3), 5),
                "prob_max": round(float(q_max), 5),
                "frac_ge_thresh": round(frac_above, 4),
            })
    out_df = pd.DataFrame(rows)
    print(out_df.to_string(index=False))
    out_df.to_csv(EVAL_ROOT / "diag_step2_threshold_probs.csv", index=False)


def diagnose_step3_resnet_2026():
    print("\n=== STEP 3: ResNet-50 Seed 2026 Anomaly Check ===")
    for seed in [42, 100, 2026]:
        ckpt = REQ2_ROOT / "resnet50" / f"seed_{seed}" / "checkpoints" / f"best_resnet50_chexpert_seed{seed}.pth"
        cam_p = EVAL_ROOT / "resnet50" / f"seed_{seed}" / "test_gradcam_7x7.npy"
        if ckpt.exists():
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            fc_w = sd.get("fc.weight", next(iter(sd.values())))
            print(
                f"resnet50 seed_{seed}: sha256={sha256_file(ckpt)} | "
                f"fc.weight mean={float(fc_w.mean()):.5f}, std={float(fc_w.std()):.5f}"
            )
        if cam_p.exists():
            cams = np.load(cam_p)
            max_per_img = cams.reshape(len(cams), -1).max(axis=1)
            print(
                f"  cams {cams.shape}: zero_frac={(max_per_img <= 1e-8).mean():.4f} | "
                f"max_val min={max_per_img.min():.5f}, med={np.median(max_per_img):.5f}, max={max_per_img.max():.5f}"
            )


if __name__ == "__main__":
    diagnose_step1_dataset()
    diagnose_step2_thresholds_and_probs()
    diagnose_step3_resnet_2026()

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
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


def compute_gradcam_batch(model: torch.nn.Module, images: torch.Tensor) -> np.ndarray:
    """
    Compute 7x7 Grad-CAM maps for DenseNet-121 without relying on in-place ReLU hooks
    (DirectML-safe). Returns normalized maps of shape (B, 7, 7) in [0, 1].
    """
    model.zero_grad(set_to_none=True)

    features = model.features(images)
    features = F.relu(features, inplace=False)
    features.retain_grad()

    pooled = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
    logits = model.classifier(pooled).squeeze(1)

    # Backprop sum of target logits (each sample's gradient is independent)
    logits.sum().backward()

    grads = features.grad  # (B, C, 7, 7)
    weights = grads.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
    cam = (weights * features).sum(dim=1)  # (B, 7, 7)
    cam = F.relu(cam)

    # Min-max normalize each map independently to [0, 1]
    cam_np = cam.detach().cpu().numpy()
    b = cam_np.shape[0]
    flat = cam_np.reshape(b, -1)
    max_vals = flat.max(axis=1, keepdims=True)
    min_vals = flat.min(axis=1, keepdims=True)
    denom = np.where((max_vals - min_vals) > 1e-8, max_vals - min_vals, 1.0)
    cam_norm = ((flat - min_vals) / denom).reshape(cam_np.shape)
    return cam_norm.astype(np.float32)


def save_sample_overlays(
    pred_df: pd.DataFrame,
    cams: np.ndarray,
    image_size: int,
    out_dir: Path,
    n_per_group: int = 2,
) -> None:
    """Save qualitative Grad-CAM overlays for TP/FP/TN/FN across Female and Male."""
    overlay_dir = out_dir / "sample_overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    id_to_idx = {img_id: i for i, img_id in enumerate(pred_df["image_id"])}
    samples = []
    for sex in ["Female", "Male"]:
        for label in [1, 0]:
            sub = pred_df[(pred_df["sex"] == sex) & (pred_df["label"] == label) & (pred_df["correct"] == 1)]
            samples.append(sub.head(n_per_group))

    sample_df = pd.concat(samples, ignore_index=True)

    for _, row in sample_df.iterrows():
        idx = id_to_idx[row["image_id"]]
        cam_7x7 = torch.from_numpy(cams[idx])[None, None, :, :]
        cam_up = F.interpolate(
            cam_7x7, size=(image_size, image_size), mode="bilinear", align_corners=False
        )[0, 0].numpy()

        img = Image.open(row["image_path"]).convert("RGB").resize((image_size, image_size))

        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
        axes[0].imshow(img)
        axes[0].set_title(f"{row['sex']} | True={row['label']} | Prob={row['prob']:.2f}")
        axes[0].axis("off")

        axes[1].imshow(img)
        axes[1].imshow(cam_up, cmap="jet", alpha=0.45)
        axes[1].set_title("Grad-CAM Overlay")
        axes[1].axis("off")

        plt.tight_layout()
        fname = f"{row['sex']}_y{row['label']}_{row['image_id'].replace('.png', '')}.png"
        plt.savefig(overlay_dir / fname, dpi=150)
        plt.close()


def run_gradcam(config_path: str = "configs/training.yaml") -> None:
    with open(PROJECT_ROOT / config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device, device_label = get_device()
    print(f"Using device: {device_label}")

    cls_dir = PROJECT_ROOT / cfg["training"]["output_dir"]
    ckpt_path = cls_dir / "checkpoints" / "best_densenet121.pth"
    pred_csv = cls_dir / "test_predictions.csv"

    out_dir = PROJECT_ROOT / "outputs" / "explainability"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_densenet121(pretrained=False, num_classes=cfg["model"]["num_classes"])
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    model = model.to(device)
    model.eval()

    test_ds = ChestXrayDataset(
        PROJECT_ROOT / cfg["data"]["test_manifest"],
        image_size=cfg["data"]["image_size"],
        is_train=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    all_ids = []
    all_cams = []

    for images, _, image_ids in tqdm(test_loader, desc="Generating Grad-CAM"):
        images = images.to(device)
        cams = compute_gradcam_batch(model, images)
        all_cams.append(cams)
        all_ids.extend(image_ids)

    cams_array = np.concatenate(all_cams, axis=0)  # (N, 7, 7)

    # Gate 4 sanity checks
    n_nan = int(np.isnan(cams_array).sum())
    zero_maps = int((cams_array.reshape(len(cams_array), -1).max(axis=1) <= 1e-8).sum())

    np.save(out_dir / "test_gradcam_7x7.npy", cams_array)
    pd.DataFrame({"image_id": all_ids}).to_csv(out_dir / "test_gradcam_index.csv", index=False)

    audit = {
        "n_images": int(len(all_ids)),
        "map_shape": list(cams_array.shape),
        "nan_count": n_nan,
        "all_zero_maps": zero_maps,
        "mean_activation": round(float(cams_array.mean()), 4),
        "std_activation": round(float(cams_array.std()), 4),
        "gate_4_passed": (n_nan == 0),
    }
    with open(out_dir / "gradcam_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    if pred_csv.exists():
        pred_df = pd.read_csv(pred_csv)
        # Ensure index alignment matches test_loader order
        pred_df = pd.DataFrame({"image_id": all_ids}).merge(pred_df, on="image_id", how="left")
        save_sample_overlays(pred_df, cams_array, cfg["data"]["image_size"], out_dir)

    print("Gate 4 Audit:", audit)
    print(f"Saved Grad-CAM maps and overlays to: {out_dir}")


if __name__ == "__main__":
    run_gradcam()
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.transforms.functional as TF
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


def compute_auc(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x, axis=1)
    return np.trapz(y, x, axis=1)


def build_deletion_masks(
    cam_7x7: np.ndarray,
    fractions: list[float],
    image_size: int = 224,
    random_order: bool = False,
    rng: np.random.Generator | None = None,
) -> torch.Tensor:
    b = cam_7x7.shape[0]
    n_cells = 49
    s = len(fractions)
    masks_7x7 = np.ones((b, s, n_cells), dtype=np.float32)

    for i in range(b):
        if random_order:
            order = rng.permutation(n_cells)
        else:
            order = np.argsort(-cam_7x7[i].reshape(-1))

        for step_idx, frac in enumerate(fractions):
            k = int(round(frac * n_cells))
            if k > 0:
                masks_7x7[i, step_idx, order[:k]] = 0.0

    masks_tensor = torch.from_numpy(masks_7x7.reshape(b * s, 1, 7, 7))
    masks_up = F.interpolate(masks_tensor, size=(image_size, image_size), mode="nearest")
    return masks_up.view(b, s, 1, image_size, image_size)


def patient_bootstrap_mean_median(
    df: pd.DataFrame,
    patient_col: str,
    val_col: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Patient-clustered bootstrap for mean and median."""
    vals = df[val_col].to_numpy(dtype=np.float64)
    _, inv = np.unique(df[patient_col].to_numpy(), return_inverse=True)
    n_p = int(inv.max()) + 1

    p_sum = np.bincount(inv, weights=vals, minlength=n_p)
    p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))
    boot_means = p_sum[idx].sum(axis=1) / p_cnt[idx].sum(axis=1)

    p_means = p_sum / np.maximum(p_cnt, 1.0)
    boot_medians = np.median(p_means[idx], axis=1)

    mean_lo, mean_hi = np.percentile(boot_means, [2.5, 97.5])
    med_lo, med_hi = np.percentile(boot_medians, [2.5, 97.5])

    return {
        "n_images": int(len(df)),
        "n_patients": int(n_p),
        "mean": round(float(vals.mean()), 5),
        "mean_ci_low": round(float(mean_lo), 5),
        "mean_ci_high": round(float(mean_hi), 5),
        "median_image": round(float(np.median(vals)), 5),
        "median_patient": round(float(np.median(p_means)), 5),
        "median_patient_ci_low": round(float(med_lo), 5),
        "median_patient_ci_high": round(float(med_hi), 5),
        "excludes_zero_positive": bool(mean_lo > 0.0),
    }


def run_validation(
    config_path: str = "configs/training.yaml",
    practical_threshold: float = 0.02,
    random_seeds: tuple[int, ...] = (42, 100, 2026),
    n_boot: int = 2000,
    boot_seed: int = 42,
) -> None:
    with open(PROJECT_ROOT / config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = PROJECT_ROOT / "outputs" / "faithfulness"
    scores_df = pd.read_csv(out_dir / "deletion_scores.csv")

    # 1. Sign-convention check
    recomputed = scores_df["random_del_auc"] - scores_df["gradcam_del_auc"]
    max_diff = float(np.max(np.abs(recomputed - scores_df["faithfulness_gain"])))
    assert max_diff < 1e-6, f"Sign convention mismatch! Max diff = {max_diff}"

    patient_col = "patient_id" if "patient_id" in scores_df.columns else "Patient ID"
    sex_col = "sex" if "sex" in scores_df.columns else "Patient Gender"

    # 2. Zero-map audit by sex
    ct = pd.crosstab(scores_df[sex_col], scores_df["is_zero_map"])
    chi2, zero_p, _, _ = chi2_contingency(ct)
    zero_rates = scores_df.groupby(sex_col)["is_zero_map"].mean().round(4).to_dict()

    # 3. Primary contrast (Constant/Mean 0.0 baseline from Stage 5)
    nz_df = scores_df[scores_df["is_zero_map"] == 0].copy()
    stats_all = patient_bootstrap_mean_median(scores_df, patient_col, "faithfulness_gain", n_boot, boot_seed)
    stats_nz = patient_bootstrap_mean_median(nz_df, patient_col, "faithfulness_gain", n_boot, boot_seed)

    # 4. Perturbation robustness (Gaussian Blur) + Multi-seed random reproducibility
    device, device_label = get_device()
    print(f"Using device: {device_label}")

    cls_dir = PROJECT_ROOT / cfg["training"]["output_dir"]
    exp_dir = PROJECT_ROOT / "outputs" / "explainability"
    ckpt_path = cls_dir / "checkpoints" / "best_densenet121.pth"
    cams = np.load(exp_dir / "test_gradcam_7x7.npy")

    model = build_densenet121(pretrained=False, num_classes=cfg["model"]["num_classes"])
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    model = model.to(device)
    model.eval()

    image_size = cfg["data"]["image_size"]
    test_ds = ChestXrayDataset(
        PROJECT_ROOT / cfg["data"]["test_manifest"],
        image_size=image_size,
        is_train=False,
    )

    nz_indices = np.where(cams.reshape(len(cams), -1).max(axis=1) > 1e-8)[0].tolist()
    nz_subset = Subset(test_ds, nz_indices)
    nz_loader = DataLoader(
        nz_subset,
        batch_size=32,
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    fractions = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    frac_arr = np.array(fractions, dtype=np.float32)
    rngs = {s: np.random.default_rng(s) for s in random_seeds}

    all_ids = []
    blur_cam_aucs = []
    blur_rand_aucs = {s: [] for s in random_seeds}
    mean_rand_aucs = {s: [] for s in random_seeds}

    offset = 0
    with torch.no_grad():
        for images, _, image_ids in tqdm(nz_loader, desc="Blur & Multi-Seed Validation"):
            b = images.size(0)
            batch_idx = nz_indices[offset : offset + b]
            batch_cams = cams[batch_idx]
            offset += b

            blurred = TF.gaussian_blur(images, kernel_size=[21, 21], sigma=[10.0, 10.0])
            images_d = images.to(device)
            blurred_d = blurred.to(device)

            cam_masks = build_deletion_masks(batch_cams, fractions, image_size=image_size, random_order=False)
            blur_cam_probs = np.zeros((b, len(fractions)), dtype=np.float32)
            for s_idx in range(len(fractions)):
                m = cam_masks[:, s_idx].to(device)
                masked = images_d * m + blurred_d * (1.0 - m)
                blur_cam_probs[:, s_idx] = torch.sigmoid(model(masked).squeeze(1)).cpu().numpy()
            blur_cam_aucs.extend(compute_auc(blur_cam_probs, frac_arr).tolist())

            zero_img_prob = torch.sigmoid(model(torch.zeros_like(images_d)).squeeze(1)).cpu().numpy()

            for seed in random_seeds:
                r_masks = build_deletion_masks(
                    batch_cams, fractions, image_size=image_size, random_order=True, rng=rngs[seed]
                )
                b_probs = np.zeros((b, len(fractions)), dtype=np.float32)
                m_probs = np.zeros((b, len(fractions)), dtype=np.float32)

                b_probs[:, 0] = blur_cam_probs[:, 0]
                b_probs[:, -1] = blur_cam_probs[:, -1]
                m_probs[:, 0] = blur_cam_probs[:, 0]
                m_probs[:, -1] = zero_img_prob

                for s_idx in range(1, len(fractions) - 1):
                    m = r_masks[:, s_idx].to(device)
                    b_masked = images_d * m + blurred_d * (1.0 - m)
                    m_masked = images_d * m
                    b_probs[:, s_idx] = torch.sigmoid(model(b_masked).squeeze(1)).cpu().numpy()
                    m_probs[:, s_idx] = torch.sigmoid(model(m_masked).squeeze(1)).cpu().numpy()

                blur_rand_aucs[seed].extend(compute_auc(b_probs, frac_arr).tolist())
                mean_rand_aucs[seed].extend(compute_auc(m_probs, frac_arr).tolist())

            all_ids.extend(image_ids)

    val_df = pd.DataFrame({"image_id": all_ids, "blur_gradcam_auc": blur_cam_aucs})
    for seed in random_seeds:
        val_df[f"blur_rand_auc_s{seed}"] = blur_rand_aucs[seed]
        val_df[f"blur_delta_f_s{seed}"] = val_df[f"blur_rand_auc_s{seed}"] - val_df["blur_gradcam_auc"]
        val_df[f"mean_rand_auc_s{seed}"] = mean_rand_aucs[seed]

    val_df = nz_df.merge(val_df, on="image_id", how="inner")
    for seed in random_seeds:
        val_df[f"mean_delta_f_s{seed}"] = val_df[f"mean_rand_auc_s{seed}"] - val_df["gradcam_del_auc"]

    val_df.to_csv(out_dir / "validation_perturbation_scores.csv", index=False)

    blur_primary = patient_bootstrap_mean_median(val_df, patient_col, f"blur_delta_f_s{random_seeds[0]}", n_boot, boot_seed)
    seed_stability = {
        "mean_baseline": {
            f"seed_{s}": patient_bootstrap_mean_median(val_df, patient_col, f"mean_delta_f_s{s}", n_boot, boot_seed)
            for s in random_seeds
        },
        "blur_baseline": {
            f"seed_{s}": patient_bootstrap_mean_median(val_df, patient_col, f"blur_delta_f_s{s}", n_boot, boot_seed)
            for s in random_seeds
        },
    }

    clears_mean = bool(stats_nz["excludes_zero_positive"] and stats_nz["mean"] >= practical_threshold)
    clears_blur = bool(blur_primary["excludes_zero_positive"] and blur_primary["mean"] >= practical_threshold)
    mean_decision = "PASS" if clears_mean else "FAIL"
    blur_decision = "PASS" if clears_blur else "FAIL"

    report = {
        "scoring_convention": "Delta_F = AUC_random - AUC_gradcam (positive = Grad-CAM more faithful than random)",
        "sign_convention_verified": True,
        "explanation_scope": "Grad-CAM only (DenseNet-121 final conv block, 7x7 native grid)",
        "bootstrap_spec": {"unit": "patient_id", "iterations": n_boot, "seed": boot_seed},
        "practical_threshold": practical_threshold,
        "zero_map_audit": {
            "n_total": int(len(scores_df)),
            "n_zero_maps": int(scores_df["is_zero_map"].sum()),
            "pct_zero_maps": round(100.0 * float(scores_df["is_zero_map"].mean()), 2),
            "zero_rate_by_sex": zero_rates,
            "sex_chi2_p_value": round(float(zero_p), 5),
        },
        "primary_mean_baseline_all_test": stats_all,
        "primary_mean_baseline_nonzero_cam": stats_nz,
        "primary_blur_baseline_nonzero_cam": blur_primary,
        "clears_practical_threshold_mean_nz": clears_mean,
        "clears_practical_threshold_blur_nz": clears_blur,
        "primary_mean_baseline_decision": mean_decision,
        "blur_baseline_decision": blur_decision,
        "overall_stage5_decision": f"MIXED (Mean 0.0: {mean_decision}; Gaussian Blur: {blur_decision})",
        "multi_seed_stability": seed_stability,
    }

    with open(out_dir / "stage5_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== STAGE 5 VALIDATION SUMMARY (THRESHOLD = 0.02) ===")
    print(f"Sign convention verified: {report['sign_convention_verified']} (Delta_F = Random AUC - Grad-CAM AUC)")
    print(f"Zero maps: {report['zero_map_audit']['n_zero_maps']}/{report['zero_map_audit']['n_total']} ({report['zero_map_audit']['pct_zero_maps']}%) | By sex: {zero_rates} (chi2 p={report['zero_map_audit']['sex_chi2_p_value']})")
    print(f"Mean 0.0 Baseline (Non-Zero CAM): Mean Delta_F = {stats_nz['mean']:.5f} (95% CI [{stats_nz['mean_ci_low']:.5f}, {stats_nz['mean_ci_high']:.5f}]) | Threshold = {practical_threshold:.2f} | Decision: {mean_decision}")
    print(f"Gaussian Blur Baseline (Non-Zero CAM): Mean Delta_F = {blur_primary['mean']:.5f} (95% CI [{blur_primary['mean_ci_low']:.5f}, {blur_primary['mean_ci_high']:.5f}]) | Threshold = {practical_threshold:.2f} | Decision: {blur_decision}")
    print(f"Overall Stage 5 Decision: {report['overall_stage5_decision']}")


if __name__ == "__main__":
    run_validation()

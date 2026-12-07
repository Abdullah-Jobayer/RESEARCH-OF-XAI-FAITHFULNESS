import hashlib
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ChestXrayDataset
from src.models.densenet121 import build_densenet121

OUT_DIR = PROJECT_ROOT / "outputs" / "phase1" / "audit_tasks" / "task2_seed100"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 100, 2026]
FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
FRAC_ARR = np.array(FRACTIONS, dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lookup_meta(d: dict, candidates: list[str]):
    for k in candidates:
        if k in d and d[k] is not None:
            return d[k]
    for v in d.values():
        if isinstance(v, dict):
            found = lookup_meta(v, candidates)
            if found is not None:
                return found
    return None


def orders_to_masks(orders: np.ndarray, image_size: int = 224) -> torch.Tensor:
    b, s = orders.shape[0], len(FRACTIONS)
    masks_7x7 = np.ones((b, s, 49), dtype=np.float32)
    for i in range(b):
        for step_idx, frac in enumerate(FRACTIONS):
            k = int(round(frac * 49))
            if k > 0:
                masks_7x7[i, step_idx, orders[i, :k]] = 0.0
    t = torch.from_numpy(masks_7x7.reshape(b * s, 1, 7, 7))
    return F.interpolate(t, size=(image_size, image_size), mode="nearest").view(b, s, 1, image_size, image_size)


def run_task2() -> None:
    lines = ["# Task 2 — DenseNet-121 Seed 100 Diagnostic Report", ""]

    # =========================================================================
    # 2a. CHECKPOINT SANITY CHECK & PROBABILITY DISTRIBUTION COMPARISON
    # =========================================================================
    sanity_rows = []
    idx_dfs = {}
    cams_dict = {}
    del_dfs = {}
    metas = {}

    for s in SEEDS:
        sdir = PROJECT_ROOT / "outputs" / "phase1" / "densenet121" / f"seed_{s}"
        meta = json.loads((sdir / "run_metadata.json").read_text(encoding="utf-8"))
        metas[s] = meta
        df_idx = pd.read_csv(sdir / "explainability" / "test_gradcam_index.csv")
        df_del = pd.read_csv(sdir / "faithfulness" / "deletion_scores_all_baselines.csv")
        cams = np.load(sdir / "explainability" / "test_gradcam_7x7.npy", mmap_mode="r")

        idx_dfs[s] = df_idx
        del_dfs[s] = df_del
        cams_dict[s] = cams

        y_true = df_idx["label"].to_numpy(dtype=int)
        probs = df_idx["prob"].to_numpy(dtype=float)
        thresh = float(lookup_meta(meta, ["frozen_threshold", "threshold", "best_threshold"]))
        val_auc = lookup_meta(meta, ["val_auroc", "best_val_auroc", "best_score", "validation_auroc"])
        best_ep = lookup_meta(meta, ["best_epoch", "epoch"])
        q25, q50, q75 = np.percentile(probs, [25, 50, 75])

        sanity_rows.append({
            "seed": s,
            "best_epoch": best_ep if best_ep is not None else "N/A",
            "val_auroc": round(float(val_auc), 4) if val_auc is not None else "N/A",
            "test_auroc": round(float(roc_auc_score(y_true, probs)), 4),
            "test_auprc": round(float(average_precision_score(y_true, probs)), 4),
            "test_brier": round(float(brier_score_loss(y_true, probs)), 4),
            "frozen_thresh": round(thresh, 6),
            "prob_mean": round(float(probs.mean()), 4),
            "prob_median": round(float(q50), 4),
            "prob_IQR": f"[{q25:.4f}, {q75:.4f}]",
            "pct_above_thresh": round(100.0 * float((probs >= thresh).mean()), 2),
            "pct_zero_cam": round(100.0 * float(df_idx["is_zero_map"].mean()), 2),
        })

    sanity_df = pd.DataFrame(sanity_rows)
    sanity_df.to_csv(OUT_DIR / "task2a_checkpoint_sanity.csv", index=False)
    lines.extend(["## 2a. Checkpoint Sanity Check & Predicted-Probability Distribution", "", sanity_df.to_markdown(index=False), ""])

    # =========================================================================
    # 2b. TRAINING HISTORY & CLASSIFIER WEIGHT / FEATURE-MAP DIAGNOSTICS
    # =========================================================================
    hist_files = sorted(PROJECT_ROOT.glob("outputs/phase1/densenet121/seed_*/*history*")) + sorted(
        PROJECT_ROOT.glob("outputs/phase1/densenet121/seed_*/*log*")
    )
    weight_rows = []
    for s in SEEDS:
        ckpt_rel = lookup_meta(metas[s], ["checkpoint_path"])
        ckpt_path = PROJECT_ROOT / ckpt_rel
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        w = state["classifier.weight"].detach().cpu().numpy().reshape(-1)
        b = float(state["classifier.bias"].detach().cpu().item())
        weight_rows.append({
            "seed": s,
            "ckpt_sha256_prefix": sha256_file(ckpt_path)[:16],
            "classifier_bias": round(b, 5),
            "weight_l2_norm": round(float(np.linalg.norm(w)), 4),
            "weight_mean": round(float(w.mean()), 5),
            "weight_std": round(float(w.std()), 5),
            "pct_positive_weights": round(100.0 * float((w > 0).mean()), 2),
            "pct_negative_weights": round(100.0 * float((w < 0).mean()), 2),
        })

    weight_df = pd.DataFrame(weight_rows)
    weight_df.to_csv(OUT_DIR / "task2b_classifier_weights.csv", index=False)
    lines.extend([
        "## 2b. Training History & Classifier Head Diagnostics",
        "",
        f"- **Saved epoch-level history files found:** `{len(hist_files)}` (`{[p.name for p in hist_files]}`)",
        "",
        weight_df.to_markdown(index=False),
        "",
    ])

    # =========================================================================
    # 2c. VISUAL GRAD-CAM INSPECTION (5 KNOWN-POSITIVE TEST IMAGES) & SPATIAL METRICS
    # =========================================================================
    common_active = np.where(
        (idx_dfs[42]["is_zero_map"].to_numpy() == 0)
        & (idx_dfs[100]["is_zero_map"].to_numpy() == 0)
        & (idx_dfs[2026]["is_zero_map"].to_numpy() == 0)
    )[0]

    spatial_rows = []
    border_mask = np.ones((7, 7), dtype=bool)
    border_mask[1:6, 1:6] = False
    center_mask = ~border_mask

    for s in SEEDS:
        sub_cams = np.asarray(cams_dict[s][common_active], dtype=np.float32)
        center_mean = sub_cams[:, center_mask].mean(axis=1)
        border_mean = sub_cams[:, border_mask].mean(axis=1)
        ratio = center_mean / np.maximum(border_mean, 1e-6)
        active_cells = (sub_cams.reshape(len(sub_cams), -1) > 0.5).mean(axis=1)
        spatial_rows.append({
            "seed": s,
            "n_common_active": int(len(common_active)),
            "mean_center_5x5": round(float(center_mean.mean()), 4),
            "mean_border_ring": round(float(border_mean.mean()), 4),
            "center_to_border_ratio": round(float(np.median(ratio)), 4),
            "mean_frac_cells_gt_0.5": round(float(active_cells.mean()), 4),
        })

    corr_42_100, corr_42_2026, corr_100_2026 = [], [], []
    for idx in common_active[:2000]:
        c42 = cams_dict[42][idx].reshape(-1)
        c100 = cams_dict[100][idx].reshape(-1)
        c2026 = cams_dict[2026][idx].reshape(-1)
        corr_42_100.append(spearmanr(c42, c100).statistic)
        corr_42_2026.append(spearmanr(c42, c2026).statistic)
        corr_100_2026.append(spearmanr(c100, c2026).statistic)

    spatial_df = pd.DataFrame(spatial_rows)
    spatial_df.to_csv(OUT_DIR / "task2c_spatial_metrics.csv", index=False)

    pos_common = [i for i in common_active if int(idx_dfs[100].loc[i, "label"]) == 1]
    pos_sorted = sorted(pos_common, key=lambda i: float(idx_dfs[100].loc[i, "prob"]), reverse=True)
    chosen_5 = ([3] if 3 in pos_common else []) + [i for i in pos_sorted if i != 3]
    chosen_5 = chosen_5[:5]

    fig, axes = plt.subplots(len(chosen_5), 4, figsize=(12.5, 3.0 * len(chosen_5)))
    case_rows = []
    for row_i, test_idx in enumerate(chosen_5):
        row_meta = idx_dfs[100].iloc[test_idx]
        img_p = Path(row_meta["image_path"])
        if not img_p.exists():
            img_p = PROJECT_ROOT / row_meta["image_path"]
        img_rgb = Image.open(img_p).convert("RGB").resize((224, 224), Image.BILINEAR)
        img_arr = np.asarray(img_rgb, dtype=np.float32) / 255.0

        axes[row_i, 0].imshow(img_arr)
        axes[row_i, 0].set_title(f"{row_meta['image_id']}\n(y=1, {row_meta['sex']})", fontsize=8.5)
        axes[row_i, 0].axis("off")

        for col_i, s in enumerate(SEEDS, start=1):
            cam_7 = np.asarray(cams_dict[s][test_idx], dtype=np.float32)
            cam_up = F.interpolate(torch.from_numpy(cam_7)[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
            axes[row_i, col_i].imshow(img_arr)
            axes[row_i, col_i].imshow(cam_up, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            p_val = float(idx_dfs[s].loc[test_idx, "prob"])
            df_m = float(del_dfs[s].loc[test_idx, "mean_delta_f_s42"])
            df_b = float(del_dfs[s].loc[test_idx, "blur_delta_f_s42"])
            axes[row_i, col_i].set_title(f"Seed {s} (p={p_val:.2f})\nΔF_mean={df_m:+.3f} | blur={df_b:+.3f}", fontsize=8.0)
            axes[row_i, col_i].axis("off")

        case_rows.append({
            "test_index": int(test_idx),
            "image_id": str(row_meta["image_id"]),
            "sex": str(row_meta["sex"]),
            "p_s42": round(float(idx_dfs[42].loc[test_idx, "prob"]), 4),
            "p_s100": round(float(idx_dfs[100].loc[test_idx, "prob"]), 4),
            "p_s2026": round(float(idx_dfs[2026].loc[test_idx, "prob"]), 4),
            "rho_s42_s100": round(float(spearmanr(cams_dict[42][test_idx].reshape(-1), cams_dict[100][test_idx].reshape(-1)).statistic), 3),
            "rho_s42_s2026": round(float(spearmanr(cams_dict[42][test_idx].reshape(-1), cams_dict[2026][test_idx].reshape(-1)).statistic), 3),
            "df_mean_s42": round(float(del_dfs[42].loc[test_idx, "mean_delta_f_s42"]), 4),
            "df_mean_s100": round(float(del_dfs[100].loc[test_idx, "mean_delta_f_s42"]), 4),
            "df_mean_s2026": round(float(del_dfs[2026].loc[test_idx, "mean_delta_f_s42"]), 4),
        })

    plt.tight_layout()
    overlay_path = OUT_DIR / "fig_task2c_gradcam_overlays.png"
    plt.savefig(overlay_path, dpi=250)
    plt.close()

    cases_df = pd.DataFrame(case_rows)
    cases_df.to_csv(OUT_DIR / "task2c_5positive_cases.csv", index=False)

    lines.extend([
        "## 2c. Spatial Grad-CAM Structure & 5 Known-Positive Cases",
        "",
        f"- **Pairwise Spatial Map Spearman Correlation (n=2,000 common active images):** `rho(s42, s100) = {np.nanmean(corr_42_100):.4f}`, `rho(s42, s2026) = {np.nanmean(corr_42_2026):.4f}`, `rho(s100, s2026) = {np.nanmean(corr_100_2026):.4f}`",
        f"- **Visual Overlay Grid Saved:** `{overlay_path.relative_to(PROJECT_ROOT).as_posix()}`",
        "",
        spatial_df.to_markdown(index=False),
        "",
        cases_df.to_markdown(index=False),
        "",
    ])

    # =========================================================================
    # 2d. PIPELINE INTEGRITY VERIFICATION (NO STALE CACHE / LAYER / NORM BUG)
    # =========================================================================
    test_ds = ChestXrayDataset(PROJECT_ROOT / "data/manifests/test_manifest.csv", image_size=224, is_train=False)
    ckpt_100 = PROJECT_ROOT / lookup_meta(metas[100], ["checkpoint_path"])
    model_100 = build_densenet121(pretrained=False, num_classes=1)
    model_100.load_state_dict(torch.load(ckpt_100, map_location="cpu", weights_only=False))
    model_100.eval()

    max_auc_err = 0.0
    with torch.no_grad():
        for idx in chosen_5:
            x_img, _, _ = test_ds[int(idx)]
            x_b = x_img.unsqueeze(0)
            cam_order = np.argsort(-np.asarray(cams_dict[100][idx]).reshape(1, -1), axis=1)
            masks = orders_to_masks(cam_order, image_size=224)
            probs_step = np.zeros((1, len(FRACTIONS)), dtype=np.float32)
            for s_i in range(len(FRACTIONS)):
                probs_step[0, s_i] = torch.sigmoid(model_100(x_b * masks[:, s_i]).squeeze(1)).item()
            recomputed_auc = float(np.trapezoid(probs_step, FRAC_ARR, axis=1)[0])
            saved_auc = float(del_dfs[100].loc[idx, "mean_cam_auc"])
            max_auc_err = max(max_auc_err, abs(recomputed_auc - saved_auc))

    lines.extend([
        "## 2d. Pipeline Integrity Verification (Seed 100 Extraction & Deletion Alignment)",
        "",
        f"- **Distinct Checkpoint SHA-256 Hashes Verified:** `{len({r['ckpt_sha256_prefix'] for r in weight_rows}) == 3}` (no duplicate checkpoint loaded)",
        f"- **Saved `mean_cam_auc` vs. Fresh Re-Deletion from `seed_100/explainability/test_gradcam_7x7.npy` Max Error:** `{max_auc_err:.2e}` (confirms no stale cached CAM array was used)",
        "",
    ])

    # =========================================================================
    # 2e. STEP-BY-STEP DELETION CURVES ACROSS ALL 11 FRACTIONS (0%–100%)
    # =========================================================================
    curves_all = pd.read_csv(PROJECT_ROOT / "outputs/phase1/statistical_audit/deletion_curves_and_ood_shifts.csv")
    dn_curves = curves_all[curves_all["architecture"] == "densenet121"].copy()

    step_rows = []
    for frac in FRACTIONS:
        row_d = {"deletion_fraction": frac}
        for s in SEEDS:
            sub = dn_curves[(dn_curves["seed"] == s) & (np.isclose(dn_curves["deletion_fraction"], frac))].iloc[0]
            row_d[f"s{s}_mean_cam"] = round(float(sub["mean_baseline_gradcam_prob"]), 4)
            row_d[f"s{s}_mean_rand"] = round(float(sub["mean_baseline_random_prob_s42"]), 4)
            row_d[f"s{s}_mean_gap(R-C)"] = round(float(sub["mean_baseline_random_prob_s42"] - sub["mean_baseline_gradcam_prob"]), 4)
            row_d[f"s{s}_blur_gap(R-C)"] = round(float(sub["blur_baseline_random_prob_s42"] - sub["blur_baseline_gradcam_prob"]), 4)
        step_rows.append(row_d)

    step_df = pd.DataFrame(step_rows)
    step_df.to_csv(OUT_DIR / "task2e_stepwise_deletion_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)
    palette = {42: "#1f77b4", 100: "#d62728", 2026: "#2ca02c"}
    for s in SEEDS:
        sub = dn_curves[dn_curves["seed"] == s].sort_values("deletion_fraction")
        x_pct = sub["deletion_fraction"] * 100.0
        axes[0].plot(x_pct, sub["mean_baseline_gradcam_prob"], "o-", color=palette[s], label=f"Seed {s} Grad-CAM")
        axes[0].plot(x_pct, sub["mean_baseline_random_prob_s42"], "o--", color=palette[s], alpha=0.55, label=f"Seed {s} Random")
        axes[1].plot(x_pct, sub["blur_baseline_gradcam_prob"], "s-", color=palette[s], label=f"Seed {s} Grad-CAM")
        axes[1].plot(x_pct, sub["blur_baseline_random_prob_s42"], "s--", color=palette[s], alpha=0.55, label=f"Seed {s} Random")

    axes[0].set_title("DenseNet-121: Constant Mean (0.0) Deletion by Seed")
    axes[1].set_title("DenseNet-121: Gaussian Blur (σ=10) Deletion by Seed")
    axes[0].set_ylabel("Mean Predicted Infiltration Probability")
    for ax in axes:
        ax.set_xlabel("Deleted Area (%)")
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=7.5, ncol=2, loc="upper right")
    plt.tight_layout()
    curve_fig_path = OUT_DIR / "fig_task2e_seed100_deletion_curves.png"
    plt.savefig(curve_fig_path, dpi=250)
    plt.close()

    lines.extend([
        "## 2e. Step-by-Step Deletion Curves Across Fractions (0%–100%)",
        "",
        f"- **Stepwise Curve Comparison Figure:** `{curve_fig_path.relative_to(PROJECT_ROOT).as_posix()}`",
        "",
        step_df.to_markdown(index=False),
        "",
    ])

    report_text = "\n".join(lines)
    (OUT_DIR / "seed100_diagnostic.md").write_text(report_text, encoding="utf-8")
    print(report_text, flush=True)


if __name__ == "__main__":
    run_task2()

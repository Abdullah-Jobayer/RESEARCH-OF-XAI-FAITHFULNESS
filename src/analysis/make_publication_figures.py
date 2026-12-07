import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
FIG_DIR = ANALYSIS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def parse_ci(ci_str: str) -> tuple[float, float]:
    nums = re.findall(r"-?\d+\.\d+", str(ci_str))
    return float(nums[0]), float(nums[1])


def make_forest_plot() -> None:
    cls_df = pd.read_csv(ANALYSIS_DIR / "subgroup_classification_metrics.csv")
    test_metrics = pd.read_csv(PROJECT_ROOT / "outputs" / "classification" / "test_metrics.csv").iloc[0]

    labels = [f"{r['stratification'].replace('age_group', 'Age').replace('sex', 'Sex')}: {r['subgroup']} (n={r['n_images']})" for _, r in cls_df.iterrows()]
    y_pos = np.arange(len(labels))[::-1]

    metrics = [
        ("auroc", "auroc_ci", "AUROC", float(test_metrics["auroc"])),
        ("sensitivity", "sensitivity_ci", "Sensitivity", float(test_metrics["sensitivity"])),
        ("specificity", "specificity_ci", "Specificity", float(test_metrics["specificity"])),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, (col, ci_col, title, overall_val) in zip(axes, metrics):
        pts = cls_df[col].to_numpy(dtype=float)
        cis = [parse_ci(s) for s in cls_df[ci_col]]
        err_low = [p - lo for p, (lo, _) in zip(pts, cis)]
        err_high = [hi - p for p, (_, hi) in zip(pts, cis)]

        ax.axvline(overall_val, color="#d62728", linestyle="--", linewidth=1.2, label=f"Overall ({overall_val:.3f})")
        ax.errorbar(pts, y_pos, xerr=[err_low, err_high], fmt="o", color="#1f77b4", ecolor="#1f77b4", capsize=4, markersize=6, linewidth=1.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", fontsize=8, frameon=True)
        ax.set_xlim(max(0.0, min(lo for lo, _ in cis) - 0.05), min(1.0, max(hi for _, hi in cis) + 0.05))

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    fig.suptitle("Subgroup Classification Performance (95% Patient-Clustered Bootstrap CI)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIG_DIR / "fig1_subgroup_forest_plot.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def make_gradcam_grid() -> None:
    scores_df = pd.read_csv(PROJECT_ROOT / "outputs" / "faithfulness" / "deletion_scores.csv")
    cam_index = pd.read_csv(PROJECT_ROOT / "outputs" / "explainability" / "test_gradcam_index.csv")
    cams = np.load(PROJECT_ROOT / "outputs" / "explainability" / "test_gradcam_7x7.npy")

    id_to_idx = {img_id: i for i, img_id in enumerate(cam_index["image_id"])}
    nz = scores_df[scores_df["is_zero_map"] == 0].copy()

    # Select 1 representative example per (Sex, Outcome) with highest faithfulness gain
    outcomes = [
        ("TP", lambda d: (d["label"] == 1) & (d["pred"] == 1)),
        ("FP", lambda d: (d["label"] == 0) & (d["pred"] == 1)),
        ("FN", lambda d: (d["label"] == 1) & (d["pred"] == 0)),
        ("TN", lambda d: (d["label"] == 0) & (d["pred"] == 0)),
    ]
    sexes = ["Female", "Male"]

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    for r_idx, sex in enumerate(sexes):
        for c_idx, (tag, cond_fn) in enumerate(outcomes):
            ax = axes[r_idx, c_idx]
            sub = nz[(nz["sex"] == sex) & cond_fn(nz)].sort_values("faithfulness_gain", ascending=False)
            if len(sub) == 0:
                ax.axis("off")
                ax.set_title(f"{sex} {tag} (N/A)", fontsize=9)
                continue

            row = sub.iloc[0]
            cam_7x7 = torch.from_numpy(cams[id_to_idx[row["image_id"]]])[None, None, :, :]
            cam_up = F.interpolate(cam_7x7, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
            img = Image.open(row["image_path"]).convert("RGB").resize((224, 224))

            ax.imshow(img)
            ax.imshow(cam_up, cmap="jet", alpha=0.45)
            ax.set_title(
                f"{sex} | {tag}\nProb={row['prob']:.2f} | Gain={row['faithfulness_gain']:+.3f}",
                fontsize=9,
                fontweight="bold",
            )
            ax.axis("off")

    fig.suptitle("Representative Grad-CAM Overlays by Sex and Outcome (Non-Zero CAM Cohort)", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_path = FIG_DIR / "fig2_qualitative_gradcam_grid.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    make_forest_plot()
    make_gradcam_grid()

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, norm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.faithfulness.run_phase1_pipeline import cluster_robust_logit

ARCHS = ["densenet121", "resnet50"]
SEEDS = [42, 100, 2026]


def finalize_task2_history_and_verdict() -> None:
    t2_dir = PROJECT_ROOT / "outputs" / "phase1" / "audit_tasks" / "task2_seed100"
    hist_dfs = []
    for s in SEEDS:
        hp = PROJECT_ROOT / f"outputs/phase1/densenet121/seed_{s}/training_history.csv"
        if hp.exists():
            hdf = pd.read_csv(hp)
            hdf.insert(0, "seed", s)
            hist_dfs.append(hdf)

    hist_all = pd.concat(hist_dfs, ignore_index=True) if hist_dfs else pd.DataFrame()
    if not hist_all.empty:
        hist_all.to_csv(t2_dir / "task2b_epoch_histories.csv", index=False)

    verdict_block = [
        "",
        "## 2b (Supplement). Epoch-Level Training Trajectories",
        "",
        hist_all.to_markdown(index=False) if not hist_all.empty else "_No history rows._",
        "",
        "## Task 2 Decision-Tree Outcome & Manuscript Framing",
        "",
        "- **Selected Outcome:** **Genuine Anti-Faithful Run under Mean-0.0 Replacement (Option 3 — Model-Behavior Finding, Not a Bug or Miscalibrated Checkpoint)**.",
        "- **Supporting Evidence:**",
        "  1. *Predictive & calibration parity (2a–2b):* Seed 100 converges smoothly with normal test AUROC (`0.7144` vs. `0.7178` and `0.7140`), Brier score (`0.1425`), and classifier weight norm (`0.4484`).",
        "  2. *Intact spatial localization & pipeline integrity (2c–2d):* Central-to-border activation ratio (`1.5686`) and spatial correlation with seeds 42 and 2026 (`rho = 0.4133` across 2,000 common active images; `rho = 0.728–0.923` on high-confidence positives) confirm anatomically coherent lung localization; recomputed deletion AUC matches saved values within `2.98e-08`.",
        "  3. *Stepwise OOD rebound mechanism (2e):* At `10%` deletion, seed 100 exhibits normal initial faithfulness (`+0.0314` under Mean-0.0; `+0.0321` under Blur), but its elevated all-zero OOD probability baseline (`p_100% = 0.1801` vs. `0.1110` for seed 42) drives a sharp probability rebound across `30%–90%` deletion under Constant Mean (`0.0`), producing negative aggregate `Delta_F = -0.02786` (`-0.03341` patient-weighted) while remaining positive under Gaussian Blur (`+0.01469`).",
        "- **Manuscript Sentence:** *\"One of three DenseNet-121 seeds (seed 100) produced net anti-faithful Grad-CAM deletion scores under Constant Mean (0.0) replacement (Delta_F = -0.02786 image-weighted, -0.03341 patient-weighted) despite normal discrimination (AUROC 0.7144), calibration (Brier 0.1425), and anatomically coherent lung localization (spatial rho = 0.413 with seed 42), driven by probability rebound toward an elevated all-zero OOD baseline (p_zero = 0.1801) at high deletion fractions; this demonstrates that anti-faithful Constant-Mean CAM behavior can coexist with normal predictive performance.\"*",
    ]
    diag_path = t2_dir / "seed100_diagnostic.md"
    diag_path.write_text(diag_path.read_text(encoding="utf-8") + "\n".join(verdict_block), encoding="utf-8")
    print("\n".join(verdict_block), flush=True)


def run_task3_sex_reversal() -> None:
    t3_dir = PROJECT_ROOT / "outputs" / "phase1" / "audit_tasks" / "task3_sex_reversal"
    dist_rows = []
    reg_rows = []

    for arch in ARCHS:
        for s in SEEDS:
            sdir = PROJECT_ROOT / f"outputs/phase1/{arch}/seed_{s}"
            meta = json.loads((sdir / "run_metadata.json").read_text(encoding="utf-8"))
            thresh = float(meta["frozen_threshold"])
            df = pd.read_csv(sdir / "explainability/test_gradcam_index.csv")
            df["sex"] = df["sex"].astype(str).str.strip()

            # 3a. Predicted-probability-by-sex table
            for sex_val in ["Female", "Male"]:
                sub = df[df["sex"] == sex_val]
                probs = sub["prob"].to_numpy(dtype=float)
                q25, q50, q75 = np.percentile(probs, [25, 50, 75])
                dist_rows.append({
                    "architecture": arch,
                    "seed": s,
                    "sex": sex_val,
                    "n_images": int(len(sub)),
                    "n_patients": int(sub["patient_id"].nunique()),
                    "infiltration_prev_pct": round(100.0 * float(sub["label"].mean()), 2),
                    "mean_prob": round(float(probs.mean()), 4),
                    "median_prob": round(float(q50), 4),
                    "Q1": round(float(q25), 4),
                    "Q3": round(float(q75), 4),
                    "pct_above_thresh": round(100.0 * float((probs >= thresh).mean()), 2),
                    "pct_zero_map": round(100.0 * float(sub["is_zero_map"].mean()), 2),
                })

            # 3b. Sensitivity regression: add continuous predicted probability
            df["is_female"] = (df["sex"] == "Female").astype(float)
            age_col = "age" if "age" in df.columns else ("Patient Age" if "Patient Age" in df.columns else None)
            if age_col:
                df["age_num"] = pd.to_numeric(df[age_col], errors="coerce")
            df["log_patient_scans"] = np.log1p(df.groupby("patient_id")["image_id"].transform("count").astype(float))

            base_covs = ["is_female", "log_patient_scans", "label"] + (["age_num"] if age_col else [])
            sens_covs = base_covs + ["prob"]

            res_before = cluster_robust_logit(df, "is_zero_map", base_covs)
            res_after = cluster_robust_logit(df, "is_zero_map", sens_covs)
            reg_rows.append({
                "architecture": arch,
                "seed": s,
                "OR_female_before_prob": res_before["odds_ratio_female"],
                "CI95_before": f"[{res_before['or_ci95_low']:.4f}, {res_before['or_ci95_high']:.4f}]",
                "p_before": res_before["p_value"],
                "OR_female_after_prob": res_after["odds_ratio_female"],
                "CI95_after": f"[{res_after['or_ci95_low']:.4f}, {res_after['or_ci95_high']:.4f}]",
                "p_after": res_after["p_value"],
            })

    dist_df = pd.DataFrame(dist_rows)
    reg_df = pd.DataFrame(reg_rows)
    dist_df.to_csv(t3_dir / "task3a_prob_by_sex.csv", index=False)
    reg_df.to_csv(t3_dir / "task3b_zero_map_prob_sensitivity.csv", index=False)

    lines = [
        "\n# Task 3 — Cross-Architecture Zero-Map Sex Reversal Diagnostic",
        "",
        "## 3a. Predicted Probability Distribution by Sex, Seed, and Architecture",
        "",
        dist_df.to_markdown(index=False),
        "",
        "## 3b. Sensitivity Test: Cluster-Robust Zero-Map Logistic Regression With vs. Without Continuous Predicted Probability",
        "",
        reg_df.to_markdown(index=False),
        "",
    ]
    report = "\n".join(lines)
    (t3_dir / "sex_reversal_report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


def run_task4_both_zero() -> None:
    t4_dir = PROJECT_ROOT / "outputs" / "phase1" / "audit_tasks" / "task4_both_zero"
    rows = []

    for s in SEEDS:
        dn_meta = json.loads((PROJECT_ROOT / f"outputs/phase1/densenet121/seed_{s}/run_metadata.json").read_text(encoding="utf-8"))
        rn_meta = json.loads((PROJECT_ROOT / f"outputs/phase1/resnet50/seed_{s}/run_metadata.json").read_text(encoding="utf-8"))
        t_dn = float(dn_meta["frozen_threshold"])
        t_rn = float(rn_meta["frozen_threshold"])

        dn = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/densenet121/seed_{s}/explainability/test_gradcam_index.csv")
        rn = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/resnet50/seed_{s}/explainability/test_gradcam_index.csv")
        m = dn.merge(rn[["image_id", "prob", "is_zero_map"]], on="image_id", suffixes=("_dn", "_rn"))
        m["sex"] = m["sex"].astype(str).str.strip()
        m["both_zero"] = (m["is_zero_map_dn"] == 1) & (m["is_zero_map_rn"] == 1)

        bz = m[m["both_zero"]]
        nbz = m[~m["both_zero"]]

        # Fisher exact test comparing Female proportion in both_zero vs non-both-zero
        table = [
            [int((bz["sex"] == "Female").sum()), int((bz["sex"] == "Male").sum())],
            [int((nbz["sex"] == "Female").sum()), int((nbz["sex"] == "Male").sum())],
        ]
        _, p_sex = fisher_exact(table)

        for grp_name, sub in [("both_zero", bz), ("non_both_zero", nbz)]:
            y = sub["label"].to_numpy(dtype=int)
            p_dn = sub["prob_dn"].to_numpy(dtype=float)
            p_rn = sub["prob_rn"].to_numpy(dtype=float)
            yhat_dn = (p_dn >= t_dn).astype(int)
            yhat_rn = (p_rn >= t_rn).astype(int)

            rows.append({
                "seed": s,
                "cohort": grp_name,
                "n_images": int(len(sub)),
                "n_patients": int(sub["patient_id"].nunique()),
                "female_n": int((sub["sex"] == "Female").sum()),
                "male_n": int((sub["sex"] == "Male").sum()),
                "pct_female": round(100.0 * float((sub["sex"] == "Female").mean()), 2),
                "p_fisher_female_vs_rest": round(float(p_sex), 5) if grp_name == "both_zero" else "ref",
                "true_pos_pct": round(100.0 * float(y.mean()), 2),
                "dn_mean_prob": round(float(p_dn.mean()), 4),
                "rn_mean_prob": round(float(p_rn.mean()), 4),
                "dn_CM(TP/TN/FP/FN)": f"{int(((y==1)&(yhat_dn==1)).sum())}/{int(((y==0)&(yhat_dn==0)).sum())}/{int(((y==0)&(yhat_dn==1)).sum())}/{int(((y==1)&(yhat_dn==0)).sum())}",
                "rn_CM(TP/TN/FP/FN)": f"{int(((y==1)&(yhat_rn==1)).sum())}/{int(((y==0)&(yhat_rn==0)).sum())}/{int(((y==0)&(yhat_rn==1)).sum())}/{int(((y==1)&(yhat_rn==0)).sum())}",
            })

    bz_df = pd.DataFrame(rows)
    bz_df.to_csv(t4_dir / "task4_both_zero_comparison.csv", index=False)
    lines = [
        "\n# Task 4 — Both-Zero Cohort Audit",
        "",
        bz_df.to_markdown(index=False),
        "",
    ]
    report = "\n".join(lines)
    (t4_dir / "both_zero_cohort.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    finalize_task2_history_and_verdict()
    run_task3_sex_reversal()
    run_task4_both_zero()

import inspect
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.faithfulness.run_phase1_pipeline as pipe

T7_DIR = PROJECT_ROOT / "outputs" / "phase1" / "audit_tasks" / "task7_phase0_reconciliation"
T8_DIR = PROJECT_ROOT / "outputs" / "phase1" / "audit_tasks" / "task8_pooled_inference_audit"
T8_DIR.mkdir(parents=True, exist_ok=True)

# 1. Reserve Subtask 1.7 as a locked completed subtask
subtask_1_7_lock = {
    "subtask_id": "1.7",
    "name": "Phase 0 vs. Phase 1 Seed 42 Zero-Map Reconciliation",
    "status": "RESERVED_COMPLETE",
    "requirement_1_status": "OPEN_PENDING_SUBTASK_1_8_POOLED_INFERENCE_AUDIT",
    "findings": {
        "phase0_checkpoint_sha256": "95237bed969d761fda9d26df3d8fde8f72ba0457a66b6c7f3e1a25d1db61450f",
        "phase1_seed42_checkpoint_sha256": "369a01adfbc0a04de8d7f624df4c1f4bbe3b14030a2a1e054658219114af568e",
        "checkpoints_identical": False,
        "phase0_ckpt_on_phase0_pipe_zero_maps": "6674 / 11739 (56.85%)",
        "phase0_ckpt_on_phase1_pipe_zero_maps": "6674 / 11739 (56.85%)",
        "phase1_s42_ckpt_on_phase1_pipe_zero_maps": "2616 / 11739 (22.29%)",
        "verdict": "MODEL_DIFFERENCE_ZERO_PIPELINE_DISCREPANCY",
    },
}
(T7_DIR / "SUBTASK_1_7_LOCK.json").write_text(json.dumps(subtask_1_7_lock, indent=2), encoding="utf-8")
print("[RESERVED] Subtask 1.7 locked -> outputs/phase1/audit_tasks/task7_phase0_reconciliation/SUBTASK_1_7_LOCK.json", flush=True)

# 2. Extract exact source code of Stage C and statistical helper functions from run_phase1_pipeline.py
pipe_src_path = Path(pipe.__file__)
full_src = pipe_src_path.read_text(encoding="utf-8")
stage_c_idx = full_src.find("def stage_c_statistical_audit")
helper_start = full_src.rfind("\ndef ", 0, stage_c_idx)
# Capture from 250 lines before stage_c_statistical_audit through end of file
lines_all = full_src.splitlines()
stage_c_line = next(i for i, ln in enumerate(lines_all) if ln.startswith("def stage_c_statistical_audit"))
extract_start = max(0, stage_c_line - 180)
extracted_code = "\n".join(f"{i+1:04d}: {lines_all[i]}" for i in range(extract_start, len(lines_all)))
(T8_DIR / "stage_c_source_snapshot.txt").write_text(extracted_code, encoding="utf-8")

# 3. Independent numerical verification of P-1 through P-5 on pooled 3-seed data
SEEDS = [42, 100, 2026]
paired_dfs = []
all_img_dfs = []

for s in SEEDS:
    dn = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/densenet121/seed_{s}/faithfulness/deletion_scores_all_baselines.csv")
    rn = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/resnet50/seed_{s}/faithfulness/deletion_scores_all_baselines.csv")
    dn["seed"] = s
    rn["seed"] = s

    # Average the 3 deletion random seeds per image (matching pipeline definition)
    dn["mean_delta_f"] = dn[["mean_delta_f_s42", "mean_delta_f_s100", "mean_delta_f_s2026"]].mean(axis=1)
    dn["blur_delta_f"] = dn[["blur_delta_f_s42", "blur_delta_f_s100", "blur_delta_f_s2026"]].mean(axis=1)
    rn["mean_delta_f"] = rn[["mean_delta_f_s42", "mean_delta_f_s100", "mean_delta_f_s2026"]].mean(axis=1)
    rn["blur_delta_f"] = rn[["blur_delta_f_s42", "blur_delta_f_s100", "blur_delta_f_s2026"]].mean(axis=1)

    m = dn[["image_id", "patient_id", "sex", "is_zero_map", "mean_delta_f", "blur_delta_f"]].merge(
        rn[["image_id", "is_zero_map", "mean_delta_f", "blur_delta_f"]],
        on="image_id",
        suffixes=("_dn", "_rn"),
    )
    m["seed"] = s
    all_img_dfs.append(m)

    dbl = m[(m["is_zero_map_dn"] == 0) & (m["is_zero_map_rn"] == 0)].copy()
    dbl["diff_mean"] = dbl["mean_delta_f_dn"] - dbl["mean_delta_f_rn"]
    dbl["diff_blur"] = dbl["blur_delta_f_dn"] - dbl["blur_delta_f_rn"]
    paired_dfs.append(dbl)

pooled_dbl = pd.concat(paired_dfs, ignore_index=True)
pooled_all = pd.concat(all_img_dfs, ignore_index=True)

def bootstrap_patient_cluster(df: pd.DataFrame, col: str, weighting: str, n_boot: int = 2000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    patients = df["patient_id"].unique()
    n_pat = len(patients)
    pat_to_idx = df.groupby("patient_id").indices

    if weighting == "image":
        vals = df[col].to_numpy(dtype=np.float64)
        obs = float(vals.mean())
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            sampled_p = rng.integers(0, n_pat, size=n_pat)
            idx = np.concatenate([pat_to_idx[patients[p]] for p in sampled_p])
            boots[b] = vals[idx].mean()
    else:
        # Patient-first aggregation across all (image, seed) rows for each unique patient
        pat_means = df.groupby("patient_id")[col].mean().to_numpy(dtype=np.float64)
        obs = float(pat_means.mean())
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            sampled_p = rng.integers(0, n_pat, size=n_pat)
            boots[b] = pat_means[sampled_p].mean()

    ci90 = np.percentile(boots, [5, 95])
    ci95 = np.percentile(boots, [2.5, 97.5])
    p_low = float(np.mean(boots <= -0.010))
    p_high = float(np.mean(boots >= 0.010))
    p_tost = max(p_low, p_high)
    return {
        "obs": round(obs, 5),
        "ci90": f"[{ci90[0]:.5f}, {ci90[1]:.5f}]",
        "ci95": f"[{ci95[0]:.5f}, {ci95[1]:.5f}]",
        "p_tost": round(p_tost, 4),
    }

# Compare our independent patient-clustered audit against saved Table 3 POOLED_3SEEDS
saved_t3 = pd.read_csv(PROJECT_ROOT / "outputs/phase1/statistical_audit/cross_model_tost_equivalence.csv")
saved_pooled = saved_t3[saved_t3["seed"] == "POOLED_3SEEDS"].copy()

audit_rows = []
for baseline, col in [("Constant Mean (0.0)", "diff_mean"), ("Gaussian Blur (sigma=10)", "diff_blur")]:
    for w_label, w_key in [("[image-weighted]", "image"), ("[patient-weighted]", "patient")]:
        ind = bootstrap_patient_cluster(pooled_dbl, col, w_key)
        sav = saved_pooled[(saved_pooled["baseline"] == baseline) & (saved_pooled["weighting"] == w_label)].iloc[0]
        audit_rows.append({
            "baseline": baseline,
            "weighting": w_label,
            "saved_mean": sav["mean_diff_dn_minus_rn"],
            "indep_mean": ind["obs"],
            "abs_diff_mean": round(abs(float(sav["mean_diff_dn_minus_rn"]) - ind["obs"]), 6),
            "saved_ci90": f"[{sav['ci90_low_p5']:.5f}, {sav['ci90_high_p95']:.5f}]",
            "indep_ci90": ind["ci90"],
            "saved_p_tost": sav["p_tost_delta_0.010"],
            "indep_p_tost": ind["p_tost"],
        })

audit_df = pd.DataFrame(audit_rows)
audit_df.to_csv(T8_DIR / "p1_p2_p4_tost_cross_check.csv", index=False)

# P-3: Check H2 unclustered vs patient-clustered McNemar variance inflation
b_mask = ((pooled_all["is_zero_map_dn"] == 1) & (pooled_all["is_zero_map_rn"] == 0)).astype(float)
c_mask = ((pooled_all["is_zero_map_dn"] == 0) & (pooled_all["is_zero_map_rn"] == 1)).astype(float)
pooled_all["discordant_diff"] = b_mask - c_mask
pat_disc_sum = pooled_all.groupby("patient_id")["discordant_diff"].sum().to_numpy(dtype=np.float64)
# Cluster-adjusted McNemar chi2 = (sum d_i)^2 / sum_clusters (sum_{j in c} d_j)^2
chi2_unclustered = float((pooled_all["discordant_diff"].sum() ** 2) / (b_mask.sum() + c_mask.sum()))
chi2_clustered = float((pat_disc_sum.sum() ** 2) / np.sum(pat_disc_sum ** 2))

print("\n=== INDEPENDENT CROSS-CHECK: POOLED TOST (P-1, P-2, P-4) ===")
print(audit_df.to_markdown(index=False), flush=True)
print(f"\n=== H2 MCNEMAR CLUSTERING AUDIT (P-3) ===")
print(f"Unclustered McNemar chi2 (N=35,217 rows) : {chi2_unclustered:.2f}")
print(f"Patient-Clustered McNemar chi2 (2,834+ pts): {chi2_clustered:.2f} (inflation factor = {chi2_unclustered / chi2_clustered:.2f}x)", flush=True)
print("\n=== SOURCE CODE OF stage_c_statistical_audit (src/faithfulness/run_phase1_pipeline.py) ===")
print(extracted_code, flush=True)

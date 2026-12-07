import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.demographic_faithfulness_audit import patient_diff_bootstrap


def cluster_robust_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    cluster_col: str,
    target_var: str = "is_female",
) -> dict:
    """Liang-Zeger cluster-robust OLS regression clustered by patient_id."""
    sub = df[[y_col, cluster_col] + x_cols].dropna().copy()
    y = sub[y_col].to_numpy(dtype=np.float64)
    X_raw = sub[x_cols].to_numpy(dtype=np.float64)
    X = np.column_stack([np.ones(len(sub)), X_raw])
    col_names = ["intercept"] + x_cols

    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta

    _, inv = np.unique(sub[cluster_col].to_numpy(), return_inverse=True)
    g = int(inv.max()) + 1

    # Vectorized cluster score matrix U of shape (G, k)
    U = np.zeros((g, k), dtype=np.float64)
    for j in range(k):
        U[:, j] = np.bincount(inv, weights=X[:, j] * resid, minlength=g)

    meat = U.T @ U
    dfc = (g / (g - 1)) * ((n - 1) / (n - k))
    cov = dfc * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.diag(cov))

    idx = col_names.index(target_var)
    est = float(beta[idx])
    err = float(se[idx])
    t_stat = est / err if err > 0 else 0.0
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=g - 1))
    crit = float(student_t.ppf(0.975, df=g - 1))

    return {
        "n_images": int(n),
        "n_patients": int(g),
        "adj_D_F_female": round(est, 5),
        "cluster_se": round(err, 5),
        "ci_95_low": round(est - crit * err, 5),
        "ci_95_high": round(est + crit * err, 5),
        "p_value": round(p_val, 4),
    }


def run_robustness_and_sensitivity(n_boot: int = 2000, seed: int = 42) -> None:
    faith_dir = PROJECT_ROOT / "outputs" / "faithfulness"
    out_dir = PROJECT_ROOT / "outputs" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_df = pd.read_csv(faith_dir / "deletion_scores.csv")
    val_df = pd.read_csv(faith_dir / "validation_perturbation_scores.csv")

    patient_col = "patient_id" if "patient_id" in all_df.columns else "Patient ID"
    sex_col = "sex" if "sex" in all_df.columns else "Patient Gender"
    age_col = "age" if "age" in all_df.columns else ("Patient Age" if "Patient Age" in all_df.columns else None)

    for d in (all_df, val_df):
        d[sex_col] = d[sex_col].astype(str).str.strip()
        d["is_female"] = (d[sex_col] == "Female").astype(float)
        if age_col is not None:
            d["age_num"] = pd.to_numeric(d[age_col], errors="coerce")
        pat_counts = d.groupby(patient_col)["image_id"].transform("count")
        d["log_patient_scans"] = np.log1p(pat_counts.astype(float))

    # --- STAGE 8: CONFOUNDER INVESTIGATION ---
    conf_rows = []
    for outcome_name, y_col in [("Mean_Baseline_Delta_F", "faithfulness_gain"), ("Blur_Baseline_Delta_F", "blur_delta_f_s42")]:
        # Model 1: Unadjusted
        m1 = cluster_robust_ols(val_df, y_col, ["is_female"], patient_col)
        conf_rows.append({"outcome": outcome_name, "model": "1_Unadjusted", **m1})

        # Model 2: + Age & Scan Frequency
        cov2 = ["is_female", "log_patient_scans"] + (["age_num"] if age_col else [])
        m2 = cluster_robust_ols(val_df, y_col, cov2, patient_col)
        conf_rows.append({"outcome": outcome_name, "model": "2_Plus_Age_ScanFreq", **m2})

        # Model 3: + Disease Label & Baseline Predicted Probability (full confounder adjustment)
        cov3 = cov2 + ["label", "prob"]
        m3 = cluster_robust_ols(val_df, y_col, cov3, patient_col)
        conf_rows.append({"outcome": outcome_name, "model": "3_Full_Confounder_Adj", **m3})

    # Stratified confounder checks (True Label & Confidence Tertiles) on Non-Zero CAM
    val_df["prob_tertile"] = pd.qcut(val_df["prob"], q=3, labels=["Low_Prob", "Mid_Prob", "High_Prob"])
    strat_rows = []
    for stratum_name, mask in [
        ("True_Positive_Label (y=1)", val_df["label"] == 1),
        ("True_Negative_Label (y=0)", val_df["label"] == 0),
        ("Low_Confidence_Tertile", val_df["prob_tertile"] == "Low_Prob"),
        ("Mid_Confidence_Tertile", val_df["prob_tertile"] == "Mid_Prob"),
        ("High_Confidence_Tertile", val_df["prob_tertile"] == "High_Prob"),
    ]:
        sub = val_df[mask]
        for pert, col in [("mean_0.0", "faithfulness_gain"), ("gaussian_blur", "blur_delta_f_s42")]:
            res = patient_diff_bootstrap(sub, patient_col, sex_col, col, weighting="image", n_boot=n_boot, seed=seed)
            strat_rows.append({
                "stratum": stratum_name,
                "perturbation": pert,
                "n_img_f": res["n_img_female"],
                "n_img_m": res["n_img_male"],
                "D_F": res["D_F_female_minus_male"],
                "ci_95": f"[{res['D_F_ci_low']:.5f}, {res['D_F_ci_high']:.5f}]",
                "p_value": res["p_value"],
            })

    conf_df = pd.DataFrame(conf_rows)
    strat_df = pd.DataFrame(strat_rows)
    conf_df.to_csv(out_dir / "stage8_confounder_regression.csv", index=False)
    strat_df.to_csv(out_dir / "stage8_confounder_stratified.csv", index=False)

    # --- STAGE 9: METHODOLOGICAL SENSITIVITY ANALYSIS ---
    val_df["mean_delta_f_3seed"] = val_df[["mean_delta_f_s42", "mean_delta_f_s100", "mean_delta_f_s2026"]].mean(axis=1)
    val_df["blur_delta_f_3seed"] = val_df[["blur_delta_f_s42", "blur_delta_f_s100", "blur_delta_f_s2026"]].mean(axis=1)

    all_imputed = all_df.copy()
    all_imputed["delta_f_zero_imputed"] = np.where(all_imputed["is_zero_map"] == 1, 0.0, all_imputed["faithfulness_gain"])

    sens_specs = [
        ("Primary: Non-Zero CAM | Mean (0.0) | Image-weighted | Seed 42", val_df, "faithfulness_gain", "image"),
        ("Alt 1 (Perturbation): Non-Zero CAM | Gaussian Blur | Image-weighted | Seed 42", val_df, "blur_delta_f_s42", "image"),
        ("Alt 2 (Unit): Non-Zero CAM | Mean (0.0) | Patient-equal-weighted", val_df, "faithfulness_gain", "patient"),
        ("Alt 3 (Unit + Blur): Non-Zero CAM | Gaussian Blur | Patient-equal-weighted", val_df, "blur_delta_f_s42", "patient"),
        ("Alt 4 (Multi-Seed): Non-Zero CAM | Mean (0.0) | 3-Seed Avg (42,100,2026)", val_df, "mean_delta_f_3seed", "image"),
        ("Alt 5 (Multi-Seed Blur): Non-Zero CAM | Blur | 3-Seed Avg (42,100,2026)", val_df, "blur_delta_f_3seed", "image"),
        ("Alt 6 (Zero-Map Neutral Tie): All Test (N=11,739) | Zero-CAM Imputed=0", all_imputed, "delta_f_zero_imputed", "image"),
        ("Alt 7 (Zero-Map Raw Raster): All Test (N=11,739) | Unadjusted", all_df, "faithfulness_gain", "image"),
    ]

    sens_rows = []
    for label, sdf, col, w in sens_specs:
        res = patient_diff_bootstrap(sdf, patient_col, sex_col, col, weighting=w, n_boot=n_boot, seed=seed)
        sens_rows.append({
            "methodological_choice": label,
            "F_bar_female": res["F_bar_female"],
            "F_bar_male": res["F_bar_male"],
            "D_F": res["D_F_female_minus_male"],
            "ci_95": f"[{res['D_F_ci_low']:.5f}, {res['D_F_ci_high']:.5f}]",
            "p_value": res["p_value"],
            "null_parity_holds": bool(res["p_value"] >= 0.05),
        })

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_dir / "stage9_methodological_sensitivity.csv", index=False)

    print("\n=== STAGE 8A: CONFOUNDER-ADJUSTED REGRESSION (CLUSTER-ROBUST BY PATIENT) ===")
    print(conf_df.to_string(index=False))
    print("\n=== STAGE 8B: STRATIFIED CONFOUNDER AUDIT (LABEL & CONFIDENCE TERTILES) ===")
    print(strat_df.to_string(index=False))
    print("\n=== STAGE 9: METHODOLOGICAL SENSITIVITY MATRIX ===")
    print(sens_df.to_string(index=False))
    print(f"\nSaved Stages 8-9 reports to: {out_dir}")


if __name__ == "__main__":
    run_robustness_and_sensitivity()

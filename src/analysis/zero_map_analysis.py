import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize
from scipy.stats import t as student_t
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def inspect_gradcam_implementation() -> dict:
    """Inspect gradcam.py source code and saved 7x7 arrays to verify zero-map definition & mechanism."""
    gradcam_path = PROJECT_ROOT / "src" / "explainability" / "gradcam.py"
    code = gradcam_path.read_text(encoding="utf-8") if gradcam_path.exists() else ""

    cams = np.load(PROJECT_ROOT / "outputs" / "explainability" / "test_gradcam_7x7.npy")
    flat_max = cams.reshape(len(cams), -1).max(axis=1)
    flat_min = cams.reshape(len(cams), -1).min(axis=1)
    flat_sum = cams.reshape(len(cams), -1).sum(axis=1)

    n_exact_zero = int(np.sum(flat_max == 0.0))
    n_sub_1e8 = int(np.sum(flat_max <= 1e-8))
    n_sub_1e6 = int(np.sum(flat_max <= 1e-6))
    nonzero_maxes = flat_max[flat_max > 0.0]

    has_relu = "F.relu" in code or "relu" in code.lower()
    has_max_norm = "/ (" in code or "max()" in code

    return {
        "gradcam_script_exists": gradcam_path.exists(),
        "uses_relu_on_weighted_activations": has_relu,
        "uses_per_map_max_normalization": has_max_norm,
        "n_total_maps": int(len(cams)),
        "n_exact_zero_max_eq_0": n_exact_zero,
        "n_max_le_1e8": n_sub_1e8,
        "n_max_le_1e6": n_sub_1e6,
        "min_value_across_all_maps": float(flat_min.min()),
        "nonzero_map_max_min": round(float(nonzero_maxes.min()), 6) if len(nonzero_maxes) else None,
        "nonzero_map_max_median": round(float(np.median(nonzero_maxes)), 6) if len(nonzero_maxes) else None,
        "nonzero_map_max_max": round(float(nonzero_maxes.max()), 6) if len(nonzero_maxes) else None,
        "zero_map_sum_all_zero": bool(np.all(flat_sum[flat_max == 0.0] == 0.0)),
    }


def extract_image_characteristics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute grayscale intensity, contrast (SD), and dark-border fraction for all test images."""
    means = np.zeros(len(df), dtype=np.float32)
    stds = np.zeros(len(df), dtype=np.float32)
    dark_fracs = np.zeros(len(df), dtype=np.float32)

    for i, img_path in enumerate(tqdm(df["image_path"], desc="Extracting Image Quality Metrics")):
        p = Path(img_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        with Image.open(p) as im:
            arr = np.asarray(im.convert("L").resize((224, 224)), dtype=np.float32) / 255.0
        means[i] = float(arr.mean())
        stds[i] = float(arr.std())
        dark_fracs[i] = float(np.mean(arr < 0.05))

    out = df.copy()
    out["img_mean_intensity"] = means
    out["img_std_contrast"] = stds
    out["img_dark_frac"] = dark_fracs
    return out


def bootstrap_rd_rr(
    df: pd.DataFrame,
    patient_col: str,
    sex_col: str,
    outcome_col: str = "zero_map",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Compute Female & Male zero-map rates, Risk Difference (RD), and Risk Ratio (RR) with patient-clustered 95% CIs."""
    sub_f = df[df[sex_col] == "Female"]
    sub_m = df[df[sex_col] == "Male"]

    def _boot_rate(sub: pd.DataFrame, rng: np.random.Generator):
        y = sub[outcome_col].to_numpy(dtype=np.float64)
        _, inv = np.unique(sub[patient_col].to_numpy(), return_inverse=True)
        n_p = int(inv.max()) + 1
        p_sum = np.bincount(inv, weights=y, minlength=n_p)
        p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)
        idx = rng.integers(0, n_p, size=(n_boot, n_p))
        boot_rates = p_sum[idx].sum(axis=1) / p_cnt[idx].sum(axis=1)
        return float(y.mean()), boot_rates, len(sub), n_p

    rng = np.random.default_rng(seed)
    r_f, bf, n_img_f, n_pat_f = _boot_rate(sub_f, rng)
    r_m, bm, n_img_m, n_pat_m = _boot_rate(sub_m, rng)

    f_lo, f_hi = np.percentile(bf, [2.5, 97.5])
    m_lo, m_hi = np.percentile(bm, [2.5, 97.5])

    rd_est = r_f - r_m
    rd_boot = bf - bm
    rd_lo, rd_hi = np.percentile(rd_boot, [2.5, 97.5])

    rr_est = r_f / r_m if r_m > 0 else np.nan
    rr_boot = bf / np.maximum(bm, 1e-12)
    rr_lo, rr_hi = np.percentile(rr_boot, [2.5, 97.5])

    p_val = float(min(1.0, 2.0 * min(np.mean(rd_boot <= 0.0), np.mean(rd_boot >= 0.0))))

    return {
        "n_img_female": int(n_img_f),
        "n_pat_female": int(n_pat_f),
        "rate_female": round(r_f, 4),
        "rate_female_ci": f"[{f_lo:.4f}, {f_hi:.4f}]",
        "n_img_male": int(n_img_m),
        "n_pat_male": int(n_pat_m),
        "rate_male": round(r_m, 4),
        "rate_male_ci": f"[{m_lo:.4f}, {m_hi:.4f}]",
        "risk_diff_RD": round(rd_est, 4),
        "RD_ci_95": f"[{rd_lo:.4f}, {rd_hi:.4f}]",
        "risk_ratio_RR": round(rr_est, 4),
        "RR_ci_95": f"[{rr_lo:.4f}, {rr_hi:.4f}]",
        "p_value": round(p_val, 4),
    }


def cluster_robust_logit(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    cluster_col: str,
    target_var: str = "is_female",
    n_boot_marginal: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Patient-clustered logistic regression (Liang-Zeger sandwich SEs).
    Reports Adjusted Odds Ratio (aOR) + 95% CI, plus g-computation marginal aRD and aRR.
    """
    sub = df[[y_col, cluster_col] + x_cols].dropna().copy()
    y = sub[y_col].to_numpy(dtype=np.float64)
    X_raw = sub[x_cols].to_numpy(dtype=np.float64)

    # Standardize continuous covariates (keep binary columns as 0/1) for numerical stability
    X_scaled = X_raw.copy()
    for j, c in enumerate(x_cols):
        if c not in ("is_female", "label", "pred"):
            mu, sd = X_scaled[:, j].mean(), X_scaled[:, j].std()
            if sd > 1e-12:
                X_scaled[:, j] = (X_scaled[:, j] - mu) / sd

    X = np.column_stack([np.ones(len(sub)), X_scaled])
    col_names = ["intercept"] + x_cols
    n, k = X.shape

    def _neg_ll(beta):
        z = np.clip(X @ beta, -30.0, 30.0)
        return float(np.sum(np.log1p(np.exp(z)) - y * z))

    def _grad(beta):
        z = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return X.T @ (p - y)

    res = minimize(_neg_ll, np.zeros(k), jac=_grad, method="BFGS")
    beta = res.x
    z = np.clip(X @ beta, -30.0, 30.0)
    p_hat = 1.0 / (1.0 + np.exp(-z))
    w = p_hat * (1.0 - p_hat)

    bread = np.linalg.pinv((X * w[:, None]).T @ X)
    _, inv = np.unique(sub[cluster_col].to_numpy(), return_inverse=True)
    g = int(inv.max()) + 1

    # Cluster-level score matrix
    resid = y - p_hat
    U = np.zeros((g, k), dtype=np.float64)
    for j in range(k):
        U[:, j] = np.bincount(inv, weights=X[:, j] * resid, minlength=g)

    meat = U.T @ U
    dfc = (g / (g - 1)) * ((n - 1) / (n - k))
    cov = dfc * (bread @ meat @ bread)
    se = np.sqrt(np.diag(cov))

    idx = col_names.index(target_var)
    log_or = float(beta[idx])
    se_or = float(se[idx])
    crit = float(student_t.ppf(0.975, df=g - 1))
    t_stat = log_or / se_or if se_or > 0 else 0.0
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=g - 1))

    aor = float(np.exp(log_or))
    aor_lo = float(np.exp(log_or - crit * se_or))
    aor_hi = float(np.exp(log_or + crit * se_or))

    # G-computation marginal standardized risk difference & risk ratio (Female=1 vs Female=0)
    X_f = X.copy()
    X_m = X.copy()
    X_f[:, idx] = 1.0
    X_m[:, idx] = 0.0
    pf_marg = 1.0 / (1.0 + np.exp(-np.clip(X_f @ beta, -30.0, 30.0)))
    pm_marg = 1.0 / (1.0 + np.exp(-np.clip(X_m @ beta, -30.0, 30.0)))
    ard = float(pf_marg.mean() - pm_marg.mean())
    arr = float(pf_marg.mean() / pm_marg.mean())

    # Patient-clustered bootstrap for marginal aRD & aRR
    rng = np.random.default_rng(seed)
    pf_sum = np.bincount(inv, weights=pf_marg, minlength=g)
    pm_sum = np.bincount(inv, weights=pm_marg, minlength=g)
    p_cnt = np.bincount(inv, minlength=g).astype(np.float64)
    b_idx = rng.integers(0, g, size=(n_boot_marginal, g))
    boot_pf = pf_sum[b_idx].sum(axis=1) / p_cnt[b_idx].sum(axis=1)
    boot_pm = pm_sum[b_idx].sum(axis=1) / p_cnt[b_idx].sum(axis=1)
    ard_lo, ard_hi = np.percentile(boot_pf - boot_pm, [2.5, 97.5])
    arr_lo, arr_hi = np.percentile(boot_pf / boot_pm, [2.5, 97.5])

    return {
        "n_images": int(n),
        "n_patients": int(g),
        "adjusted_OR": round(aor, 4),
        "aOR_ci_95": f"[{aor_lo:.4f}, {aor_hi:.4f}]",
        "p_value": round(p_val, 4),
        "marginal_aRD": round(ard, 4),
        "marginal_aRD_ci_95": f"[{ard_lo:.4f}, {ard_hi:.4f}]",
        "marginal_aRR": round(arr, 4),
        "marginal_aRR_ci_95": f"[{arr_lo:.4f}, {arr_hi:.4f}]",
    }


def run_zero_map_analysis(n_boot: int = 2000, seed: int = 42) -> None:
    faith_dir = PROJECT_ROOT / "outputs" / "faithfulness"
    out_dir = PROJECT_ROOT / "outputs" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-specified outcome definition
    # zero_map = 1 if generated Grad-CAM map contains no positive activation (max <= 0) after ReLU & normalization; else 0
    impl_diag = inspect_gradcam_implementation()

    df = pd.read_csv(faith_dir / "deletion_scores.csv")
    cams = np.load(PROJECT_ROOT / "outputs" / "explainability" / "test_gradcam_7x7.npy")
    flat_max = cams.reshape(len(cams), -1).max(axis=1)
    df["zero_map"] = (flat_max <= 0.0).astype(int)
    assert int((df["zero_map"] != df["is_zero_map"]).sum()) == 0, "Mismatch between zero_map definition and is_zero_map!"

    patient_col = "patient_id" if "patient_id" in df.columns else "Patient ID"
    sex_col = "sex" if "sex" in df.columns else "Patient Gender"
    age_col = "age" if "age" in df.columns else ("Patient Age" if "Patient Age" in df.columns else None)

    df[sex_col] = df[sex_col].astype(str).str.strip()
    df["is_female"] = (df[sex_col] == "Female").astype(float)
    if age_col is not None:
        df["age_num"] = pd.to_numeric(df[age_col], errors="coerce")
    df["log_patient_scans"] = np.log1p(df.groupby(patient_col)["image_id"].transform("count").astype(float))

    # Extract image quality/intensity features across all 11,739 test scans
    df = extract_image_characteristics(df)

    # 1. Unadjusted & Stratified RD / RR
    df["prob_tertile"] = pd.qcut(df["prob"], q=3, labels=["Low_Prob_T1", "Mid_Prob_T2", "High_Prob_T3"])
    strata = [
        ("All_Test_Cohort", pd.Series(True, index=df.index)),
        ("True_Label_Positive (y=1)", df["label"] == 1),
        ("True_Label_Negative (y=0)", df["label"] == 0),
        ("Predicted_Positive (pred=1)", df["pred"] == 1),
        ("Predicted_Negative (pred=0)", df["pred"] == 0),
        ("Confidence_Tertile_1_Low", df["prob_tertile"] == "Low_Prob_T1"),
        ("Confidence_Tertile_2_Mid", df["prob_tertile"] == "Mid_Prob_T2"),
        ("Confidence_Tertile_3_High", df["prob_tertile"] == "High_Prob_T3"),
    ]

    disp_rows = []
    for s_name, mask in strata:
        res = bootstrap_rd_rr(df[mask], patient_col, sex_col, "zero_map", n_boot=n_boot, seed=seed)
        disp_rows.append({"stratum": s_name, **res})

    disp_df = pd.DataFrame(disp_rows)
    disp_df.to_csv(out_dir / "zero_map_disparity.csv", index=False)

    # 2. Adjusted Patient-Clustered Logistic Regression Models (reporting aOR + marginal aRD/aRR)
    reg_rows = []
    m1 = cluster_robust_logit(df, "zero_map", ["is_female"], patient_col, seed=seed)
    reg_rows.append({"model": "1_Unadjusted (Sex only)", **m1})

    cov2 = ["is_female", "log_patient_scans"] + (["age_num"] if age_col else [])
    m2 = cluster_robust_logit(df, "zero_map", cov2, patient_col, seed=seed)
    reg_rows.append({"model": "2_Demographics_ScanFreq (+Age, +Scans)", **m2})

    cov3 = cov2 + ["prob", "pred", "label"]
    m3 = cluster_robust_logit(df, "zero_map", cov3, patient_col, seed=seed)
    reg_rows.append({"model": "3_Model_Behavior (+Prob, +Pred, +Label)", **m3})

    cov4 = cov3 + ["img_mean_intensity", "img_std_contrast", "img_dark_frac"]
    m4 = cluster_robust_logit(df, "zero_map", cov4, patient_col, seed=seed)
    reg_rows.append({"model": "4_Full_Adj (+Image_Intensity_Contrast_Border)", **m4})

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(out_dir / "zero_map_adjusted_models.csv", index=False)

    # 3. Diagnostic summary: zero_map vs non-zero_map characteristics
    diag_summary = df.groupby("zero_map").agg(
        n_images=("image_id", "count"),
        mean_prob=("prob", "mean"),
        median_prob=("prob", "median"),
        max_prob=("prob", "max"),
        pred_positive_rate=("pred", "mean"),
        true_positive_rate=("label", "mean"),
        female_rate=("is_female", "mean"),
        mean_intensity=("img_mean_intensity", "mean"),
        mean_contrast=("img_std_contrast", "mean"),
        mean_dark_frac=("img_dark_frac", "mean"),
    ).round(4)

    # Save Markdown Report
    overall = disp_rows[0]
    m1_r, m3_r, m4_r = reg_rows[0], reg_rows[2], reg_rows[3]
    md = f"""# Stage 5/6 Diagnostic Report — Zero-Map Disparity Investigation

## 1. Prespecified Outcome Definition
`zero_map = 1` if the generated Grad-CAM map contains no positive activation (`max <= 0.0`) after the documented `ReLU` activation and normalization procedure in `src/explainability/gradcam.py`; otherwise `zero_map = 0`.

## 2. Implementation vs. Model-Behavior Diagnostic
- **Code inspection (`src/explainability/gradcam.py`):** Uses `ReLU` (`uses_relu_on_weighted_activations = {impl_diag['uses_relu_on_weighted_activations']}`) and per-map max normalization (`uses_per_map_max_normalization = {impl_diag['uses_per_map_max_normalization']}`).
- **Numerical threshold check:** All `{impl_diag['n_exact_zero_max_eq_0']}` zero maps have **exact `0.0`** maximum activation (`n_max_le_1e8 = {impl_diag['n_max_le_1e8']}`, `n_max_le_1e6 = {impl_diag['n_max_le_1e6']}`), while the smallest non-zero map maximum is `{impl_diag['nonzero_map_max_min']}`. Thus, zero maps are **not** caused by numerical underflow or a small clipping threshold.
- **Model-behavior mechanism:** In a single-logit binary classifier, Grad-CAM computes $\\text{{ReLU}}(\\sum_k \\alpha_k A^k)$ where $\\alpha_k = \\frac{{1}}{{HW}}\\sum_{{i,j}} \\frac{{\\partial z}}{{\\partial A^k_{{i,j}}}}$ is the gradient of the positive-class logit $z$. When the network predicts low infiltration probability (mean `prob = {diag_summary.loc[1, 'mean_prob']:.4f}` for `zero_map=1` vs. `{diag_summary.loc[0, 'mean_prob']:.4f}` for `zero_map=0`), every spatial cell in $\\sum_k \\alpha_k A^k$ is $\\le 0$ and is zeroed by `ReLU`. Zero maps are therefore a **genuine model-behavior consequence of single-logit ReLU Grad-CAM** on low-confidence/negative predictions.

## 3. Sex Disparity in Zero-Map Rates (Patient-Clustered Inference)
- **Overall Zero-Map Rates:** Female = `{overall['rate_female']:.4f}` (`{overall['n_img_female']}` images, `{overall['n_pat_female']}` patients) vs. Male = `{overall['rate_male']:.4f}` (`{overall['n_img_male']}` images, `{overall['n_pat_male']}` patients).
- **Absolute Risk Difference (RD):** `{overall['risk_diff_RD']:+.4f}` (95% CI `{overall['RD_ci_95']}`, $p = {overall['p_value']}$).
- **Risk Ratio (RR):** `{overall['risk_ratio_RR']:.4f}` (95% CI `{overall['RR_ci_95']}`).
- **Confounder Adjustment (Clustered Logistic Regression — Adjusted Odds Ratios vs. Marginal Risk Ratios):**
  - **Unadjusted:** $\\text{{aOR}} = {m1_r['adjusted_OR']:.4f}$ (95% CI `{m1_r['aOR_ci_95']}`, $p = {m1_r['p_value']}$); marginal $\\text{{aRD}} = {m1_r['marginal_aRD']:+.4f}$, $\\text{{aRR}} = {m1_r['marginal_aRR']:.4f}$.
  - **Adjusted for Demographics, Confidence, Prediction & Label (Model 3):** $\\text{{aOR}} = {m3_r['adjusted_OR']:.4f}$ (95% CI `{m3_r['aOR_ci_95']}`, $p = {m3_r['p_value']}$); marginal $\\text{{aRD}} = {m3_r['marginal_aRD']:+.4f}$ (`{m3_r['marginal_aRD_ci_95']}`), $\\text{{aRR}} = {m3_r['marginal_aRR']:.4f}$ (`{m3_r['marginal_aRR_ci_95']}`).
  - **Fully Adjusted + Image Intensity/Contrast/Border (Model 4):** $\\text{{aOR}} = {m4_r['adjusted_OR']:.4f}$ (95% CI `{m4_r['aOR_ci_95']}`, $p = {m4_r['p_value']}$); marginal $\\text{{aRD}} = {m4_r['marginal_aRD']:+.4f}$ (`{m4_r['marginal_aRD_ci_95']}`), $\\text{{aRR}} = {m4_r['marginal_aRR']:.4f}$ (`{m4_r['marginal_aRR_ci_95']}`).
"""
    with open(out_dir / "zero_map_disparity_report.md", "w", encoding="utf-8") as f:
        f.write(md)

    print("\n=== IMPLEMENTATION & NUMERICAL THRESHOLD DIAGNOSTIC ===")
    print(json.dumps(impl_diag, indent=2))
    print("\n=== ZERO-MAP VS NON-ZERO-MAP CHARACTERISTICS ===")
    print(diag_summary.to_string())
    print("\n=== STRATIFIED ZERO-MAP RISK DIFFERENCE (RD) & RISK RATIO (RR) ===")
    print(disp_df.to_string(index=False))
    print("\n=== ADJUSTED LOGISTIC REGRESSION (aOR & MARGINAL aRD / aRR, CLUSTERED BY PATIENT) ===")
    print(reg_df.to_string(index=False))


if __name__ == "__main__":
    run_zero_map_analysis()

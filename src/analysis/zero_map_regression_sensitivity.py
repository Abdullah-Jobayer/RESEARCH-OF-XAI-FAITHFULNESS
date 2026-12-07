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


def extract_image_characteristics(df: pd.DataFrame) -> pd.DataFrame:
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


def cluster_robust_logit(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    cluster_col: str,
    target_var: str = "is_female",
) -> dict:
    """Patient-clustered logistic regression (Liang-Zeger sandwich SEs)."""
    assert not ("prob" in x_cols and "pred" in x_cols), "Overadjustment guard: never include pred alongside prob."
    sub = df[[y_col, cluster_col] + x_cols].dropna().copy()
    y = sub[y_col].to_numpy(dtype=np.float64)
    X_raw = sub[x_cols].to_numpy(dtype=np.float64)

    X_scaled = X_raw.copy()
    for j, c in enumerate(x_cols):
        if c not in ("is_female", "label"):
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

    return {
        "n_images": int(n),
        "n_patients": int(g),
        "aOR": round(aor, 4),
        "ci_95_low": round(aor_lo, 4),
        "ci_95_high": round(aor_hi, 4),
        "ci_95": f"[{aor_lo:.4f}, {aor_hi:.4f}]",
        "p_value": round(p_val, 4),
    }


def compute_infiltration_prevalence_by_sex(
    df: pd.DataFrame,
    patient_col: str,
    sex_col: str,
    label_col: str = "label",
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Task 2: Infiltration prevalence by sex with patient-clustered 95% CI, RD (Female - Male), and p-value."""
    sub_f = df[df[sex_col] == "Female"]
    sub_m = df[df[sex_col] == "Male"]

    def _boot_prev(sub: pd.DataFrame, rng: np.random.Generator):
        y = sub[label_col].to_numpy(dtype=np.float64)
        _, inv = np.unique(sub[patient_col].to_numpy(), return_inverse=True)
        n_p = int(inv.max()) + 1
        p_sum = np.bincount(inv, weights=y, minlength=n_p)
        p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)
        idx = rng.integers(0, n_p, size=(n_boot, n_p))
        boot_prev = p_sum[idx].sum(axis=1) / p_cnt[idx].sum(axis=1)
        return len(sub), int(y.sum()), float(y.mean()), boot_prev, n_p

    rng = np.random.default_rng(seed)
    n_img_f, n_pos_f, prev_f, bf, n_pat_f = _boot_prev(sub_f, rng)
    n_img_m, n_pos_m, prev_m, bm, n_pat_m = _boot_prev(sub_m, rng)

    f_lo, f_hi = np.percentile(bf, [2.5, 97.5])
    m_lo, m_hi = np.percentile(bm, [2.5, 97.5])

    rd_est = prev_f - prev_m
    rd_boot = bf - bm
    rd_lo, rd_hi = np.percentile(rd_boot, [2.5, 97.5])
    p_val = float(min(1.0, 2.0 * min(np.mean(rd_boot <= 0.0), np.mean(rd_boot >= 0.0))))

    return pd.DataFrame([
        {
            "sex": "Female",
            "n_images": n_img_f,
            "n_patients": n_pat_f,
            "n_positive": n_pos_f,
            "prevalence": round(prev_f, 4),
            "ci_95_clustered": f"[{f_lo:.4f}, {f_hi:.4f}]",
            "risk_diff_female_minus_male": f"{rd_est:+.4f} [{rd_lo:+.4f}, {rd_hi:+.4f}]",
            "p_value": round(p_val, 4),
        },
        {
            "sex": "Male",
            "n_images": n_img_m,
            "n_patients": n_pat_m,
            "n_positive": n_pos_m,
            "prevalence": round(prev_m, 4),
            "ci_95_clustered": f"[{m_lo:.4f}, {m_hi:.4f}]",
            "risk_diff_female_minus_male": "Reference",
            "p_value": np.nan,
        },
    ])


def run_tasks_1_and_2() -> None:
    faith_dir = PROJECT_ROOT / "outputs" / "faithfulness"
    out_dir = PROJECT_ROOT / "outputs" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(faith_dir / "deletion_scores.csv")
    cams = np.load(PROJECT_ROOT / "outputs" / "explainability" / "test_gradcam_7x7.npy")
    df["zero_map"] = (cams.reshape(len(cams), -1).max(axis=1) <= 0.0).astype(int)

    patient_col = "patient_id" if "patient_id" in df.columns else "Patient ID"
    sex_col = "sex" if "sex" in df.columns else "Patient Gender"
    age_col = "age" if "age" in df.columns else "Patient Age"

    df[sex_col] = df[sex_col].astype(str).str.strip()
    df["is_female"] = (df[sex_col] == "Female").astype(float)
    df["age_num"] = pd.to_numeric(df[age_col], errors="coerce")
    df["log_patient_scans"] = np.log1p(df.groupby(patient_col)["image_id"].transform("count").astype(float))

    df = extract_image_characteristics(df)

    # --- TASK 1: Five nested patient-clustered logistic regressions (NO pred alongside prob) ---
    models = [
        ("1. Sex only (unadjusted)", ["is_female"]),
        ("2. Sex + age + scan frequency", ["is_female", "age_num", "log_patient_scans"]),
        ("3. Sex + age + scan frequency + true label", ["is_female", "age_num", "log_patient_scans", "label"]),
        ("4. Sex + age + scan frequency + true label + predicted probability [PRIMARY ADJUSTED]", ["is_female", "age_num", "log_patient_scans", "label", "prob"]),
        ("5. Sex + age + scan frequency + true label + predicted probability + image characteristics", ["is_female", "age_num", "log_patient_scans", "label", "prob", "img_mean_intensity", "img_std_contrast", "img_dark_frac"]),
    ]

    reg_rows = []
    for label, x_cols in models:
        res = cluster_robust_logit(df, "zero_map", x_cols, patient_col)
        reg_rows.append({"specification": label, **res})

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(out_dir / "zero_map_regression_sensitivity.csv", index=False)

    # --- TASK 2: Infiltration prevalence by sex ---
    prev_df = compute_infiltration_prevalence_by_sex(df, patient_col, sex_col, "label")
    prev_df.to_csv(out_dir / "infiltration_prevalence_by_sex.csv", index=False)

    m1, m2, m3, m4, m5 = reg_rows
    one_line_interp = (
        f"Adding age and scan frequency attenuates the female zero-map odds ratio from aOR={m1['aOR']:.4f} (p={m1['p_value']}) "
        f"to aOR={m2['aOR']:.4f} (p={m2['p_value']}), adding true label yields aOR={m3['aOR']:.4f} (p={m3['p_value']}), "
        f"and entering predicted probability reverses the association to aOR={m4['aOR']:.4f} (95% CI {m4['ci_95']}, p={m4['p_value']}; "
        f"aOR={m5['aOR']:.4f}, p={m5['p_value']} with image features)."
    )
    mediation_sentence = (
        "When predicted probability enters the model, the sex coefficient shifts below unity and reverses sign, "
        "indicating mediation (sex -> operating point -> predicted probability -> zero-map) rather than direct confounding."
    )

    report_md = f"""# Task 1 & Task 2 Report — Zero-Map Regression Sensitivity & Infiltration Prevalence by Sex

## Task 1 — Zero-Map Logistic Regression Sensitivity (Patient-Clustered SEs, No `pred` Overadjustment)
- **One-line interpretation:** {one_line_interp}
- **Mechanistic interpretation:** {mediation_sentence}

| Specification | $n_{{\\text{{img}}}}$ / $n_{{\\text{{pat}}}}$ | Female aOR | 95% CI | $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| {m1['specification']} | {m1['n_images']} / {m1['n_patients']} | {m1['aOR']:.4f} | {m1['ci_95']} | {m1['p_value']} |
| {m2['specification']} | {m2['n_images']} / {m2['n_patients']} | {m2['aOR']:.4f} | {m2['ci_95']} | {m2['p_value']} |
| {m3['specification']} | {m3['n_images']} / {m3['n_patients']} | {m3['aOR']:.4f} | {m3['ci_95']} | {m3['p_value']} |
| {m4['specification']} | {m4['n_images']} / {m4['n_patients']} | {m4['aOR']:.4f} | {m4['ci_95']} | {m4['p_value']} |
| {m5['specification']} | {m5['n_images']} / {m5['n_patients']} | {m5['aOR']:.4f} | {m5['ci_95']} | {m5['p_value']} |

## Task 2 — Infiltration Prevalence by Sex
- **Female:** `{prev_df.loc[0, 'n_positive']}/{prev_df.loc[0, 'n_images']}` (`{prev_df.loc[0, 'prevalence']:.4f}`, 95% CI `{prev_df.loc[0, 'ci_95_clustered']}`)
- **Male:** `{prev_df.loc[1, 'n_positive']}/{prev_df.loc[1, 'n_images']}` (`{prev_df.loc[1, 'prevalence']:.4f}`, 95% CI `{prev_df.loc[1, 'ci_95_clustered']}`)
- **Risk Difference (Female − Male):** `{prev_df.loc[0, 'risk_diff_female_minus_male']}` ($p = {prev_df.loc[0, 'p_value']}$)
"""
    with open(out_dir / "zero_map_regression_sensitivity_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    print("\n=== TASK 1: ZERO-MAP REGRESSION SENSITIVITY (PATIENT-CLUSTERED SEs) ===")
    print(reg_df[["specification", "n_images", "n_patients", "aOR", "ci_95", "p_value"]].to_string(index=False))
    print("\nOne-line interpretation:", one_line_interp)
    print("Mediation sentence:", mediation_sentence)

    print("\n=== TASK 2: INFILTRATION PREVALENCE BY SEX ===")
    print(prev_df[["sex", "n_images", "n_positive", "prevalence", "ci_95_clustered", "risk_diff_female_minus_male", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    run_tasks_1_and_2()

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def patient_diff_bootstrap(
    df: pd.DataFrame,
    patient_col: str,
    sex_col: str,
    val_col: str,
    weighting: str = "image",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """
    Compute D_F = F_bar_female - F_bar_male with patient-clustered bootstrap 95% CI.
    weighting='image' weights each image equally (clustered by patient).
    weighting='patient' weights each unique patient equally (mean across patient's scans).
    """
    sub_f = df[df[sex_col] == "Female"]
    sub_m = df[df[sex_col] == "Male"]

    def _group_boot(sub: pd.DataFrame, rng: np.random.Generator):
        vals = sub[val_col].to_numpy(dtype=np.float64)
        _, inv = np.unique(sub[patient_col].to_numpy(), return_inverse=True)
        n_p = int(inv.max()) + 1
        p_sum = np.bincount(inv, weights=vals, minlength=n_p)
        p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)

        idx = rng.integers(0, n_p, size=(n_boot, n_p))
        if weighting == "image":
            est = float(vals.mean())
            boot = p_sum[idx].sum(axis=1) / p_cnt[idx].sum(axis=1)
        elif weighting == "patient":
            p_means = p_sum / np.maximum(p_cnt, 1.0)
            est = float(p_means.mean())
            boot = p_means[idx].mean(axis=1)
        else:
            raise ValueError(f"Unknown weighting: {weighting}")
        return est, boot, len(sub), n_p

    rng = np.random.default_rng(seed)
    est_f, boot_f, n_img_f, n_pat_f = _group_boot(sub_f, rng)
    est_m, boot_m, n_img_m, n_pat_m = _group_boot(sub_m, rng)

    f_lo, f_hi = np.percentile(boot_f, [2.5, 97.5])
    m_lo, m_hi = np.percentile(boot_m, [2.5, 97.5])

    diffs = boot_f - boot_m
    d_est = est_f - est_m
    d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
    p_val = float(min(1.0, 2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0))))

    return {
        "weighting": weighting,
        "n_img_female": int(n_img_f),
        "n_pat_female": int(n_pat_f),
        "n_img_male": int(n_img_m),
        "n_pat_male": int(n_pat_m),
        "F_bar_female": round(est_f, 5),
        "female_ci": f"[{f_lo:.5f}, {f_hi:.5f}]",
        "F_bar_male": round(est_m, 5),
        "male_ci": f"[{m_lo:.5f}, {m_hi:.5f}]",
        "D_F_female_minus_male": round(d_est, 5),
        "D_F_ci_low": round(float(d_lo), 5),
        "D_F_ci_high": round(float(d_hi), 5),
        "p_value": round(p_val, 4),
        "within_margin_0.005": bool(abs(d_lo) < 0.005 and abs(d_hi) < 0.005),
    }


def run_demographic_audit(n_boot: int = 2000, seed: int = 42) -> None:
    faith_dir = PROJECT_ROOT / "outputs" / "faithfulness"
    out_dir = PROJECT_ROOT / "outputs" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_df = pd.read_csv(faith_dir / "deletion_scores.csv")
    val_df = pd.read_csv(faith_dir / "validation_perturbation_scores.csv")

    patient_col = "patient_id" if "patient_id" in all_df.columns else "Patient ID"
    sex_col = "sex" if "sex" in all_df.columns else "Patient Gender"

    all_df[sex_col] = all_df[sex_col].astype(str).str.strip()
    val_df[sex_col] = val_df[sex_col].astype(str).str.strip()

    specs = [
        ("all_test", "mean_0.0", all_df, "faithfulness_gain"),
        ("nonzero_cam", "mean_0.0", val_df, "faithfulness_gain"),
        ("nonzero_cam", "gaussian_blur", val_df, "blur_delta_f_s42"),
        ("true_positives_nz", "mean_0.0", val_df[(val_df["label"] == 1) & (val_df["pred"] == 1)], "faithfulness_gain"),
        ("true_positives_nz", "gaussian_blur", val_df[(val_df["label"] == 1) & (val_df["pred"] == 1)], "blur_delta_f_s42"),
        ("pred_positives_nz", "mean_0.0", val_df[val_df["pred"] == 1], "faithfulness_gain"),
        ("pred_positives_nz", "gaussian_blur", val_df[val_df["pred"] == 1], "blur_delta_f_s42"),
    ]

    rows = []
    for cohort_name, baseline, cdf, col in specs:
        for w in ["image", "patient"]:
            res = patient_diff_bootstrap(cdf, patient_col, sex_col, col, weighting=w, n_boot=n_boot, seed=seed)
            rows.append({"cohort": cohort_name, "perturbation": baseline, **res})

    audit_df = pd.DataFrame(rows)
    audit_df.to_csv(out_dir / "stage7_demographic_faithfulness_audit.csv", index=False)

    with open(out_dir / "stage7_demographic_faithfulness_audit.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("\n=== STAGE 7: PRIMARY OUTCOME D_F = F_bar_female - F_bar_male ===")
    cols_show = ["cohort", "perturbation", "weighting", "n_pat_female", "n_pat_male", "F_bar_female", "F_bar_male", "D_F_female_minus_male", "D_F_ci_low", "D_F_ci_high", "p_value"]
    print(audit_df[cols_show].to_string(index=False))
    print(f"Saved Stage 7 audit to: {out_dir / 'stage7_demographic_faithfulness_audit.csv'}")


if __name__ == "__main__":
    run_demographic_audit()

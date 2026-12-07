import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, brier_score_loss
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def detect_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def add_age_groups(df: pd.DataFrame, age_col: str) -> pd.DataFrame:
    df = df.copy()
    df[age_col] = pd.to_numeric(df[age_col], errors="coerce")
    df["age_group"] = pd.cut(
        df[age_col],
        bins=[-1, 39, 59, 200],
        labels=["<40", "40-59", "60+"],
    ).astype(str)
    df.loc[df["age_group"] == "nan", "age_group"] = "Unknown"
    return df


def _patient_cluster_sums(df: pd.DataFrame, patient_col: str, num_vals: np.ndarray, den_vals: np.ndarray):
    """Aggregate numerator and denominator sums per patient for fast vectorized bootstrapping."""
    _, inv = np.unique(df[patient_col].to_numpy(), return_inverse=True)
    n_p = int(inv.max()) + 1
    p_num = np.bincount(inv, weights=num_vals, minlength=n_p)
    p_den = np.bincount(inv, weights=den_vals, minlength=n_p)
    return p_num, p_den, n_p


def fast_ratio_bootstrap(
    df: pd.DataFrame,
    patient_col: str,
    num_vals: np.ndarray,
    den_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, np.ndarray]:
    """Vectorized patient-clustered bootstrap for any ratio/mean metric (takes ~2ms)."""
    total_den = float(den_vals.sum())
    if total_den == 0:
        return np.nan, np.nan, np.nan, np.array([])
    point = float(num_vals.sum() / total_den)

    p_num, p_den, n_p = _patient_cluster_sums(df, patient_col, num_vals, den_vals)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))
    boot_num = p_num[idx].sum(axis=1)
    boot_den = p_den[idx].sum(axis=1)

    valid = boot_den > 0
    vals = boot_num[valid] / boot_den[valid]
    ci_low, ci_high = np.percentile(vals, [2.5, 97.5])
    return point, float(ci_low), float(ci_high), vals


def fast_auroc_bootstrap(
    df: pd.DataFrame,
    patient_col: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, np.ndarray]:
    """Patient-clustered bootstrap for AUROC using sample weights."""
    y = df["label"].to_numpy(dtype=np.int32)
    p = df["prob"].to_numpy(dtype=np.float64)
    if y.min() == y.max():
        return np.nan, np.nan, np.nan, np.array([])

    point = float(roc_auc_score(y, p))
    _, inv = np.unique(df[patient_col].to_numpy(), return_inverse=True)
    n_p = int(inv.max()) + 1

    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    count = 0
    for _ in range(n_boot):
        p_counts = np.bincount(rng.integers(0, n_p, size=n_p), minlength=n_p)
        w = p_counts[inv]
        mask = w > 0
        ym = y[mask]
        if ym.min() != ym.max():
            vals[count] = roc_auc_score(ym, p[mask], sample_weight=w[mask])
            count += 1

    vals = vals[:count]
    ci_low, ci_high = np.percentile(vals, [2.5, 97.5])
    return point, float(ci_low), float(ci_high), vals


def compare_boot_distributions(est_a: float, est_b: float, vals_a: np.ndarray, vals_b: np.ndarray) -> dict:
    n = min(len(vals_a), len(vals_b))
    diffs = vals_a[:n] - vals_b[:n]
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_val = float(min(1.0, 2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))
    return {
        "est_a": round(est_a, 4),
        "est_b": round(est_b, 4),
        "diff_a_minus_b": round(est_a - est_b, 4),
        "ci_95_low": round(float(ci_low), 4),
        "ci_95_high": round(float(ci_high), 4),
        "p_value": round(p_val, 4),
    }


def run_statistics(n_boot: int = 2000, seed: int = 42) -> None:
    scores_path = PROJECT_ROOT / "outputs" / "faithfulness" / "deletion_scores.csv"
    out_dir = PROJECT_ROOT / "outputs" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(scores_path)
    patient_col = detect_column(df, ["patient_id", "Patient ID"])
    sex_col = detect_column(df, ["sex", "Patient Gender", "gender"])
    age_col = detect_column(df, ["age", "Patient Age"])

    if patient_col is None or sex_col is None:
        raise ValueError(f"Required columns missing. Found columns: {list(df.columns)}")

    df[sex_col] = df[sex_col].astype(str).str.strip()
    if age_col is not None:
        df = add_age_groups(df, age_col)

    group_specs = [(sex_col, sorted(df[sex_col].dropna().unique()))]
    if age_col is not None:
        group_specs.append(("age_group", ["<40", "40-59", "60+"]))

    # 1. Subgroup Classification Metrics
    cls_rows = []
    sex_cls_boots = {}
    for col, groups in group_specs:
        for grp in tqdm(groups, desc=f"Classification ({col})"):
            sub = df[df[col] == grp]
            if len(sub) == 0:
                continue

            auroc, a_lo, a_hi, a_vals = fast_auroc_bootstrap(sub, patient_col, n_boot=n_boot, seed=seed)

            pos_mask = (sub["label"] == 1).to_numpy(dtype=np.float64)
            tp_mask = ((sub["label"] == 1) & (sub["pred"] == 1)).to_numpy(dtype=np.float64)
            sens, s_lo, s_hi, s_vals = fast_ratio_bootstrap(sub, patient_col, tp_mask, pos_mask, n_boot=n_boot, seed=seed)

            neg_mask = (sub["label"] == 0).to_numpy(dtype=np.float64)
            tn_mask = ((sub["label"] == 0) & (sub["pred"] == 0)).to_numpy(dtype=np.float64)
            spec, sp_lo, sp_hi, sp_vals = fast_ratio_bootstrap(sub, patient_col, tn_mask, neg_mask, n_boot=n_boot, seed=seed)

            sq_err = ((sub["label"] - sub["prob"]) ** 2).to_numpy(dtype=np.float64)
            ones = np.ones(len(sub), dtype=np.float64)
            brier, b_lo, b_hi, _ = fast_ratio_bootstrap(sub, patient_col, sq_err, ones, n_boot=n_boot, seed=seed)

            if col == sex_col:
                sex_cls_boots[grp] = {
                    "auroc": (auroc, a_vals),
                    "sensitivity": (sens, s_vals),
                    "specificity": (spec, sp_vals),
                }

            cls_rows.append({
                "stratification": col,
                "subgroup": grp,
                "n_images": int(len(sub)),
                "n_patients": int(sub[patient_col].nunique()),
                "auroc": round(auroc, 4),
                "auroc_ci": f"[{a_lo:.4f}, {a_hi:.4f}]",
                "sensitivity": round(sens, 4),
                "sensitivity_ci": f"[{s_lo:.4f}, {s_hi:.4f}]",
                "specificity": round(spec, 4),
                "specificity_ci": f"[{sp_lo:.4f}, {sp_hi:.4f}]",
                "brier_score": round(brier, 4),
                "brier_ci": f"[{b_lo:.4f}, {b_hi:.4f}]",
            })

    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(out_dir / "subgroup_classification_metrics.csv", index=False)

    # 2. Subgroup Faithfulness Metrics across Cohorts
    cohorts = {
        "all_test": df,
        "nonzero_cam": df[df["is_zero_map"] == 0],
        "true_positives": df[(df["label"] == 1) & (df["pred"] == 1) & (df["is_zero_map"] == 0)],
    }

    faith_rows = []
    sex_faith_boots = {c: {} for c in cohorts}

    for cohort_name, cdf in cohorts.items():
        for col, groups in group_specs:
            for grp in groups:
                sub = cdf[cdf[col] == grp]
                if len(sub) < 10:
                    continue
                ones = np.ones(len(sub), dtype=np.float64)

                g_auc, g_lo, g_hi, g_vals = fast_ratio_bootstrap(
                    sub, patient_col, sub["gradcam_del_auc"].to_numpy(dtype=np.float64), ones, n_boot=n_boot, seed=seed
                )
                r_auc, _, _, _ = fast_ratio_bootstrap(
                    sub, patient_col, sub["random_del_auc"].to_numpy(dtype=np.float64), ones, n_boot=n_boot, seed=seed
                )
                gain, fn_lo, fn_hi, fn_vals = fast_ratio_bootstrap(
                    sub, patient_col, sub["faithfulness_gain"].to_numpy(dtype=np.float64), ones, n_boot=n_boot, seed=seed
                )
                drop30, d_lo, d_hi, d_vals = fast_ratio_bootstrap(
                    sub, patient_col, sub["gradcam_drop_30"].to_numpy(dtype=np.float64), ones, n_boot=n_boot, seed=seed
                )

                if col == sex_col:
                    sex_faith_boots[cohort_name][grp] = {
                        "gradcam_del_auc": (g_auc, g_vals),
                        "faithfulness_gain": (gain, fn_vals),
                        "gradcam_drop_30": (drop30, d_vals),
                    }

                faith_rows.append({
                    "cohort": cohort_name,
                    "stratification": col,
                    "subgroup": grp,
                    "n_images": int(len(sub)),
                    "n_patients": int(sub[patient_col].nunique()),
                    "gradcam_del_auc": round(g_auc, 4),
                    "gradcam_del_auc_ci": f"[{g_lo:.4f}, {g_hi:.4f}]",
                    "random_del_auc": round(r_auc, 4),
                    "faithfulness_gain": round(gain, 4),
                    "faithfulness_gain_ci": f"[{fn_lo:.4f}, {fn_hi:.4f}]",
                    "gradcam_drop_30": round(drop30, 4),
                    "gradcam_drop_30_ci": f"[{d_lo:.4f}, {d_hi:.4f}]",
                })

    faith_df = pd.DataFrame(faith_rows)
    faith_df.to_csv(out_dir / "subgroup_faithfulness_metrics.csv", index=False)

    # 3. Formal Two-Group Bootstrap Comparisons (Sex A vs Sex B)
    sex_vals = sorted(df[sex_col].dropna().unique())
    comp_rows = []
    if len(sex_vals) >= 2:
        g_a, g_b = sex_vals[0], sex_vals[1]
        for m_name in ["auroc", "sensitivity", "specificity"]:
            est_a, va = sex_cls_boots[g_a][m_name]
            est_b, vb = sex_cls_boots[g_b][m_name]
            res = compare_boot_distributions(est_a, est_b, va, vb)
            comp_rows.append({"cohort": "all_test", "comparison": f"{g_a} vs {g_b}", "metric": m_name, **res})

        for cohort_name in cohorts:
            if g_a in sex_faith_boots[cohort_name] and g_b in sex_faith_boots[cohort_name]:
                for m_name in ["gradcam_del_auc", "faithfulness_gain", "gradcam_drop_30"]:
                    est_a, va = sex_faith_boots[cohort_name][g_a][m_name]
                    est_b, vb = sex_faith_boots[cohort_name][g_b][m_name]
                    res = compare_boot_distributions(est_a, est_b, va, vb)
                    comp_rows.append({"cohort": cohort_name, "comparison": f"{g_a} vs {g_b}", "metric": m_name, **res})

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "bootstrap_group_comparisons.csv", index=False)

    # 4. Publication-Ready Figures (Non-zero Grad-CAM Cohort)
    nz = cohorts["nonzero_cam"]
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=nz, x=sex_col, y="faithfulness_gain", showfliers=False)
    plt.axhline(0.0, color="red", linestyle="--", linewidth=1)
    plt.title("Grad-CAM Faithfulness Gain by Sex (Non-Zero CAM Cohort)")
    plt.ylabel("Faithfulness Gain (Random AUC - Grad-CAM AUC)")
    plt.tight_layout()
    plt.savefig(out_dir / "faithfulness_by_sex.png", dpi=150)
    plt.close()

    if age_col is not None:
        plt.figure(figsize=(6, 4))
        sns.boxplot(
            data=nz[nz["age_group"].isin(["<40", "40-59", "60+"])],
            x="age_group",
            y="faithfulness_gain",
            order=["<40", "40-59", "60+"],
            showfliers=False,
        )
        plt.axhline(0.0, color="red", linestyle="--", linewidth=1)
        plt.title("Grad-CAM Faithfulness Gain by Age Group (Non-Zero CAM Cohort)")
        plt.ylabel("Faithfulness Gain (Random AUC - Grad-CAM AUC)")
        plt.tight_layout()
        plt.savefig(out_dir / "faithfulness_by_age.png", dpi=150)
        plt.close()

    print("\n=== Subgroup Classification Metrics ===")
    print(cls_df.to_string(index=False))
    print("\n=== Bootstrap Group Comparisons (Sex) ===")
    print(comp_df.to_string(index=False))
    print(f"\nStage 6 complete. All tables and figures saved to: {out_dir}")


if __name__ == "__main__":
    run_statistics()
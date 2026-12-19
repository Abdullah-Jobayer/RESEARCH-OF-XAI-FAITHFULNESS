import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

def weighted_stats(df: pd.DataFrame, col: str) -> dict:
    img_mean = float(df[col].mean())
    pat_means = df.groupby("patient_id")[col].mean()
    return {
        "n_images": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()),
        "image_weighted_mean": img_mean,
        "patient_weighted_mean": float(pat_means.mean()),
        "diff_img_minus_pat": float(img_mean - pat_means.mean()),
    }

def fit_clustered_ols(X: np.ndarray, y: np.ndarray, clusters: np.ndarray):
    n, p = X.shape
    bread = np.linalg.inv(X.T @ X + 1e-12 * np.eye(p))
    beta = bread @ (X.T @ y)
    resid = y - X @ beta
    score = X * resid[:, None]
    uniq, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq)
    meat = np.zeros((p, p), dtype=float)
    for g in range(G):
        sg = score[inv == g].sum(axis=0)
        meat += np.outer(sg, sg)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - p, 1))
    cov = scale * (bread @ meat @ bread)
    se = np.sqrt(np.diag(cov))
    return beta, se

def fit_clustered_logit_irls(X: np.ndarray, y: np.ndarray, clusters: np.ndarray, max_iter: int = 50, tol: float = 1e-8):
    n, p = X.shape
    beta = np.zeros(p, dtype=float)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = expit(eta)
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        H = X.T @ (X * w[:, None])
        grad = X.T @ (y - mu)
        step = np.linalg.solve(H + 1e-12 * np.eye(p), grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = expit(eta)
    w = np.clip(mu * (1.0 - mu), 1e-9, None)
    bread = np.linalg.inv(X.T @ (X * w[:, None]) + 1e-12 * np.eye(p))
    score = X * (y - mu)[:, None]
    uniq, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq)
    meat = np.zeros((p, p), dtype=float)
    for g in range(G):
        sg = score[inv == g].sum(axis=0)
        meat += np.outer(sg, sg)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - p, 1))
    cov = scale * (bread @ meat @ bread)
    se = np.sqrt(np.diag(cov))
    return beta, se

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="outputs/localhost_bundle/phase1/densenet121/seed_100/faithfulness/deletion_scores_all_baselines.csv",
    )
    parser.add_argument("--out-dir", default="outputs/regression_audit/nih_seed100_mechanism")
    args = parser.parse_args()

    df = pd.read_csv(args.csv).copy()
    df["patient_id"] = df["patient_id"].astype(str)
    df["log1p_scans"] = np.log1p(df.groupby("patient_id")["image_id"].transform("count").astype(float))
    sex_clean = df["sex"].astype(str).str.strip().str.title()
    df["is_female"] = np.where(sex_clean == "Female", 1.0, np.where(sex_clean == "Male", 0.0, np.nan))
    for col in ("is_zero_map", "age", "label", "prob"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"source_csv": args.csv, "perturbations": {}}
    for mode, col in [("mean_zero", "mean_delta_f_s100"), ("gaussian_blur", "blur_delta_f_s100")]:
        needed = [col, "is_zero_map", "is_female", "age", "log1p_scans", "label", "prob", "patient_id"]
        sub = df.dropna(subset=needed).copy()
        active = sub[sub["is_zero_map"] == 0]
        zero = sub[sub["is_zero_map"] == 1]

        cols_ols = ["is_zero_map", "prob", "age", "log1p_scans", "label", "is_female"]
        X_ols = np.column_stack([np.ones(len(sub)), sub[cols_ols].to_numpy(dtype=float)])
        y_ols = sub[col].to_numpy(dtype=float)
        b_ols, se_ols = fit_clustered_ols(X_ols, y_ols, sub["patient_id"].to_numpy())

        cols_log = ["is_female", "age", "log1p_scans", "label", "prob"]
        X_log = np.column_stack([np.ones(len(sub)), sub[cols_log].to_numpy(dtype=float)])
        y_log = (sub["is_zero_map"].to_numpy(dtype=float) > 0.5).astype(float)
        b_log, se_log = fit_clustered_logit_irls(X_log, y_log, sub["patient_id"].to_numpy())

        p_zero = float(2.0 * norm.sf(abs(b_ols[1] / se_ols[1])))
        p_prob = float(2.0 * norm.sf(abs(b_ols[2] / se_ols[2])))
        p_sex = float(2.0 * norm.sf(abs(b_log[1] / se_log[1])))

        summary["perturbations"][mode] = {
            "overall": weighted_stats(sub, col),
            "active_zero_map_0": weighted_stats(active, col),
            "zero_map_1": weighted_stats(zero, col),
            "delta_f_ols_cluster": {
                "n_images_used": int(len(sub)),
                "n_patients_used": int(sub["patient_id"].nunique()),
                "coef_is_zero_map": float(b_ols[1]),
                "se_is_zero_map": float(se_ols[1]),
                "p_is_zero_map": p_zero,
                "coef_prob": float(b_ols[2]),
                "se_prob": float(se_ols[2]),
                "p_prob": p_prob,
            },
            "zero_map_sex_logit_cluster": {
                "term": "is_female_vs_male",
                "or": float(np.exp(b_log[1])),
                "p_value": p_sex,
            },
        }

    (out_dir / "nih_seed100_mechanism_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

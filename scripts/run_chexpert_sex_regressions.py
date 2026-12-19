import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

RUN_SPECS = [
    ("densenet121", 42, "results/round1_seed42/densenet121/seed_42/deletion_scores.csv"),
    ("densenet121", 100, "results/round2a_seed100/densenet121/seed_100/deletion_scores.csv"),
    ("densenet121", 2026, "results/round2b_seed2026/densenet121/seed_2026/deletion_scores.csv"),
    ("resnet50", 42, "results/round1_seed42/resnet50/seed_42/deletion_scores.csv"),
    ("resnet50", 100, "results/round2a_seed100/resnet50/seed_100/deletion_scores.csv"),
    ("resnet50", 2026, "results/round2b_seed2026/resnet50/seed_2026/deletion_scores.csv"),
]

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = min(prev, p[order[i]] * n / rank)
        ranked[order[i]] = val
        prev = val
    return np.clip(ranked, 0.0, 1.0)

def normal_two_sided_p(z: float) -> float:
    from scipy.stats import norm
    return float(2.0 * norm.sf(abs(z)))

def fit_clustered_logit_irls(X: np.ndarray, y: np.ndarray, clusters: np.ndarray, max_iter: int = 50, tol: float = 1e-8):
    n, p = X.shape
    beta = np.zeros(p, dtype=float)
    converged = False
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = expit(eta)
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        WX = X * w[:, None]
        H = X.T @ WX
        grad = X.T @ (y - mu)
        step = np.linalg.solve(H + 1e-12 * np.eye(p), grad)
        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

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
    return beta, se, converged

def prepare_df(csv_path: Path, ref_sex: str = "Male"):
    raw = pd.read_csv(csv_path)
    n_raw = len(raw)

    scan_counts = raw.groupby("patient_id")["image_id"].transform("count")
    df = raw.copy()
    df["log1p_scans"] = np.log1p(scan_counts.astype(float))

    sex_clean = df["sex"].astype(str).str.strip().str.title()
    sex_clean = sex_clean.where(sex_clean.isin({"Male", "Female"}), np.nan)
    alt_sex = "Female" if ref_sex == "Male" else "Male"
    df["is_alt_sex"] = np.where(sex_clean == alt_sex, 1.0, np.where(sex_clean == ref_sex, 0.0, np.nan))

    for col in ("is_zero_map", "age", "label", "prob"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["patient_id"] = df["patient_id"].astype(str)

    needed = ["is_zero_map", "is_alt_sex", "age", "log1p_scans", "label", "prob", "patient_id"]
    filtered = df.dropna(subset=needed).copy()
    y = (filtered["is_zero_map"].to_numpy(dtype=float) > 0.5).astype(float)

    X_df = pd.DataFrame({
        "intercept": 1.0,
        f"sex_{alt_sex}_vs_{ref_sex}": filtered["is_alt_sex"].to_numpy(dtype=float),
        "age": filtered["age"].to_numpy(dtype=float),
        "log1p_scans": filtered["log1p_scans"].to_numpy(dtype=float),
        "label": filtered["label"].to_numpy(dtype=float),
        "prob": filtered["prob"].to_numpy(dtype=float),
    })
    audit = {
        "rows_raw": n_raw,
        "rows_used": len(filtered),
        "rows_dropped_missing": n_raw - len(filtered),
        "patients_used": int(filtered["patient_id"].nunique()),
        "zero_map_rate_used": float(y.mean()),
        "prob_mean_used": float(filtered["prob"].mean()),
        "ref_sex": ref_sex,
        "alt_sex": alt_sex,
    }
    return X_df, y, filtered["patient_id"].to_numpy(), audit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--ref-sex", default="Male", choices=["Male", "Female"])
    parser.add_argument("--out-dir", default="outputs/regression_audit/chexpert_full_29031")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for arch, seed, rel_path in RUN_SPECS:
        path = root / rel_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing canonical file: {path}")
        X_df, y, clusters, audit = prepare_df(path, ref_sex=args.ref_sex)
        beta, se, converged = fit_clustered_logit_irls(X_df.to_numpy(dtype=float), y, clusters)
        b_sex = float(beta[1])
        se_sex = float(se[1])
        z_sex = b_sex / se_sex if se_sex > 0 else np.nan
        pval = normal_two_sided_p(z_sex) if np.isfinite(z_sex) else np.nan

        rows.append({
            "arch": arch,
            "seed": seed,
            "source_csv": rel_path,
            "unit_of_analysis": "image_level_patient_clustered_logistic_irls",
            **audit,
            "coef_name": X_df.columns[1],
            "beta": b_sex,
            "se_cluster": se_sex,
            "or": float(np.exp(b_sex)),
            "or_ci95_low": float(np.exp(b_sex - 1.96 * se_sex)),
            "or_ci95_high": float(np.exp(b_sex + 1.96 * se_sex)),
            "p_value": pval,
            "converged": converged,
        })

    out_df = pd.DataFrame(rows)
    out_df["p_value_bh_fdr"] = bh_fdr(out_df["p_value"].to_numpy())
    out_df.to_csv(out_dir / "chexpert_sex_regressions_6runs.csv", index=False)
    (out_dir / "chexpert_sex_regressions_6runs.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    print(out_df[["arch", "seed", "rows_used", "patients_used", "or", "or_ci95_low", "or_ci95_high", "p_value", "p_value_bh_fdr"]].to_string(index=False))

if __name__ == "__main__":
    main()

import argparse
import json
import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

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

def reconcile_nih_ors(root: Path) -> dict:
    # Locate any prior regression/OR files outside outputs/regression_audit
    prior_files = []
    for p in root.rglob("*"):
        if not p.is_file() or ".venv" in p.parts or "regression_audit" in p.parts:
            continue
        if p.suffix.lower() in {".csv", ".json", ".txt", ".md"} and any(
            k in p.name.lower() for k in ("or", "logit", "logistic", "regression", "sex", "parity")
        ):
            prior_files.append(str(p.relative_to(root)))

    nih_mech_path = root / "outputs/regression_audit/nih_seed100_mechanism/nih_seed100_mechanism_audit.json"
    current_nih_or = None
    if nih_mech_path.is_file():
        d = json.loads(nih_mech_path.read_text(encoding="utf-8"))
        current_nih_or = d.get("perturbations", {}).get("mean_zero", {}).get("zero_map_sex_logit_cluster")

    # Recompute NIH seed 100 OR with and without prob adjustment for provenance comparison
    nih_csv = root / "outputs/localhost_bundle/phase1/densenet121/seed_100/faithfulness/deletion_scores_all_baselines.csv"
    recomputed = {}
    if nih_csv.is_file():
        df = pd.read_csv(nih_csv).copy()
        df["patient_id"] = df["patient_id"].astype(str)
        df["log1p_scans"] = np.log1p(df.groupby("patient_id")["image_id"].transform("count").astype(float))
        sex_clean = df["sex"].astype(str).str.strip().str.title()
        df["is_female"] = np.where(sex_clean == "Female", 1.0, np.where(sex_clean == "Male", 0.0, np.nan))
        for c in ("is_zero_map", "age", "label", "prob"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        sub = df.dropna(subset=["is_zero_map", "is_female", "age", "log1p_scans", "label", "prob", "patient_id"]).copy()
        y = (sub["is_zero_map"].to_numpy(dtype=float) > 0.5).astype(float)
        clusters = sub["patient_id"].to_numpy()

        specs = {
            "adjusted_with_prob": ["is_female", "age", "log1p_scans", "label", "prob"],
            "adjusted_no_prob": ["is_female", "age", "log1p_scans", "label"],
            "unadjusted_sex_only": ["is_female"],
        }
        for name, cols in specs.items():
            X = np.column_stack([np.ones(len(sub)), sub[cols].to_numpy(dtype=float)])
            b, se = fit_clustered_logit_irls(X, y, clusters)
            recomputed[name] = {
                "n_images": int(len(sub)),
                "n_patients": int(sub["patient_id"].nunique()),
                "or": float(np.exp(b[1])),
                "ci95_low": float(np.exp(b[1] - 1.96 * se[1])),
                "ci95_high": float(np.exp(b[1] + 1.96 * se[1])),
                "p_value": float(2.0 * norm.sf(abs(b[1] / se[1]))),
            }

    return {
        "prior_candidate_files": prior_files[:50],
        "current_audit_nih_or": current_nih_or,
        "recomputed_nih_seed100_or_specs": recomputed,
    }

def nih_decile_interaction(root: Path) -> dict:
    nih_csv = root / "outputs/localhost_bundle/phase1/densenet121/seed_100/faithfulness/deletion_scores_all_baselines.csv"
    if not nih_csv.is_file():
        return {"status": "missing_nih_csv", "path": str(nih_csv)}

    df = pd.read_csv(nih_csv).copy()
    df["patient_id"] = df["patient_id"].astype(str)
    df["prob"] = pd.to_numeric(df["prob"], errors="coerce")
    df["is_zero_map"] = pd.to_numeric(df["is_zero_map"], errors="coerce")
    df = df.dropna(subset=["prob", "mean_delta_f_s100", "blur_delta_f_s100", "patient_id"]).copy()
    df["prob_decile"] = pd.qcut(df["prob"], 10, labels=False, duplicates="drop")

    long_rows = []
    for base, col in [("mean_zero", "mean_delta_f_s100"), ("gaussian_blur", "blur_delta_f_s100")]:
        tmp = df[["patient_id", "prob_decile", "is_zero_map", col]].copy()
        tmp["baseline_is_blur"] = 1.0 if base == "gaussian_blur" else 0.0
        tmp["delta_f"] = pd.to_numeric(tmp[col], errors="coerce")
        long_rows.append(tmp)

    long_df = pd.concat(long_rows, ignore_index=True).dropna(subset=["delta_f"])
    deciles = sorted(long_df["prob_decile"].unique())
    base_dec = deciles[0]

    # Build design matrix: intercept + baseline_is_blur + decile dummies + decile*baseline_is_blur
    cols = ["baseline_is_blur"]
    X_parts = [np.ones(len(long_df)), long_df["baseline_is_blur"].to_numpy(dtype=float)]
    for d in deciles:
        if d == base_dec:
            continue
        ind = (long_df["prob_decile"] == d).to_numpy(dtype=float)
        inter = ind * long_df["baseline_is_blur"].to_numpy(dtype=float)
        X_parts.extend([ind, inter])
        cols.extend([f"decile_{d}", f"decile_{d}_x_blur"])

    X = np.column_stack(X_parts)
    y = long_df["delta_f"].to_numpy(dtype=float)
    clusters = long_df["patient_id"].to_numpy()
    beta, se = fit_clustered_ols(X, y, clusters)

    # Joint Wald test on interaction terms
    inter_idx = [1 + 2 * i for i in range(1, len(deciles))]
    bread = np.linalg.inv(X.T @ X + 1e-12 * np.eye(X.shape[1]))
    resid = y - X @ beta
    score = X * resid[:, None]
    uniq, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq)
    meat = np.zeros((X.shape[1], X.shape[1]), dtype=float)
    for g in range(G):
        sg = score[inv == g].sum(axis=0)
        meat += np.outer(sg, sg)
    cov = (G / max(G - 1, 1)) * ((len(y) - 1) / max(len(y) - X.shape[1], 1)) * (bread @ meat @ bread)
    b_int = beta[inter_idx]
    V_int = cov[np.ix_(inter_idx, inter_idx)]
    wald_chi2 = float(b_int.T @ np.linalg.pinv(V_int) @ b_int)
    wald_p = float(norm.sf(np.sqrt(max(wald_chi2, 0.0))) * 2.0)  # conservative fallback; chi2 below

    from scipy.stats import chi2
    wald_p = float(chi2.sf(wald_chi2, df=len(inter_idx)))

    by_decile = []
    for d in deciles:
        sub_mz = df[df["prob_decile"] == d]
        by_decile.append({
            "decile": int(d),
            "n_images": int(len(sub_mz)),
            "prob_mean": float(sub_mz["prob"].mean()),
            "zero_map_rate": float(sub_mz["is_zero_map"].mean()),
            "mean_zero_delta_f": float(sub_mz["mean_delta_f_s100"].mean()),
            "blur_delta_f": float(sub_mz["blur_delta_f_s100"].mean()),
            "diff_blur_minus_mean_zero": float(sub_mz["blur_delta_f_s100"].mean() - sub_mz["mean_delta_f_s100"].mean()),
        })

    return {
        "base_decile": int(base_dec),
        "n_pooled_rows": int(len(long_df)),
        "n_patients": int(df["patient_id"].nunique()),
        "interaction_wald_chi2": wald_chi2,
        "interaction_df": len(inter_idx),
        "interaction_p_value": wald_p,
        "by_decile": by_decile,
    }

def investigate_resnet_seed2026(root: Path) -> dict:
    paths = {
        42: root / "results/round1_seed42/resnet50/seed_42/deletion_scores.csv",
        100: root / "results/round2a_seed100/resnet50/seed_100/deletion_scores.csv",
        2026: root / "results/round2b_seed2026/resnet50/seed_2026/deletion_scores.csv",
    }
    stats = {}
    for seed, p in paths.items():
        if not p.is_file():
            stats[seed] = {"status": "missing", "path": str(p)}
            continue
        df = pd.read_csv(p)
        prob = pd.to_numeric(df["prob"], errors="coerce")
        logit = np.log(np.clip(prob, 1e-6, 1 - 1e-6) / np.clip(1 - prob, 1e-6, 1 - 1e-6))
        stats[seed] = {
            "n": int(len(df)),
            "zero_map_rate": float(pd.to_numeric(df["is_zero_map"], errors="coerce").mean()),
            "prob_quantiles": {str(q): float(np.nanquantile(prob, q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)},
            "logit_mean": float(np.nanmean(logit)),
            "logit_std": float(np.nanstd(logit)),
            "nan_prob_count": int(prob.isna().sum()),
            "sex_counts": df["sex"].astype(str).value_counts(dropna=False).to_dict() if "sex" in df.columns else {},
        }
    return stats

def check_overlay_readiness(root: Path) -> dict:
    candidates = list(root.rglob("*overlay*audit*.json"))
    findings = []
    for p in candidates[:10]:
        if ".venv" in p.parts:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            data = {"parse_error": str(e)}
        findings.append({"path": str(p.relative_to(root)), "summary_keys": list(data.keys()) if isinstance(data, dict) else type(data).__name__})
    return {
        "ready_to_render_locally": False,
        "reason": "NIH radiographs unmounted locally; CheXpert CAM array is [200, 7, 7] subset rather than full-test canonical alignment.",
        "audit_files_found": findings,
    }

def search_hyperparams_and_git(root: Path) -> dict:
    meta_path = root / "outputs/regression_audit/resnet50_metadata_recovery.json"
    extra_hits = []
    patterns = re.compile(r"(optimizer|learning_rate|\blr\b|weight_decay|scheduler|bce|loss|epochs|batch_size)", re.I)

    if meta_path.is_file():
        ledger = json.loads(meta_path.read_text(encoding="utf-8"))
        for rec in ledger.get("records", []):
            if rec.get("arch") != "resnet50" or rec.get("seed") not in (42, 100):
                continue
            for rel in rec.get("extra_candidate_files", []):
                fp = root / rel
                if not fp.is_file() or fp.stat().st_size > 2_000_000:
                    continue
                try:
                    txt = fp.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                matches = [line.strip() for line in txt.splitlines() if patterns.search(line)][:8]
                if matches:
                    extra_hits.append({"seed": rec["seed"], "file": rel, "matches": matches})

    git_hits = []
    try:
        proc = subprocess.run(
            ["git", "log", "-n", "15", "--oneline", "--", "*resnet*", "*metadata*", "*train*"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
        )
        git_hits = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    except Exception as e:
        git_hits = [f"git_error: {e}"]

    return {
        "local_extra_candidate_matches": extra_hits,
        "recent_git_commits": git_hits,
        "external_recovery_needed_if_empty": [
            "Kaggle kernel output/logs for ResNet-50 CheXpert seeds 42 and 100",
            "Google Colab / Google Drive checkpoint directories",
            "GitHub Actions / experiment tracker exports (W&B, MLflow, if any)",
        ],
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--out-dir", default="outputs/regression_audit/next_five_steps")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "1_nih_or_reconciliation": reconcile_nih_ors(root),
        "2_nih_decile_interaction": nih_decile_interaction(root),
        "3_overlay_readiness": check_overlay_readiness(root),
        "4_resnet50_seed2026_anomaly": investigate_resnet_seed2026(root),
        "5_resnet50_seed42_100_hyperparams": search_hyperparams_and_git(root),
    }
    out_path = out_dir / "next_five_steps_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("NIH OR specs:", json.dumps(report["1_nih_or_reconciliation"]["recomputed_nih_seed100_or_specs"], indent=2))
    inter = report["2_nih_decile_interaction"]
    print("NIH decile interaction:", inter.get("interaction_wald_chi2"), "df=", inter.get("interaction_df"), "p=", inter.get("interaction_p_value"))
    print("ResNet-50 anomaly stats:", json.dumps(report["4_resnet50_seed2026_anomaly"], indent=2))
    print("ResNet-50 seed 42/100 local hits:", len(report["5_resnet50_seed42_100_hyperparams"]["local_extra_candidate_matches"]))

if __name__ == "__main__":
    main()

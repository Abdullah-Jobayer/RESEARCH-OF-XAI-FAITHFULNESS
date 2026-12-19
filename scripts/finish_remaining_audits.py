import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

RUN_DIRS = {
    42: "results/round1_seed42/resnet50/seed_42",
    100: "results/round2a_seed100/resnet50/seed_100",
    2026: "results/round2b_seed2026/resnet50/seed_2026",
}

def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(y_true[mask])))
    return float(ece)

def forensic_resnet_seed2026(root: Path) -> dict:
    out = {}
    for seed, rel in RUN_DIRS.items():
        d = root / rel
        csv_path = d / "deletion_scores.csv"
        cam_path = d / "test_gradcam_7x7.npy"
        entry = {"dir": rel, "files": sorted(p.name for p in d.iterdir()) if d.is_dir() else []}
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            entry["columns"] = list(df.columns)
            entry["n_rows"] = int(len(df))
            if {"prob", "label"}.issubset(df.columns):
                p = pd.to_numeric(df["prob"], errors="coerce").to_numpy(dtype=float)
                y = pd.to_numeric(df["label"], errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(p) & np.isfinite(y)
                p_v, y_v = p[valid], y[valid]
                entry["prob_mean"] = float(np.mean(p_v))
                entry["label_mean"] = float(np.mean(y_v))
                entry["brier"] = float(np.mean((p_v - y_v) ** 2))
                entry["ece_10bin"] = compute_ece(y_v, p_v, 10)
                entry["corr_prob_label"] = float(np.corrcoef(p_v, y_v)[0, 1]) if len(p_v) > 1 else None
            if "is_zero_map" in df.columns:
                z = pd.to_numeric(df["is_zero_map"], errors="coerce")
                entry["zero_map_rate"] = float(z.mean())
                if "prob" in df.columns:
                    p = pd.to_numeric(df["prob"], errors="coerce")
                    entry["prob_mean_zero_map_1"] = float(p[z == 1].mean()) if (z == 1).any() else None
                    entry["prob_mean_zero_map_0"] = float(p[z == 0].mean()) if (z == 0).any() else None
        if cam_path.is_file():
            arr = np.load(cam_path, mmap_mode="r")
            sample = np.asarray(arr[: min(2000, len(arr))], dtype=np.float32)
            entry["cam_shape"] = list(arr.shape)
            entry["cam_sample_max"] = float(np.max(sample))
            entry["cam_sample_zero_frac"] = float(np.mean(sample <= 1e-8))
        out[seed] = entry
    return out

def overlay_preflight_and_guard(root: Path, image_root: str | None) -> dict:
    img_dir = Path(image_root) if image_root else None
    checks = []
    for seed, rel in RUN_DIRS.items():
        d = root / rel
        cam_path = d / "test_gradcam_7x7.npy"
        csv_path = d / "deletion_scores.csv"
        cam_ok = cam_path.is_file()
        cam_shape = list(np.load(cam_path, mmap_mode="r").shape) if cam_ok else None
        rows = len(pd.read_csv(csv_path)) if csv_path.is_file() else None
        aligned = (cam_shape is not None and rows is not None and cam_shape[0] == rows)
        mounted_exists = bool(img_dir and img_dir.is_dir())
        checks.append({
            "seed": seed,
            "cam_exists": cam_ok,
            "cam_shape": cam_shape,
            "csv_rows": rows,
            "row_count_aligned": aligned,
            "image_root_mounted": mounted_exists,
            "ready_to_render": bool(aligned and mounted_exists),
        })
    return {
        "image_root": image_root,
        "runs": checks,
        "note": "Pass --image-root <mounted_radiograph_dir> once radiographs are mounted; verify exact image_id order before saving manuscript figures.",
    }

def external_hyperparam_check(root: Path) -> dict:
    # Check git history and any local references to Kaggle/Colab/Drive/W&B configs
    hits = []
    for p in root.rglob("*"):
        if not p.is_file() or ".venv" in p.parts or p.stat().st_size > 500_000:
            continue
        if p.suffix.lower() in {".json", ".yaml", ".yml", ".toml", ".md", ".txt"}:
            name_l = p.name.lower()
            if any(k in name_l for k in ("kaggle", "colab", "wandb", "config", "hparams", "metadata", "manifest")):
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if "resnet50" in txt.lower() and ("42" in txt or "100" in txt):
                    hits.append(str(p.relative_to(root)))
    git_log = ""
    try:
        proc = subprocess.run(
            ["git", "log", "-n", "10", "--stat", "--", "results/", "outputs/localhost_bundle/requirement2/"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=15,
        )
        git_log = proc.stdout.strip()
    except Exception as e:
        git_log = f"git_error: {e}"
    return {
        "local_config_or_tracker_hits": hits[:30],
        "recent_results_metadata_git_log": git_log,
        "conclusion": "If no external Kaggle/Colab/Drive logs exist, keep seeds 42 and 100 hyperparameters documented as unrecoverable.",
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--out", default="outputs/regression_audit/remaining_items_audit.json")
    args = parser.parse_args()

    root = Path(args.root)
    report = {
        "resnet50_seed2026_forensics": forensic_resnet_seed2026(root),
        "overlay_preflight": overlay_preflight_and_guard(root, args.image_root),
        "external_hyperparam_check": external_hyperparam_check(root),
    }
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(report["resnet50_seed2026_forensics"], indent=2))
    print("Overlay ready flags:", [(r["seed"], r["row_count_aligned"], r["ready_to_render"]) for r in report["overlay_preflight"]["runs"]])
    print("External config hits:", len(report["external_hyperparam_check"]["local_config_or_tracker_hits"]))

if __name__ == "__main__":
    main()

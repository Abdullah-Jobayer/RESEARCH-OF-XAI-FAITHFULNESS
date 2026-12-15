import argparse
import json
import shutil
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.faithfulness.deletion import run_statistics


def aggregate_summaries(eval_root: Path) -> pd.DataFrame:
    rows = []
    for arch in ["densenet121", "resnet50"]:
        for seed in [42, 100, 2026]:
            s_path = eval_root / arch / f"seed_{seed}" / "chexpert_replication_summary.json"
            if not s_path.exists():
                print(f"Warning: missing {s_path}", flush=True)
                continue
            data = json.loads(s_path.read_text(encoding="utf-8"))
            by_sex = data.get("zero_map_rate_by_sex", {})
            rows.append({
                "arch": data.get("arch", arch),
                "seed": data.get("seed", seed),
                "n_test": data.get("n_test"),
                "auroc": data.get("auroc"),
                "brier": data.get("brier"),
                "zero_map_pooled": data.get("zero_map_rate_pooled"),
                "zero_map_female": by_sex.get("Female"),
                "zero_map_male": by_sex.get("Male"),
                "delta_f_mean_zero": data.get("delta_f_mean_zero"),
                "delta_f_gaussian_blur": data.get("delta_f_gaussian_blur"),
            })
    df = pd.DataFrame(rows)
    out_csv = eval_root / "chexpert_all_6_summary.csv"
    df.to_csv(out_csv, index=False)
    print("\n=== All 6 CheXpert Replication Runs ===")
    print(df.to_string(index=False))
    print(f"\nSaved aggregated table to: {out_csv}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="densenet121", choices=["densenet121", "resnet50"])
    ap.add_argument("--seed", type=int, default=42, choices=[42, 100, 2026])
    ap.add_argument("--baseline", default="mean_zero", choices=["mean_zero", "gaussian_blur"])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    eval_root = PROJECT_ROOT / "outputs" / "chexpert_eval"
    aggregate_summaries(eval_root)

    src_csv = eval_root / args.arch / f"seed_{args.seed}" / "deletion_scores.csv"
    assert src_csv.exists(), f"Missing {src_csv}"

    faith_dir = PROJECT_ROOT / "outputs" / "faithfulness"
    faith_dir.mkdir(parents=True, exist_ok=True)
    dst_csv = faith_dir / "deletion_scores.csv"

    df = pd.read_csv(src_csv)
    if args.baseline == "gaussian_blur":
        df["gradcam_del_auc"] = df["gradcam_del_auc_blur"]
        df["random_del_auc"] = df["random_del_auc_blur"]
        df["faithfulness_gain"] = df["faithfulness_gain_blur"]
        df["gradcam_drop_30"] = df["gradcam_drop_30_blur"]
        df.to_csv(dst_csv, index=False)
        print(f"\nLoaded {src_csv} with GAUSSIAN BLUR columns into {dst_csv}")
    else:
        shutil.copy2(src_csv, dst_csv)
        print(f"\nCopied {src_csv} (MEAN-0.0 baseline) into {dst_csv}")

    run_statistics(n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()

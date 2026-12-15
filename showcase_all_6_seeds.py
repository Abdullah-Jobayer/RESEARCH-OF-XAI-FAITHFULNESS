from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ARCHITECTURES = ("densenet121", "resnet50")
SEEDS = (42, 100, 2026)


def discover_seed_dirs(results_root: Path) -> dict[tuple[str, int], Path]:
    found: dict[tuple[str, int], Path] = {}
    if not results_root.exists():
        return found

    for arch in ARCHITECTURES:
        for seed in SEEDS:
            target_rel = Path(arch) / f"seed_{seed}"
            candidates: list[Path] = []
            direct = results_root / target_rel
            if direct.is_dir():
                candidates.append(direct)
            for sub in sorted(results_root.iterdir()):
                if sub.is_dir():
                    nested = sub / target_rel
                    if nested.is_dir():
                        candidates.append(nested)
            if candidates:
                found[(arch, seed)] = max(candidates, key=lambda p: p.stat().st_mtime)
    return found


def load_seed_record(arch: str, seed: int, seed_dir: Path | None) -> dict:
    row: dict[str, object] = {
        "arch": arch,
        "seed": seed,
        "status": "MISSING",
        "folder": str(seed_dir) if seed_dir else "",
        "n_test": np.nan,
        "n_nonzero_cam": np.nan,
        "zero_map_rate": np.nan,
        "threshold_used": np.nan,
        "auroc": np.nan,
        "brier": np.nan,
        "delta_f_mean_zero": np.nan,
        "delta_f_gaussian_blur": np.nan,
        "has_cam_npy": False,
        "json_file": "",
    }
    if seed_dir is None or not seed_dir.is_dir():
        return row

    summary_data: dict = {}
    for jf in sorted(seed_dir.glob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                row["json_file"] = jf.name
                summary_data = data
                break
        except Exception:
            continue

    row["has_cam_npy"] = any(seed_dir.glob("*cam*.npy"))
    row["status"] = "OK" if summary_data else "INCOMPLETE (no JSON)"

    def pick(*keys: str):
        for k in keys:
            if k in summary_data and summary_data[k] is not None:
                return summary_data[k]
            if isinstance(summary_data.get("metrics"), dict) and k in summary_data["metrics"]:
                return summary_data["metrics"][k]
        return np.nan

    for col, keys in [
        ("n_test", ("n_test", "test_n")),
        ("n_nonzero_cam", ("n_nonzero_cam", "nonzero_cam_count")),
        ("zero_map_rate", ("zero_map_rate_pooled", "zero_map_rate")),
        ("threshold_used", ("threshold_used", "val_threshold", "threshold")),
        ("auroc", ("auroc", "val_auroc", "test_auroc")),
        ("brier", ("brier", "brier_score")),
        ("delta_f_mean_zero", ("delta_f_mean_zero", "del_auc_diff_mean_zero")),
        ("delta_f_gaussian_blur", ("delta_f_gaussian_blur", "del_auc_diff_gaussian_blur")),
    ]:
        val = pick(*keys)
        try:
            row[col] = int(val) if col in ("n_test", "n_nonzero_cam") else float(val)
        except (TypeError, ValueError):
            row[col] = np.nan

    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Showcase all 6 CheXpert evaluation runs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--export-dir", type=Path, default=Path("results/showcase_summary"))
    args = parser.parse_args()

    found = discover_seed_dirs(args.results_dir)
    records = [
        load_seed_record(arch, seed, found.get((arch, seed)))
        for arch in ARCHITECTURES
        for seed in SEEDS
    ]
    df = pd.DataFrame(records)

    present_count = int((df["status"] == "OK").sum())
    print(f"\n=== CheXpert 6-Seed Evaluation Showcase ({present_count}/6 OK) ===")
    display_cols = [
        "arch", "seed", "status", "n_test", "n_nonzero_cam",
        "zero_map_rate", "threshold_used", "auroc", "brier",
        "delta_f_mean_zero", "delta_f_gaussian_blur", "has_cam_npy",
    ]
    print(df[display_cols].to_string(index=False))

    ok_df = df[df["status"] == "OK"].copy()
    agg_df = pd.DataFrame()
    if not ok_df.empty:
        metric_cols = [
            c for c in [
                "zero_map_rate", "threshold_used", "auroc", "brier",
                "delta_f_mean_zero", "delta_f_gaussian_blur",
            ]
            if ok_df[c].notna().any()
        ]
        agg_df = ok_df.groupby("arch", sort=False)[metric_cols].agg(["mean", "std"])
        print("\n=== Cross-Seed Summary (Mean ± Std Across Available Seeds) ===")
        for arch in ARCHITECTURES:
            sub = ok_df[ok_df["arch"] == arch]
            if sub.empty:
                print(f"- {arch}: 0/3 seeds available")
                continue
            parts = [f"{len(sub)}/3 seeds"]
            for col in metric_cols:
                vals = sub[col].dropna()
                if len(vals) == 1:
                    parts.append(f"{col}={vals.iloc[0]:.4f}")
                elif len(vals) > 1:
                    parts.append(f"{col}={vals.mean():.4f}±{vals.std(ddof=1):.4f}")
            print(f"- {arch}: " + " | ".join(parts))

    args.export_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.export_dir / "all_6_seeds_summary.csv"
    md_out = args.export_dir / "all_6_seeds_summary.md"
    df.to_csv(csv_out, index=False)

    md_lines = [
        f"# CheXpert Frontal Explainability & Faithfulness — 6-Seed Showcase ({present_count}/6 Complete)",
        "",
        "## Per-Seed Runs",
        "",
        df[display_cols].to_markdown(index=False),
    ]
    if not agg_df.empty:
        flat_agg = agg_df.copy()
        flat_agg.columns = [f"{m}_{stat}" for m, stat in flat_agg.columns]
        md_lines.extend([
            "",
            "## Architecture Cross-Seed Aggregates",
            "",
            flat_agg.reset_index().to_markdown(index=False),
        ])
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nExported:\n  - {csv_out}\n  - {md_out}")


if __name__ == "__main__":
    main()

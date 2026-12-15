from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def find_seed_dir(results_root: Path, arch: str, seed: int) -> Path | None:
    rel = Path(arch) / f"seed_{seed}"
    for p in [results_root / rel, *sorted(results_root.glob(f"*/{arch}/seed_{seed}"))]:
        if p.is_dir():
            return p
    return None


def load_per_image_df(sdir: Path) -> pd.DataFrame | None:
    for name in ["test_metrics.csv", "per_image_metrics.csv", "test_predictions.csv", "results.csv"]:
        p = sdir / name
        if p.exists():
            return pd.read_csv(p)
    parquets = list(sdir.glob("*.parquet"))
    if parquets:
        return pd.read_parquet(parquets[0])
    csvs = [f for f in sdir.glob("*.csv") if "summary" not in f.name.lower()]
    return pd.read_csv(csvs[0]) if csvs else None


def tost_paired(diff: np.ndarray, bound: float = 0.010) -> dict:
    diff = diff[~np.isnan(diff)]
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n)
    t1, p1 = stats.ttest_1samp(diff, popmean=-bound, alternative="greater")
    t2, p2 = stats.ttest_1samp(diff, popmean=bound, alternative="less")
    p_tost = float(max(p1, p2))
    ci90_lo, ci90_hi = stats.t.interval(0.90, df=n - 1, loc=mean, scale=se)
    return {
        "n": n,
        "mean_diff": mean,
        "sd_diff": sd,
        "ci90_lo": float(ci90_lo),
        "ci90_hi": float(ci90_hi),
        "p_tost": p_tost,
        "equiv_at_bound": bool(p_tost < 0.05),
    }


def main() -> None:
    root = Path("results")
    diffs_by_metric: dict[str, list[np.ndarray]] = {}

    for seed in (42, 100):
        d_dir = find_seed_dir(root, "densenet121", seed)
        r_dir = find_seed_dir(root, "resnet50", seed)
        if not d_dir or not r_dir:
            print(f"Missing seed={seed} folder for one or both models.")
            continue
        df_d = load_per_image_df(d_dir)
        df_r = load_per_image_df(r_dir)
        if df_d is None or df_r is None:
            print(f"No per-image CSV/parquet found in {d_dir} or {r_dir} (summary JSON only).")
            continue

        candidates = [
            "gradcam_del_auc",
            "gradcam_del_auc_blur",
            "gradcam_drop_30",
            "gradcam_drop_30_blur",
        ]
        for col in candidates:
            if col in df_d.columns and col in df_r.columns and len(df_d) == len(df_r):
                d = (df_d[col].to_numpy(dtype=float) - df_r[col].to_numpy(dtype=float))
                diffs_by_metric.setdefault(col, []).append(d)
                print(f"Seed {seed} | {col}: n={len(d)}, mean_diff={np.nanmean(d):.5f}, sd_diff={np.nanstd(d, ddof=1):.5f}")

    for col, arr_list in diffs_by_metric.items():
        pooled = np.concatenate(arr_list)
        for bound in (0.010, 0.020, 0.050):
            res = tost_paired(pooled, bound=bound)
            print(
                f"Pooled (seeds 42+100) | {col} | bound=±{bound:.3f}: "
                f"mean={res['mean_diff']:+.5f}, 90% CI=[{res['ci90_lo']:+.5f}, {res['ci90_hi']:+.5f}], "
                f"p_TOST={res['p_tost']:.4g}, equiv={res['equiv_at_bound']}"
            )


if __name__ == "__main__":
    main()

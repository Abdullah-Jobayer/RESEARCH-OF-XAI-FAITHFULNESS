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


def tost_paired(diff: np.ndarray, bound: float = 0.010) -> dict:
    diff = diff[~np.isnan(diff)]
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n)
    _, p1 = stats.ttest_1samp(diff, popmean=-bound, alternative="greater")
    _, p2 = stats.ttest_1samp(diff, popmean=bound, alternative="less")
    p_tost = float(max(p1, p2))
    ci90_lo, ci90_hi = stats.t.interval(0.90, df=n - 1, loc=mean, scale=se)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci90": (float(ci90_lo), float(ci90_hi)),
        "p_tost": p_tost,
        "equiv": bool(p_tost < 0.05),
    }


def main() -> None:
    root = Path("results")
    cols_to_check = [
        "faithfulness_gain",
        "faithfulness_gain_blur",
        "gradcam_drop_30",
        "gradcam_drop_30_blur",
    ]
    pooled_all: dict[str, list[np.ndarray]] = {c: [] for c in cols_to_check}
    pooled_dnz: dict[str, list[np.ndarray]] = {c: [] for c in cols_to_check}

    for seed in (42, 100):
        d_dir = find_seed_dir(root, "densenet121", seed)
        r_dir = find_seed_dir(root, "resnet50", seed)
        df_d = pd.read_csv([f for f in d_dir.glob("*.csv") if "summary" not in f.name.lower()][0])
        df_r = pd.read_csv([f for f in r_dir.glob("*.csv") if "summary" not in f.name.lower()][0])

        if "image_id" in df_d.columns and "image_id" in df_r.columns:
            df_r = df_r.set_index("image_id").reindex(df_d["image_id"]).reset_index()

        nz_d = ~df_d["is_zero_map"].astype(bool).to_numpy()
        nz_r = ~df_r["is_zero_map"].astype(bool).to_numpy()
        dnz = nz_d & nz_r
        print(f"Seed {seed}: total={len(df_d)}, double-nonzero={dnz.sum()} ({dnz.mean():.4f})")

        for col in cols_to_check:
            diff = df_d[col].to_numpy(dtype=float) - df_r[col].to_numpy(dtype=float)
            pooled_all[col].append(diff)
            pooled_dnz[col].append(diff[dnz])
            print(
                f"  {col}: all_mean={np.nanmean(diff):+.5f} | "
                f"double_nz_mean={np.nanmean(diff[dnz]):+.5f} (sd={np.nanstd(diff[dnz], ddof=1):.5f})"
            )

    for scope_label, bucket in [("ALL_IMAGES (n=58,062)", pooled_all), ("DOUBLE_NONZERO (n=7,135)", pooled_dnz)]:
        print(f"\n=== Pooled TOST (Seeds 42 + 100) — {scope_label} ===")
        for col, arrs in bucket.items():
            combined = np.concatenate(arrs)
            for bound in (0.010, 0.020):
                res = tost_paired(combined, bound=bound)
                print(
                    f"  {col} [±{bound:.3f}]: n={res['n']}, mean={res['mean']:+.5f}, "
                    f"90% CI=[{res['ci90'][0]:+.5f}, {res['ci90'][1]:+.5f}], "
                    f"p_TOST={res['p_tost']:.4g}, equiv={res['equiv']}"
                )


if __name__ == "__main__":
    main()

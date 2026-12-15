import json
from pathlib import Path
import numpy as np
import pandas as pd


def find_seed_dir(results_root: Path, arch: str, seed: int) -> Path | None:
    rel = Path(arch) / f"seed_{seed}"
    for p in [results_root / rel, *sorted(results_root.glob(f"*/{arch}/seed_{seed}"))]:
        if p.is_dir():
            return p
    return None


def main() -> None:
    root = Path("results")
    print("=== ResNet-50 Seed Comparison (42, 100, 2026) ===")
    cams: dict[int, np.ndarray] = {}
    for seed in (42, 100, 2026):
        sdir = find_seed_dir(root, "resnet50", seed)
        if not sdir:
            print(f"seed={seed}: folder not found")
            continue
        meta_files = list(sdir.glob("*metadata*.json")) + list(sdir.glob("*summary*.json"))
        for mf in meta_files:
            print(f"[seed={seed} | {mf.name}]")
            try:
                print(json.dumps(json.loads(mf.read_text(encoding="utf-8")), indent=2)[:1200])
            except Exception as exc:
                print("  Could not parse JSON:", exc)
        cam_path = sdir / "test_gradcam_7x7.npy"
        if cam_path.exists():
            arr = np.load(cam_path)
            cams[seed] = arr
            max_per_img = arr.reshape(len(arr), -1).max(axis=1)
            nz = max_per_img > 1e-8
            print(
                f"seed={seed} CAM shape={arr.shape} | nonzero={nz.sum()}/{len(arr)} "
                f"({nz.mean():.4f}) | mean_max_all={max_per_img.mean():.4f} | "
                f"mean_max_nz={max_per_img[nz].mean() if nz.any() else float('nan'):.4f}\n"
            )

    if 42 in cams and 2026 in cams:
        a42 = cams[42].reshape(len(cams[42]), -1)
        a2026 = cams[2026].reshape(len(cams[2026]), -1)
        both_nz = (a42.max(axis=1) > 1e-8) & (a2026.max(axis=1) > 1e-8)
        corrs = []
        for i in np.where(both_nz)[0][:2000]:
            x, y = a42[i], a2026[i]
            if x.std() > 1e-8 and y.std() > 1e-8:
                corrs.append(np.corrcoef(x, y)[0, 1])
        print(
            f"Shared non-zero images (seed 42 & 2026): {both_nz.sum()} | "
            f"mean spatial corr (up to 2000 imgs): {np.mean(corrs) if corrs else float('nan'):.4f}"
        )


if __name__ == "__main__":
    main()

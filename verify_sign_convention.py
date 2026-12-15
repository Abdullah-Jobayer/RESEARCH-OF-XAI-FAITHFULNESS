from pathlib import Path
import numpy as np
import pandas as pd

script_path = Path("run_chexpert_gradcam_faithfulness.py")
if script_path.exists():
    for idx, line in enumerate(script_path.read_text(encoding="utf-8").splitlines(), 1):
        if "faithfulness_gain" in line or "random_del_auc" in line:
            print(f"{idx}: {line}")

root = Path("results")

def find_seed_dir(arch: str, seed: int) -> Path | None:
    rel = Path(arch) / f"seed_{seed}"
    for p in [root / rel, *sorted(root.glob(f"*/{arch}/seed_{seed}"))]:
        if p.is_dir():
            return p
    return None

for seed in (42, 100):
    df_d = pd.read_csv([f for f in find_seed_dir("densenet121", seed).glob("*.csv") if "summary" not in f.name.lower()][0])
    df_r = pd.read_csv([f for f in find_seed_dir("resnet50", seed).glob("*.csv") if "summary" not in f.name.lower()][0])
    if "image_id" in df_d.columns and "image_id" in df_r.columns:
        df_r = df_r.set_index("image_id").reindex(df_d["image_id"]).reset_index()

    dnz = (~df_d["is_zero_map"].astype(bool).to_numpy()) & (~df_r["is_zero_map"].astype(bool).to_numpy())
    print(f"\n=== Seed {seed} (Double-Non-Zero n={dnz.sum()}) ===")
    for name, sub in [("densenet121", df_d[dnz]), ("resnet50", df_r[dnz])]:
        print(
            f"  {name:11s} | faithfulness_gain={sub['faithfulness_gain'].mean():+.5f} | "
            f"faithfulness_gain_blur={sub['faithfulness_gain_blur'].mean():+.5f} | "
            f"gradcam_drop_30={sub['gradcam_drop_30'].mean():+.5f} | "
            f"random_del_auc={sub['random_del_auc'].mean():+.5f}"
        )
    print(
        f"  DIFF (DenseNet - ResNet) | faithfulness_gain={(df_d.loc[dnz, 'faithfulness_gain'].mean() - df_r.loc[dnz, 'faithfulness_gain'].mean()):+.5f} | "
        f"faithfulness_gain_blur={(df_d.loc[dnz, 'faithfulness_gain_blur'].mean() - df_r.loc[dnz, 'faithfulness_gain_blur'].mean()):+.5f}"
    )

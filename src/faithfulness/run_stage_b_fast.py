print("BOOTING STAGE B (DIRECTML FORWARD-ONLY) + STAGE C...", flush=True)
import gc
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.faithfulness.run_phase1_pipeline as pipe
from src.models.densenet121 import build_densenet121


def get_forward_device() -> tuple[torch.device, str, int]:
    try:
        import torch_directml
        dml = torch_directml.device()
        print("Warming up DirectML forward-only shaders (takes ~20-40s once)...", flush=True)
        m = build_densenet121(False, 1).to(dml).eval()
        x = torch.randn(64, 3, 224, 224, device=dml)
        with torch.no_grad():
            _ = m(x)
            t0 = time.time()
            for _ in range(10):
                _ = m(x)
            dt = time.time() - t0
        del m, x
        gc.collect()
        est_min_per_ckpt = (dt / 10.0) * (10800 / 32) * 38 / 60.0
        print(f"[OK] DirectML forward-only verified | 10x64 passes={dt:.2f}s | Est. ~{est_min_per_ckpt:.1f} min/checkpoint", flush=True)
        return dml, "DirectML GPU (forward-only, batch=32x2)", 32
    except Exception as e:
        n_threads = max(1, (os.cpu_count() or 4) - 1)
        torch.set_num_threads(n_threads)
        print(f"[WARN] DirectML unavailable ({e}); using CPU ({n_threads} threads)", flush=True)
        return torch.device("cpu"), f"CPU ({n_threads} threads)", 32


def fast_stage_b(imgs_u8: np.ndarray, device: torch.device, batch_size: int) -> None:
    print("\n================ STAGE B: DUAL-BASELINE DELETION FAITHFULNESS ================", flush=True)
    n_test = len(imgs_u8)
    rand_orders = pipe.precompute_random_orders(n_test, pipe.DEL_SEEDS)

    for seed in pipe.SEEDS:
        dn_idx = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/densenet121/seed_{seed}/explainability/test_gradcam_index.csv")
        rn_idx = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/resnet50/seed_{seed}/explainability/test_gradcam_index.csv")
        union_active = np.where((dn_idx["is_zero_map"].to_numpy() == 0) | (rn_idx["is_zero_map"].to_numpy() == 0))[0]
        print(f"\n[Seed {seed}] Active images (at least one non-zero CAM): {len(union_active)}/{n_test} (both zero: {n_test - len(union_active)})", flush=True)

        for arch in pipe.ARCHS:
            seed_dir = PROJECT_ROOT / "outputs" / "phase1" / arch / f"seed_{seed}"
            faith_dir = seed_dir / "faithfulness"
            faith_dir.mkdir(parents=True, exist_ok=True)
            out_csv = faith_dir / "deletion_scores_all_baselines.csv"
            curve_csv = faith_dir / "deletion_curves_summary.csv"
            if out_csv.exists() and curve_csv.exists():
                print(f"[SKIP] {arch} seed={seed} deletion scores already exist.", flush=True)
                continue

            meta = json.loads((seed_dir / "run_metadata.json").read_text(encoding="utf-8"))
            ckpt_path = PROJECT_ROOT / meta["checkpoint_path"]
            cams = np.load(seed_dir / "explainability/test_gradcam_7x7.npy")
            base_df = pd.read_csv(seed_dir / "explainability/test_gradcam_index.csv")
            model = pipe.build_model(arch, ckpt_path, device)

            rec = {k: [] for k in ["mean_cam_auc", "blur_cam_auc", "mean_drop_30", "blur_drop_30", "ood_shift_mean", "ood_shift_blur"]}
            for ds in pipe.DEL_SEEDS:
                rec[f"mean_rand_auc_s{ds}"] = []
                rec[f"blur_rand_auc_s{ds}"] = []

            sum_mean_cam = np.zeros(len(pipe.FRACTIONS), dtype=np.float64)
            sum_blur_cam = np.zeros(len(pipe.FRACTIONS), dtype=np.float64)
            sum_mean_rand = np.zeros(len(pipe.FRACTIONS), dtype=np.float64)
            sum_blur_rand = np.zeros(len(pipe.FRACTIONS), dtype=np.float64)
            nz_weight_total = 0

            with torch.no_grad():
                for offset in tqdm(range(0, len(union_active), batch_size), desc=f"Deletion {arch} s={seed}", file=sys.stdout, mininterval=2.0):
                    b_idx = union_active[offset : offset + batch_size]
                    b = len(b_idx)

                    images_cpu = pipe.batch_to_norm_tensor(imgs_u8[b_idx])
                    blurred_cpu = TF.gaussian_blur(images_cpu, kernel_size=[21, 21], sigma=[10.0, 10.0])
                    images_d = images_cpu.to(device)
                    blurred_d = blurred_cpu.to(device)

                    p0_zero = torch.sigmoid(model(torch.cat([images_d, torch.zeros_like(images_d)], dim=0)).squeeze(1)).cpu().numpy()
                    p0, p_zero = p0_zero[:b], p0_zero[b:]
                    p_blur100 = torch.sigmoid(model(blurred_d).squeeze(1)).cpu().numpy()

                    cam_orders = np.argsort(-cams[b_idx].reshape(b, -1), axis=1)
                    cam_masks = pipe.orders_to_masks(cam_orders, image_size=224)

                    m_cam_probs = np.zeros((b, len(pipe.FRACTIONS)), dtype=np.float32)
                    b_cam_probs = np.zeros((b, len(pipe.FRACTIONS)), dtype=np.float32)
                    m_cam_probs[:, 0] = p0
                    b_cam_probs[:, 0] = p0
                    m_cam_probs[:, -1] = p_zero
                    b_cam_probs[:, -1] = p_blur100

                    for s_idx in range(1, len(pipe.FRACTIONS) - 1):
                        m = cam_masks[:, s_idx].to(device)
                        both = torch.cat([images_d * m, images_d * m + blurred_d * (1.0 - m)], dim=0)
                        bp = torch.sigmoid(model(both).squeeze(1)).cpu().numpy()
                        m_cam_probs[:, s_idx] = bp[:b]
                        b_cam_probs[:, s_idx] = bp[b:]

                    rec["mean_cam_auc"].extend(pipe.compute_auc(m_cam_probs, pipe.FRAC_ARR).tolist())
                    rec["blur_cam_auc"].extend(pipe.compute_auc(b_cam_probs, pipe.FRAC_ARR).tolist())
                    rec["mean_drop_30"].extend((p0 - m_cam_probs[:, 3]).tolist())
                    rec["blur_drop_30"].extend((p0 - b_cam_probs[:, 3]).tolist())
                    rec["ood_shift_mean"].extend((p_zero - p0).tolist())
                    rec["ood_shift_blur"].extend((p_blur100 - p0).tolist())

                    nz_mask = (base_df.loc[b_idx, "is_zero_map"].to_numpy() == 0)
                    if nz_mask.any():
                        sum_mean_cam += m_cam_probs[nz_mask].sum(axis=0)
                        sum_blur_cam += b_cam_probs[nz_mask].sum(axis=0)
                        nz_weight_total += int(nz_mask.sum())

                    for ds in pipe.DEL_SEEDS:
                        r_masks = pipe.orders_to_masks(rand_orders[ds][b_idx], image_size=224)
                        m_r_probs = np.zeros((b, len(pipe.FRACTIONS)), dtype=np.float32)
                        b_r_probs = np.zeros((b, len(pipe.FRACTIONS)), dtype=np.float32)
                        m_r_probs[:, 0] = p0
                        b_r_probs[:, 0] = p0
                        m_r_probs[:, -1] = p_zero
                        b_r_probs[:, -1] = p_blur100

                        for s_idx in range(1, len(pipe.FRACTIONS) - 1):
                            m = r_masks[:, s_idx].to(device)
                            both = torch.cat([images_d * m, images_d * m + blurred_d * (1.0 - m)], dim=0)
                            bp = torch.sigmoid(model(both).squeeze(1)).cpu().numpy()
                            m_r_probs[:, s_idx] = bp[:b]
                            b_r_probs[:, s_idx] = bp[b:]

                        rec[f"mean_rand_auc_s{ds}"].extend(pipe.compute_auc(m_r_probs, pipe.FRAC_ARR).tolist())
                        rec[f"blur_rand_auc_s{ds}"].extend(pipe.compute_auc(b_r_probs, pipe.FRAC_ARR).tolist())

                        if ds == 42 and nz_mask.any():
                            sum_mean_rand += m_r_probs[nz_mask].sum(axis=0)
                            sum_blur_rand += b_r_probs[nz_mask].sum(axis=0)

            full_out = base_df.copy()
            for col_name, vals in rec.items():
                col_arr = np.full(n_test, np.nan, dtype=np.float64)
                col_arr[union_active] = np.array(vals, dtype=np.float64)
                full_out[col_name] = col_arr

            for ds in pipe.DEL_SEEDS:
                full_out[f"mean_delta_f_s{ds}"] = full_out[f"mean_rand_auc_s{ds}"] - full_out["mean_cam_auc"]
                full_out[f"blur_delta_f_s{ds}"] = full_out[f"blur_rand_auc_s{ds}"] - full_out["blur_cam_auc"]

            full_out.to_csv(out_csv, index=False)
            pd.DataFrame({
                "architecture": arch,
                "seed": seed,
                "deletion_fraction": pipe.FRACTIONS,
                "n_nonzero_images": nz_weight_total,
                "mean_baseline_gradcam_prob": sum_mean_cam / max(nz_weight_total, 1),
                "mean_baseline_random_prob_s42": sum_mean_rand / max(nz_weight_total, 1),
                "blur_baseline_gradcam_prob": sum_blur_cam / max(nz_weight_total, 1),
                "blur_baseline_random_prob_s42": sum_blur_rand / max(nz_weight_total, 1),
            }).to_csv(curve_csv, index=False)
            print(f"[SAVED] {out_csv.as_posix()}", flush=True)
            del model
            gc.collect()


if __name__ == "__main__":
    t0 = time.time()
    del_dev, del_label, del_bs = get_forward_device()
    print(f"Stage B backend: {del_label}", flush=True)
    _, imgs_u8 = pipe.preload_test_images(PROJECT_ROOT / "data/manifests/test_manifest.csv", image_size=224)
    fast_stage_b(imgs_u8, del_dev, del_bs)
    pipe.stage_c_statistical_audit()
    print(f"\nTotal Stage B + C runtime: {(time.time() - t0) / 60.0:.2f} min", flush=True)

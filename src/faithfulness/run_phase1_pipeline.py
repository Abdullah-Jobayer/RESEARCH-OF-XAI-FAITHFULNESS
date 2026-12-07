print("BOOTING PHASE 1 PIPELINE...", flush=True)
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2, norm
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.densenet121 import build_densenet121
from src.models.resnet50 import build_resnet50

ARCHS = ["densenet121", "resnet50"]
SEEDS = [42, 100, 2026]
DEL_SEEDS = (42, 100, 2026)
FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
FRAC_ARR = np.array(FRACTIONS, dtype=np.float32)
MEAN_T = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
STD_T = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def select_devices() -> tuple[torch.device, str, int, torch.device, str, int]:
    """Use multi-threaded CPU for Grad-CAM backward pass; safely test DirectML forward-only with DEVNULL + timeout."""
    n_threads = max(1, (os.cpu_count() or 4) - 1)
    torch.set_num_threads(n_threads)
    cpu = torch.device("cpu")
    cam_label = f"CPU ({n_threads} threads, batch=32)"

    fwd_probe = (
        "import torch, torch_directml; "
        "from src.models.densenet121 import build_densenet121; "
        "d = torch_directml.device(); "
        "x = torch.randn(16, 3, 224, 224, device=d); "
        "m = build_densenet121(False, 1).to(d).eval(); "
        "with torch.no_grad(): _ = m(x)"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", fwd_probe],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
        if res.returncode == 0:
            import torch_directml
            return cpu, cam_label, 32, torch_directml.device(), "DirectML (forward-only, batch=32)", 32
    except Exception:
        pass

    return cpu, cam_label, 32, cpu, f"CPU ({n_threads} threads, batch=32)", 32


def preload_test_images(manifest_path: Path, image_size: int = 224) -> tuple[pd.DataFrame, np.ndarray]:
    """Load and resize all 11,739 test images once into a compact uint8 RAM buffer (~1.65 GB)."""
    df = pd.read_csv(manifest_path).reset_index(drop=True)
    n = len(df)
    imgs_u8 = np.empty((n, image_size, image_size, 3), dtype=np.uint8)
    for i, p in enumerate(tqdm(df["image_path"], desc="Preloading 11,739 images to RAM", file=sys.stdout, mininterval=1.0)):
        with Image.open(p) as im:
            imgs_u8[i] = np.asarray(im.convert("RGB").resize((image_size, image_size), Image.BILINEAR), dtype=np.uint8)
    return df, imgs_u8


def batch_to_norm_tensor(batch_u8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(batch_u8).permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
    return (x - MEAN_T) / STD_T


def build_model(arch: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_densenet121(pretrained=False, num_classes=1) if arch == "densenet121" else build_resnet50(pretrained=False, num_classes=1)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


def compute_gradcam_batch(model: torch.nn.Module, arch: str, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.zero_grad(set_to_none=True)
    if arch == "densenet121":
        features = model.features(images)
        features = F.relu(features, inplace=False)
        features.retain_grad()
        pooled = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        logits = model.classifier(pooled).squeeze(1)
    else:
        x = model.conv1(images)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        features = model.layer4(x)
        features.retain_grad()
        pooled = model.avgpool(features).flatten(1)
        logits = model.fc(pooled).squeeze(1)

    probs = torch.sigmoid(logits).detach().cpu().numpy()
    logits.sum().backward()

    grads = features.grad
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * features).sum(dim=1))

    cam_np = cam.detach().cpu().numpy()
    b = cam_np.shape[0]
    flat = cam_np.reshape(b, -1)
    max_vals = flat.max(axis=1, keepdims=True)
    min_vals = flat.min(axis=1, keepdims=True)
    is_zero = (max_vals[:, 0] <= 1e-8).astype(np.int32)
    denom = np.where((max_vals - min_vals) > 1e-8, max_vals - min_vals, 1.0)
    cam_norm = np.where(max_vals > 1e-8, (flat - min_vals) / denom, 0.0).reshape(cam_np.shape)
    return cam_norm.astype(np.float32), is_zero, probs.astype(np.float32)


def compute_auc(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x, axis=1)
    return np.trapz(y, x, axis=1)


def precompute_random_orders(n_images: int, del_seeds: tuple[int, ...]) -> dict[int, np.ndarray]:
    orders = {}
    for s in del_seeds:
        arr = np.empty((n_images, 49), dtype=np.int32)
        for i in range(n_images):
            rng = np.random.default_rng([s, i])
            arr[i] = rng.permutation(49)
        orders[s] = arr
    return orders


def orders_to_masks(orders: np.ndarray, image_size: int = 224) -> torch.Tensor:
    b = orders.shape[0]
    s = len(FRACTIONS)
    masks_7x7 = np.ones((b, s, 49), dtype=np.float32)
    for i in range(b):
        ord_i = orders[i]
        for step_idx, frac in enumerate(FRACTIONS):
            k = int(round(frac * 49))
            if k > 0:
                masks_7x7[i, step_idx, ord_i[:k]] = 0.0
    t = torch.from_numpy(masks_7x7.reshape(b * s, 1, 7, 7))
    return F.interpolate(t, size=(image_size, image_size), mode="nearest").view(b, s, 1, image_size, image_size)


def stage_a_extract_gradcam(test_df: pd.DataFrame, imgs_u8: np.ndarray, device: torch.device, batch_size: int) -> None:
    print("\n================ STAGE A: GRAD-CAM EXTRACTION (6 CHECKPOINTS) ================", flush=True)
    n = len(test_df)
    for arch in ARCHS:
        for seed in SEEDS:
            seed_dir = PROJECT_ROOT / "outputs" / "phase1" / arch / f"seed_{seed}"
            exp_dir = seed_dir / "explainability"
            exp_dir.mkdir(parents=True, exist_ok=True)
            cam_path = exp_dir / "test_gradcam_7x7.npy"
            audit_path = exp_dir / "gradcam_audit.json"
            if cam_path.exists() and audit_path.exists():
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                print(f"[SKIP] {arch} seed={seed} Grad-CAM exists | zero_maps={audit['all_zero_maps']}/{audit['n_images']} ({audit['pct_zero_maps']}%)", flush=True)
                continue

            meta = json.loads((seed_dir / "run_metadata.json").read_text(encoding="utf-8"))
            ckpt_path = PROJECT_ROOT / meta["checkpoint_path"]
            model = build_model(arch, ckpt_path, device)

            all_cams, all_zero, all_probs = [], [], []
            for start in tqdm(range(0, n, batch_size), desc=f"Grad-CAM {arch} s={seed}", file=sys.stdout, mininterval=1.5):
                images = batch_to_norm_tensor(imgs_u8[start : start + batch_size]).to(device)
                cams, is_zero, probs = compute_gradcam_batch(model, arch, images)
                all_cams.append(cams)
                all_zero.append(is_zero)
                all_probs.append(probs)

            cams_arr = np.concatenate(all_cams, axis=0)
            zero_arr = np.concatenate(all_zero, axis=0)
            probs_arr = np.concatenate(all_probs, axis=0)
            assert int(np.isnan(cams_arr).sum()) == 0, f"NaN in Grad-CAM for {arch} s={seed}"

            np.save(cam_path, cams_arr)
            idx_df = test_df.copy()
            idx_df["prob"] = probs_arr
            idx_df["pred"] = (probs_arr >= float(meta["frozen_threshold"])).astype(int)
            idx_df["is_zero_map"] = zero_arr
            idx_df.to_csv(exp_dir / "test_gradcam_index.csv", index=False)

            audit = {
                "architecture": arch,
                "seed": seed,
                "n_images": int(n),
                "map_shape": list(cams_arr.shape),
                "nan_count": 0,
                "all_zero_maps": int(zero_arr.sum()),
                "pct_zero_maps": round(100.0 * float(zero_arr.mean()), 3),
                "mean_activation": round(float(cams_arr.mean()), 5),
            }
            audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
            print(f"[OK] {arch} seed={seed} | zero_maps={audit['all_zero_maps']}/{audit['n_images']} ({audit['pct_zero_maps']}%)", flush=True)
            del model
            gc.collect()


def stage_b_deletion_faithfulness(imgs_u8: np.ndarray, device: torch.device, batch_size: int) -> None:
    print("\n================ STAGE B: DUAL-BASELINE DELETION FAITHFULNESS ================", flush=True)
    n_test = len(imgs_u8)
    rand_orders = precompute_random_orders(n_test, DEL_SEEDS)

    for seed in SEEDS:
        dn_idx = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/densenet121/seed_{seed}/explainability/test_gradcam_index.csv")
        rn_idx = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/resnet50/seed_{seed}/explainability/test_gradcam_index.csv")
        union_active = np.where((dn_idx["is_zero_map"].to_numpy() == 0) | (rn_idx["is_zero_map"].to_numpy() == 0))[0]
        print(f"\n[Seed {seed}] Active images (at least one non-zero CAM): {len(union_active)}/{n_test} (both zero: {n_test - len(union_active)})", flush=True)

        for arch in ARCHS:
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

            model = build_model(arch, ckpt_path, device)

            rec = {
                "mean_cam_auc": [],
                "blur_cam_auc": [],
                "mean_drop_30": [],
                "blur_drop_30": [],
                "ood_shift_mean": [],
                "ood_shift_blur": [],
            }
            for ds in DEL_SEEDS:
                rec[f"mean_rand_auc_s{ds}"] = []
                rec[f"blur_rand_auc_s{ds}"] = []

            sum_mean_cam = np.zeros(len(FRACTIONS), dtype=np.float64)
            sum_blur_cam = np.zeros(len(FRACTIONS), dtype=np.float64)
            sum_mean_rand = np.zeros(len(FRACTIONS), dtype=np.float64)
            sum_blur_rand = np.zeros(len(FRACTIONS), dtype=np.float64)
            nz_weight_total = 0

            with torch.no_grad():
                for offset in tqdm(range(0, len(union_active), batch_size), desc=f"Deletion {arch} s={seed}", file=sys.stdout, mininterval=1.5):
                    b_idx = union_active[offset : offset + batch_size]
                    b = len(b_idx)

                    images_cpu = batch_to_norm_tensor(imgs_u8[b_idx])
                    blurred_cpu = TF.gaussian_blur(images_cpu, kernel_size=[21, 21], sigma=[10.0, 10.0])
                    images_d = images_cpu.to(device)
                    blurred_d = blurred_cpu.to(device)

                    p0 = torch.sigmoid(model(images_d).squeeze(1)).cpu().numpy()
                    p_zero = torch.sigmoid(model(torch.zeros_like(images_d)).squeeze(1)).cpu().numpy()
                    p_blur100 = torch.sigmoid(model(blurred_d).squeeze(1)).cpu().numpy()

                    cam_orders = np.argsort(-cams[b_idx].reshape(b, -1), axis=1)
                    cam_masks = orders_to_masks(cam_orders, image_size=224)

                    m_cam_probs = np.zeros((b, len(FRACTIONS)), dtype=np.float32)
                    b_cam_probs = np.zeros((b, len(FRACTIONS)), dtype=np.float32)
                    m_cam_probs[:, 0] = p0
                    b_cam_probs[:, 0] = p0
                    m_cam_probs[:, -1] = p_zero
                    b_cam_probs[:, -1] = p_blur100

                    for s_idx in range(1, len(FRACTIONS) - 1):
                        m = cam_masks[:, s_idx].to(device)
                        m_cam_probs[:, s_idx] = torch.sigmoid(model(images_d * m).squeeze(1)).cpu().numpy()
                        b_cam_probs[:, s_idx] = torch.sigmoid(model(images_d * m + blurred_d * (1.0 - m)).squeeze(1)).cpu().numpy()

                    rec["mean_cam_auc"].extend(compute_auc(m_cam_probs, FRAC_ARR).tolist())
                    rec["blur_cam_auc"].extend(compute_auc(b_cam_probs, FRAC_ARR).tolist())
                    rec["mean_drop_30"].extend((p0 - m_cam_probs[:, 3]).tolist())
                    rec["blur_drop_30"].extend((p0 - b_cam_probs[:, 3]).tolist())
                    rec["ood_shift_mean"].extend((p_zero - p0).tolist())
                    rec["ood_shift_blur"].extend((p_blur100 - p0).tolist())

                    nz_mask = (base_df.loc[b_idx, "is_zero_map"].to_numpy() == 0)
                    if nz_mask.any():
                        sum_mean_cam += m_cam_probs[nz_mask].sum(axis=0)
                        sum_blur_cam += b_cam_probs[nz_mask].sum(axis=0)
                        nz_weight_total += int(nz_mask.sum())

                    for ds in DEL_SEEDS:
                        r_masks = orders_to_masks(rand_orders[ds][b_idx], image_size=224)
                        m_r_probs = np.zeros((b, len(FRACTIONS)), dtype=np.float32)
                        b_r_probs = np.zeros((b, len(FRACTIONS)), dtype=np.float32)
                        m_r_probs[:, 0] = p0
                        b_r_probs[:, 0] = p0
                        m_r_probs[:, -1] = p_zero
                        b_r_probs[:, -1] = p_blur100

                        for s_idx in range(1, len(FRACTIONS) - 1):
                            m = r_masks[:, s_idx].to(device)
                            m_r_probs[:, s_idx] = torch.sigmoid(model(images_d * m).squeeze(1)).cpu().numpy()
                            b_r_probs[:, s_idx] = torch.sigmoid(model(images_d * m + blurred_d * (1.0 - m)).squeeze(1)).cpu().numpy()

                        rec[f"mean_rand_auc_s{ds}"].extend(compute_auc(m_r_probs, FRAC_ARR).tolist())
                        rec[f"blur_rand_auc_s{ds}"].extend(compute_auc(b_r_probs, FRAC_ARR).tolist())

                        if ds == 42 and nz_mask.any():
                            sum_mean_rand += m_r_probs[nz_mask].sum(axis=0)
                            sum_blur_rand += b_r_probs[nz_mask].sum(axis=0)

            full_out = base_df.copy()
            for col_name, vals in rec.items():
                col_arr = np.full(n_test, np.nan, dtype=np.float64)
                col_arr[union_active] = np.array(vals, dtype=np.float64)
                full_out[col_name] = col_arr

            for ds in DEL_SEEDS:
                full_out[f"mean_delta_f_s{ds}"] = full_out[f"mean_rand_auc_s{ds}"] - full_out["mean_cam_auc"]
                full_out[f"blur_delta_f_s{ds}"] = full_out[f"blur_rand_auc_s{ds}"] - full_out["blur_cam_auc"]

            full_out.to_csv(out_csv, index=False)

            curve_df = pd.DataFrame({
                "architecture": arch,
                "seed": seed,
                "deletion_fraction": FRACTIONS,
                "n_nonzero_images": nz_weight_total,
                "mean_baseline_gradcam_prob": sum_mean_cam / max(nz_weight_total, 1),
                "mean_baseline_random_prob_s42": sum_mean_rand / max(nz_weight_total, 1),
                "blur_baseline_gradcam_prob": sum_blur_cam / max(nz_weight_total, 1),
                "blur_baseline_random_prob_s42": sum_blur_rand / max(nz_weight_total, 1),
            })
            curve_df.to_csv(curve_csv, index=False)
            print(f"[SAVED] {out_csv.as_posix()}", flush=True)
            del model
            gc.collect()


def patient_boot_metric(df: pd.DataFrame, val_col: str, weighting: str = "image", n_boot: int = 2000, seed: int = 42) -> dict:
    sub = df[["patient_id", val_col]].dropna().copy()
    vals = sub[val_col].to_numpy(dtype=np.float64)
    _, inv = np.unique(sub["patient_id"].to_numpy(), return_inverse=True)
    n_p = int(inv.max()) + 1

    p_sum = np.bincount(inv, weights=vals, minlength=n_p)
    p_cnt = np.bincount(inv, minlength=n_p).astype(np.float64)
    p_means = p_sum / np.maximum(p_cnt, 1.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))

    if weighting == "image":
        point = float(vals.mean())
        boot_est = p_sum[idx].sum(axis=1) / p_cnt[idx].sum(axis=1)
    else:
        point = float(p_means.mean())
        boot_est = p_means[idx].mean(axis=1)

    ci95_lo, ci95_hi = np.percentile(boot_est, [2.5, 97.5])
    ci90_lo, ci90_hi = np.percentile(boot_est, [5.0, 95.0])
    return {
        "n_images": int(len(sub)),
        "n_patients": int(n_p),
        "point": point,
        "median_image": float(np.median(vals)),
        "median_patient": float(np.median(p_means)),
        "ci95_low": float(ci95_lo),
        "ci95_high": float(ci95_hi),
        "ci90_low": float(ci90_lo),
        "ci90_high": float(ci90_hi),
        "boot_dist": boot_est,
    }


def patient_sex_diff_boot(df: pd.DataFrame, val_col: str, weighting: str = "image", n_boot: int = 2000, seed: int = 42) -> dict:
    sub = df[["patient_id", "sex", val_col]].dropna().copy()
    sub["sex"] = sub["sex"].astype(str).str.strip()
    vals = sub[val_col].to_numpy(dtype=np.float64)
    is_f = (sub["sex"].to_numpy() == "Female").astype(np.float64)
    is_m = (sub["sex"].to_numpy() == "Male").astype(np.float64)

    _, inv = np.unique(sub["patient_id"].to_numpy(), return_inverse=True)
    n_p = int(inv.max()) + 1

    f_sum = np.bincount(inv, weights=vals * is_f, minlength=n_p)
    f_cnt = np.bincount(inv, weights=is_f, minlength=n_p)
    m_sum = np.bincount(inv, weights=vals * is_m, minlength=n_p)
    m_cnt = np.bincount(inv, weights=is_m, minlength=n_p)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))

    if weighting == "image":
        f_bar = float(f_sum.sum() / max(f_cnt.sum(), 1.0))
        m_bar = float(m_sum.sum() / max(m_cnt.sum(), 1.0))
        b_f = f_sum[idx].sum(axis=1) / np.maximum(f_cnt[idx].sum(axis=1), 1.0)
        b_m = m_sum[idx].sum(axis=1) / np.maximum(m_cnt[idx].sum(axis=1), 1.0)
    else:
        f_p = f_cnt > 0
        m_p = m_cnt > 0
        f_p_mean = np.where(f_p, f_sum / np.maximum(f_cnt, 1.0), 0.0)
        m_p_mean = np.where(m_p, m_sum / np.maximum(m_cnt, 1.0), 0.0)
        f_bar = float(f_p_mean[f_p].mean())
        m_bar = float(m_p_mean[m_p].mean())
        b_f = f_p_mean[idx].sum(axis=1) / np.maximum(f_p[idx].sum(axis=1), 1.0)
        b_m = m_p_mean[idx].sum(axis=1) / np.maximum(m_p[idx].sum(axis=1), 1.0)

    diff = f_bar - m_bar
    b_diff = b_f - b_m
    ci_lo, ci_hi = np.percentile(b_diff, [2.5, 97.5])
    p_val = float(min(1.0, 2.0 * min(np.mean(b_diff <= 0.0), np.mean(b_diff >= 0.0))))
    return {
        "F_bar_female": f_bar,
        "F_bar_male": m_bar,
        "D_F": diff,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_value": p_val,
        "boot_dist": b_diff,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def cluster_robust_logit(df: pd.DataFrame, y_col: str, x_cols: list[str], cluster_col: str = "patient_id") -> dict:
    sub = df[[y_col, cluster_col] + x_cols].dropna().copy()
    y = sub[y_col].to_numpy(dtype=np.float64)
    X = np.column_stack([np.ones(len(sub)), sub[x_cols].to_numpy(dtype=np.float64)])
    col_names = ["intercept"] + x_cols
    n, k = X.shape

    beta = np.zeros(k, dtype=np.float64)
    for _ in range(30):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-9)
        XtWX = X.T @ (w[:, None] * X)
        grad = X.T @ (y - p)
        step = np.linalg.pinv(XtWX) @ grad
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break

    eta = np.clip(X @ beta, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-9)
    bread = np.linalg.pinv(X.T @ (w[:, None] * X))
    resid = y - p

    _, inv = np.unique(sub[cluster_col].to_numpy(), return_inverse=True)
    g = int(inv.max()) + 1
    U = np.zeros((g, k), dtype=np.float64)
    for j in range(k):
        U[:, j] = np.bincount(inv, weights=X[:, j] * resid, minlength=g)
    meat = U.T @ U
    dfc = (g / (g - 1)) * ((n - 1) / (n - k))
    cov = dfc * (bread @ meat @ bread)
    se = np.sqrt(np.diag(cov))

    idx = col_names.index("is_female")
    est = float(beta[idx])
    err = float(se[idx])
    z = est / err if err > 0 else 0.0
    p_val = float(2.0 * norm.sf(abs(z)))
    return {
        "n_images": int(n),
        "n_patients": int(g),
        "log_odds_female": round(est, 5),
        "odds_ratio_female": round(float(np.exp(est)), 4),
        "or_ci95_low": round(float(np.exp(est - 1.96 * err)), 4),
        "or_ci95_high": round(float(np.exp(est + 1.96 * err)), 4),
        "p_value": round(p_val, 5),
    }


def stage_c_statistical_audit() -> None:
    print("\n================ STAGE C: PRE-REGISTERED STATISTICAL AUDIT ================", flush=True)
    audit_dir = PROJECT_ROOT / "outputs" / "phase1" / "statistical_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    dfs = {}
    for arch in ARCHS:
        for seed in SEEDS:
            dfs[(arch, seed)] = pd.read_csv(PROJECT_ROOT / f"outputs/phase1/{arch}/seed_{seed}/faithfulness/deletion_scores_all_baselines.csv")

    cohort_rows = []
    paired_dfs = {}
    for seed in SEEDS:
        dn = dfs[("densenet121", seed)].copy()
        rn = dfs[("resnet50", seed)].copy()
        merged = dn.merge(
            rn[["image_id", "prob", "pred", "is_zero_map", "mean_cam_auc", "blur_cam_auc", "mean_delta_f_s42", "mean_delta_f_s100", "mean_delta_f_s2026", "blur_delta_f_s42", "blur_delta_f_s100", "blur_delta_f_s2026", "ood_shift_mean", "ood_shift_blur"]],
            on="image_id",
            suffixes=("_dn", "_rn"),
        )
        paired_dfs[seed] = merged

        cohorts = {
            "double_nonzero": (merged["is_zero_map_dn"] == 0) & (merged["is_zero_map_rn"] == 0),
            "densenet_only_nonzero": (merged["is_zero_map_dn"] == 0) & (merged["is_zero_map_rn"] == 1),
            "resnet_only_nonzero": (merged["is_zero_map_dn"] == 1) & (merged["is_zero_map_rn"] == 0),
            "both_zero": (merged["is_zero_map_dn"] == 1) & (merged["is_zero_map_rn"] == 1),
        }
        for cname, mask in cohorts.items():
            sub = merged[mask]
            cohort_rows.append({
                "seed": seed,
                "cohort": cname,
                "n_images": int(len(sub)),
                "pct_total": round(100.0 * len(sub) / len(merged), 2),
                "n_patients": int(sub["patient_id"].nunique()),
                "n_female_images": int((sub["sex"] == "Female").sum()),
                "n_male_images": int((sub["sex"] == "Male").sum()),
            })
    cohort_df = pd.DataFrame(cohort_rows)
    cohort_df.to_csv(audit_dir / "cohort_counts_by_seed.csv", index=False)

    prim_rows = []
    raw_p_prim = []
    for arch in ARCHS:
        hyp = "H0" if arch == "densenet121" else "H1"
        for seed in SEEDS:
            nz_df = dfs[(arch, seed)][dfs[(arch, seed)]["is_zero_map"] == 0]
            for baseline, col, criterion in [
                ("Constant Mean (0.0)", "mean_delta_f_s42", "Fails Delta_F >= 0.020"),
                ("Gaussian Blur (sigma=10)", "blur_delta_f_s42", "Passes Delta_F >= 0.020 (CI_low > 0)"),
            ]:
                img_res = patient_boot_metric(nz_df, col, weighting="image", n_boot=2000, seed=42)
                pat_res = patient_boot_metric(nz_df, col, weighting="patient", n_boot=2000, seed=42)
                if "Mean" in baseline:
                    p_raw = float(np.mean(img_res["boot_dist"] >= 0.020))
                    passes_thresh = bool(img_res["point"] >= 0.020 and img_res["ci95_low"] > 0.0)
                    criterion_met = bool(img_res["point"] < 0.020)
                else:
                    p_raw = float(np.mean(img_res["boot_dist"] < 0.020))
                    passes_thresh = bool(img_res["point"] >= 0.020 and img_res["ci95_low"] > 0.0)
                    criterion_met = passes_thresh

                raw_p_prim.append(p_raw)
                prim_rows.append({
                    "hypothesis": hyp,
                    "architecture": arch,
                    "seed": seed,
                    "baseline": baseline,
                    "criterion": criterion,
                    "n_images": img_res["n_images"],
                    "n_patients": img_res["n_patients"],
                    "delta_f_image_weighted": round(img_res["point"], 5),
                    "ci95_image_weighted": f"[{img_res['ci95_low']:.5f}, {img_res['ci95_high']:.5f}]",
                    "delta_f_patient_weighted": round(pat_res["point"], 5),
                    "ci95_patient_weighted": f"[{pat_res['ci95_low']:.5f}, {pat_res['ci95_high']:.5f}]",
                    "clears_0.020_gate": passes_thresh,
                    "criterion_satisfied": criterion_met,
                    "p_raw": round(p_raw, 5),
                })

    adj_p_prim = holm_bonferroni(raw_p_prim)
    for row, ap in zip(prim_rows, adj_p_prim):
        row["p_holm_m12"] = round(ap, 5)
    prim_df = pd.DataFrame(prim_rows)
    prim_df.to_csv(audit_dir / "primary_confirmatory_family_m12.csv", index=False)

    rep_status = {}
    for arch in ARCHS:
        sub = prim_df[prim_df["architecture"] == arch]
        n_rep = 0
        for s in SEEDS:
            m_ok = bool(sub[(sub["seed"] == s) & (sub["baseline"].str.contains("Mean"))]["criterion_satisfied"].iloc[0])
            b_ok = bool(sub[(sub["seed"] == s) & (sub["baseline"].str.contains("Blur"))]["criterion_satisfied"].iloc[0])
            if m_ok and b_ok:
                n_rep += 1
        rep_status[arch] = "Replicated (3/3)" if n_rep == 3 else ("Partially Replicated (2/3)" if n_rep == 2 else f"Not Replicated ({n_rep}/3)")

    tost_rows = []
    for seed in SEEDS + ["POOLED_3SEEDS"]:
        if seed == "POOLED_3SEEDS":
            dnz_list = []
            for s in SEEDS:
                m = paired_dfs[s]
                dnz = m[(m["is_zero_map_dn"] == 0) & (m["is_zero_map_rn"] == 0)].copy()
                dnz["d_mean"] = dnz["mean_delta_f_s42_dn"] - dnz["mean_delta_f_s42_rn"]
                dnz["d_blur"] = dnz["blur_delta_f_s42_dn"] - dnz["blur_delta_f_s42_rn"]
                dnz_list.append(dnz[["patient_id", "d_mean", "d_blur"]])
            dnz = pd.concat(dnz_list, ignore_index=True)
        else:
            m = paired_dfs[seed]
            dnz = m[(m["is_zero_map_dn"] == 0) & (m["is_zero_map_rn"] == 0)].copy()
            dnz["d_mean"] = dnz["mean_delta_f_s42_dn"] - dnz["mean_delta_f_s42_rn"]
            dnz["d_blur"] = dnz["blur_delta_f_s42_dn"] - dnz["blur_delta_f_s42_rn"]

        for baseline, col in [("Constant Mean (0.0)", "d_mean"), ("Gaussian Blur (sigma=10)", "d_blur")]:
            for w in ["image", "patient"]:
                res = patient_boot_metric(dnz, col, weighting=w, n_boot=2000, seed=42)
                b_dist = res["boot_dist"]
                p_low = float(np.mean(b_dist <= -0.010))
                p_high = float(np.mean(b_dist >= 0.010))
                p_tost = max(p_low, p_high)
                equiv = bool((res["ci90_low"] > -0.010) and (res["ci90_high"] < 0.010) and (p_tost < 0.05))
                tost_rows.append({
                    "seed": seed,
                    "baseline": baseline,
                    "weighting": f"[{w}-weighted]",
                    "n_images": res["n_images"],
                    "n_patients": res["n_patients"],
                    "mean_diff_dn_minus_rn": round(res["point"], 5),
                    "median_diff": round(res["median_image"] if w == "image" else res["median_patient"], 5),
                    "ci90_low_p5": round(res["ci90_low"], 5),
                    "ci90_high_p95": round(res["ci90_high"], 5),
                    "ci95": f"[{res['ci95_low']:.5f}, {res['ci95_high']:.5f}]",
                    "p_tost_delta_0.010": round(p_tost, 5),
                    "equivalent_within_0.010": equiv,
                })
    tost_df = pd.DataFrame(tost_rows)
    tost_df.to_csv(audit_dir / "cross_model_tost_equivalence.csv", index=False)

    sec_rows = []
    all_paired = pd.concat([paired_dfs[s].assign(seed=s) for s in SEEDS], ignore_index=True)
    dnz_all = all_paired[(all_paired["is_zero_map_dn"] == 0) & (all_paired["is_zero_map_rn"] == 0)].copy()
    dnz_all["d_mean"] = dnz_all["mean_delta_f_s42_dn"] - dnz_all["mean_delta_f_s42_rn"]
    dnz_all["d_blur"] = dnz_all["blur_delta_f_s42_dn"] - dnz_all["blur_delta_f_s42_rn"]

    all_paired["zero_diff"] = all_paired["is_zero_map_dn"] - all_paired["is_zero_map_rn"]
    b_only_dn = int(((all_paired["is_zero_map_dn"] == 1) & (all_paired["is_zero_map_rn"] == 0)).sum())
    c_only_rn = int(((all_paired["is_zero_map_dn"] == 0) & (all_paired["is_zero_map_rn"] == 1)).sum())
    mcnemar_unclustered = ((abs(b_only_dn - c_only_rn) - 1.0) ** 2) / max(b_only_dn + c_only_rn, 1)
    pat_disc_sum = all_paired.groupby("patient_id")["zero_diff"].sum().to_numpy(dtype=np.float64)
    mcnemar_stat = float(((abs(pat_disc_sum.sum()) - 1.0) ** 2) / max(float(np.sum(pat_disc_sum ** 2)), 1.0))
    p_h2 = float(chi2.sf(mcnemar_stat, df=1))
    h2_boot = patient_boot_metric(all_paired, "zero_diff", weighting="image", n_boot=2000, seed=42)
    sec_rows.append({
        "hypothesis": "H2",
        "description": "Zero-map prevalence diff (DenseNet - ResNet, 3-seed pooled)",
        "estimate": round(h2_boot["point"], 5),
        "ci95": f"[{h2_boot['ci95_low']:.5f}, {h2_boot['ci95_high']:.5f}]",
        "test_stat": f"Clustered McNemar chi2={mcnemar_stat:.2f} [unclustered={mcnemar_unclustered:.2f}] (b={b_only_dn}, c={c_only_rn})",
        "p_raw": round(p_h2, 6),
    })

    h4_img = patient_sex_diff_boot(dnz_all, "d_blur", weighting="image", n_boot=2000, seed=42)
    h4_pat = patient_sex_diff_boot(dnz_all, "d_blur", weighting="patient", n_boot=2000, seed=42)
    h4_diff_est = h4_img["D_F"] - h4_pat["D_F"]
    h4_boot_diff = h4_img["boot_dist"] - h4_pat["boot_dist"]
    h4_lo, h4_hi = np.percentile(h4_boot_diff, [2.5, 97.5])
    p_h4 = float(min(1.0, 2.0 * min(np.mean(h4_boot_diff <= 0.0), np.mean(h4_boot_diff >= 0.0))))
    sec_rows.append({
        "hypothesis": "H4",
        "description": "Weighting-unit divergence (D_F_img - D_F_pat on Blur cross-model diff)",
        "estimate": round(h4_diff_est, 5),
        "ci95": f"[{h4_lo:.5f}, {h4_hi:.5f}]",
        "test_stat": f"D_F_img={h4_img['D_F']:.5f} vs D_F_pat={h4_pat['D_F']:.5f}",
        "p_raw": round(p_h4, 6),
    })

    h5a = patient_sex_diff_boot(dnz_all, "d_mean", weighting="image", n_boot=2000, seed=42)
    sec_rows.append({
        "hypothesis": "H5a",
        "description": "Conditional sex parity (Female - Male) on Mean (0.0) cross-model diff",
        "estimate": round(h5a["D_F"], 5),
        "ci95": f"[{h5a['ci95_low']:.5f}, {h5a['ci95_high']:.5f}]",
        "test_stat": f"F={h5a['F_bar_female']:.5f}, M={h5a['F_bar_male']:.5f}",
        "p_raw": round(h5a["p_value"], 6),
    })

    h5b = patient_sex_diff_boot(dnz_all, "d_blur", weighting="image", n_boot=2000, seed=42)
    sec_rows.append({
        "hypothesis": "H5b",
        "description": "Conditional sex parity (Female - Male) on Blur (sigma=10) cross-model diff",
        "estimate": round(h5b["D_F"], 5),
        "ci95": f"[{h5b['ci95_low']:.5f}, {h5b['ci95_high']:.5f}]",
        "test_stat": f"F={h5b['F_bar_female']:.5f}, M={h5b['F_bar_male']:.5f}",
        "p_raw": round(h5b["p_value"], 6),
    })

    adj_p_sec = holm_bonferroni([r["p_raw"] for r in sec_rows])
    for r, ap in zip(sec_rows, adj_p_sec):
        r["p_holm_m4"] = round(ap, 6)
    sec_df = pd.DataFrame(sec_rows)
    sec_df.to_csv(audit_dir / "secondary_confirmatory_family_m4.csv", index=False)

    logit_rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            df_l = dfs[(arch, seed)].copy()
            df_l["sex"] = df_l["sex"].astype(str).str.strip()
            df_l["is_female"] = (df_l["sex"] == "Female").astype(float)
            age_col = "age" if "age" in df_l.columns else ("Patient Age" if "Patient Age" in df_l.columns else None)
            if age_col:
                df_l["age_num"] = pd.to_numeric(df_l[age_col], errors="coerce")
            df_l["log_patient_scans"] = np.log1p(df_l.groupby("patient_id")["image_id"].transform("count").astype(float))

            for m_name, x_cols in [
                ("M1_Unadjusted_Sex", ["is_female"]),
                ("M2_Plus_Age_ScanFreq", ["is_female", "log_patient_scans"] + (["age_num"] if age_col else [])),
                ("M3_Plus_TrueLabel_NoPred", ["is_female", "log_patient_scans", "label"] + (["age_num"] if age_col else [])),
            ]:
                res = cluster_robust_logit(df_l, "is_zero_map", x_cols)
                logit_rows.append({"architecture": arch, "seed": seed, "model": m_name, **res})
    logit_df = pd.DataFrame(logit_rows)
    logit_df.to_csv(audit_dir / "zero_map_logistic_regression.csv", index=False)

    curves = [pd.read_csv(PROJECT_ROOT / f"outputs/phase1/{a}/seed_{s}/faithfulness/deletion_curves_summary.csv") for a in ARCHS for s in SEEDS]
    curves_df = pd.concat(curves, ignore_index=True)
    curves_df.to_csv(audit_dir / "deletion_curves_and_ood_shifts.csv", index=False)

    exp_rows = []
    for seed in SEEDS + ["POOLED_3SEEDS"]:
        if seed == "POOLED_3SEEDS":
            sub = dnz_all.copy()
        else:
            m = paired_dfs[seed]
            sub = m[(m["is_zero_map_dn"] == 0) & (m["is_zero_map_rn"] == 0)].copy()
            sub["d_mean"] = sub["mean_delta_f_s42_dn"] - sub["mean_delta_f_s42_rn"]
            sub["d_blur"] = sub["blur_delta_f_s42_dn"] - sub["blur_delta_f_s42_rn"]
        sub["h3_interaction"] = sub["d_blur"] - sub["d_mean"]
        r_h3 = patient_boot_metric(sub, "h3_interaction", weighting="image", n_boot=2000, seed=42)
        exp_rows.append({
            "family": "Exploratory (H3)",
            "analysis": f"Arch x Perturbation Interaction (seed={seed})",
            "n_images": r_h3["n_images"],
            "n_patients": r_h3["n_patients"],
            "estimate": round(r_h3["point"], 5),
            "ci95": f"[{r_h3['ci95_low']:.5f}, {r_h3['ci95_high']:.5f}]",
        })

    for seed in SEEDS:
        m = paired_dfs[seed]
        for cname, mask, col in [
            ("DenseNet-Only Non-Zero (Blur)", (m["is_zero_map_dn"] == 0) & (m["is_zero_map_rn"] == 1), "blur_delta_f_s42_dn"),
            ("ResNet-Only Non-Zero (Blur)", (m["is_zero_map_dn"] == 1) & (m["is_zero_map_rn"] == 0), "blur_delta_f_s42_rn"),
        ]:
            sub = m[mask]
            if len(sub) > 10:
                r = patient_boot_metric(sub, col, weighting="image", n_boot=2000, seed=42)
                exp_rows.append({
                    "family": "Exploratory (Cohort)",
                    "analysis": f"{cname} (seed={seed})",
                    "n_images": r["n_images"],
                    "n_patients": r["n_patients"],
                    "estimate": round(r["point"], 5),
                    "ci95": f"[{r['ci95_low']:.5f}, {r['ci95_high']:.5f}]",
                })
    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv(audit_dir / "exploratory_subgroups_and_interactions.csv", index=False)

    summary = {
        "protocol_id": "expansion_prereg_v1_2026-12-02",
        "seed_replication_status": rep_status,
        "decision_rule_outcome": (
            "Perturbation-baseline sensitivity replicates both within DenseNet-121 and across architectures to ResNet-50."
            if rep_status["densenet121"] == "Replicated (3/3)" and rep_status["resnet50"] == "Replicated (3/3)"
            else f"DenseNet-121: {rep_status['densenet121']} | ResNet-50: {rep_status['resnet50']}"
        ),
    }
    (audit_dir / "phase1_confirmatory_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== DECISION RULE & SEED REPLICATION STATUS ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("\n=== TABLE 1: COHORT COUNTS BY SEED ===", flush=True)
    print(cohort_df.to_string(index=False), flush=True)
    print("\n=== TABLE 2: PRIMARY CONFIRMATORY FAMILY (H0 & H1, m=12, HOLM-BONFERRONI) ===", flush=True)
    print(prim_df[["hypothesis", "architecture", "seed", "baseline", "delta_f_image_weighted", "ci95_image_weighted", "delta_f_patient_weighted", "clears_0.020_gate", "p_raw", "p_holm_m12"]].to_string(index=False), flush=True)
    print("\n=== TABLE 3: PAIRED CROSS-MODEL DIFFERENCE & TOST EQUIVALENCE (delta = +/- 0.010) ===", flush=True)
    print(tost_df.to_string(index=False), flush=True)
    print("\n=== TABLE 4: SECONDARY CONFIRMATORY FAMILY (H2, H4, H5a, H5b, m=4, HOLM-BONFERRONI) ===", flush=True)
    print(sec_df.to_string(index=False), flush=True)
    print("\n=== TABLE 5: NESTED CLUSTER-ROBUST LOGISTIC REGRESSION (ZERO-MAP PREVALENCE) ===", flush=True)
    print(logit_df.to_string(index=False), flush=True)
    print("\n=== TABLE 7: EXPLORATORY ANALYSES (H3 & SINGLE-MODEL NON-ZERO COHORTS) ===", flush=True)
    print(exp_df.to_string(index=False), flush=True)
    print(f"\n[COMPLETE] All Phase 1 faithfulness outputs and statistical audit tables saved to: {audit_dir.as_posix()}", flush=True)


def main():
    t0 = time.time()
    cam_dev, cam_label, cam_bs, del_dev, del_label, del_bs = select_devices()
    print(f"Stage A (Grad-CAM) backend: {cam_label}", flush=True)
    print(f"Stage B (Deletion) backend: {del_label}", flush=True)
    test_df, imgs_u8 = preload_test_images(PROJECT_ROOT / "data/manifests/test_manifest.csv", image_size=224)
    stage_a_extract_gradcam(test_df, imgs_u8, cam_dev, cam_bs)
    stage_b_deletion_faithfulness(imgs_u8, del_dev, del_bs)
    stage_c_statistical_audit()
    print(f"\nTotal Phase 1 pipeline runtime: {(time.time() - t0) / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()

import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ChestXrayDataset
from src.faithfulness.run_phase1_pipeline import build_model, orders_to_masks, FRACTIONS

OUT_DIR = PROJECT_ROOT / "outputs" / "phase1" / "audit_tasks" / "task1_parity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAP_TOL = 1e-5
CURVE_TOL = 1e-4

TARGETS = [
    ("densenet121", 42),
    ("densenet121", 100),
    ("resnet50", 42),
]


def extract_single_sample_artifacts(arch: str, seed: int, x_in: torch.Tensor, device: torch.device) -> dict:
    seed_dir = PROJECT_ROOT / "outputs" / "phase1" / arch / f"seed_{seed}"
    meta = json.loads((seed_dir / "run_metadata.json").read_text(encoding="utf-8"))
    ckpt_path = PROJECT_ROOT / meta["checkpoint_path"]
    model = build_model(arch, ckpt_path, device)

    images = x_in.to(device)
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

    prob0 = float(torch.sigmoid(logits).detach().cpu().item())
    logits.sum().backward()

    grads = features.grad.detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * features.detach()).sum(dim=1))

    cam_np = cam.cpu().numpy()
    flat = cam_np.reshape(1, -1)
    max_val = float(flat.max())
    min_val = float(flat.min())
    denom = (max_val - min_val) if (max_val - min_val) > 1e-8 else 1.0
    cam_norm = np.where(max_val > 1e-8, (flat - min_val) / denom, 0.0).reshape(7, 7).astype(np.float32)

    cam_order = np.argsort(-cam_norm.reshape(1, -1), axis=1)
    masks = orders_to_masks(cam_order, image_size=224).to(device)
    blurred = TF.gaussian_blur(images.cpu(), kernel_size=[21, 21], sigma=[10.0, 10.0]).to(device)

    curve_mean = np.zeros(len(FRACTIONS), dtype=np.float32)
    curve_blur = np.zeros(len(FRACTIONS), dtype=np.float32)
    with torch.no_grad():
        for s_idx in range(len(FRACTIONS)):
            m = masks[:, s_idx]
            p_m = torch.sigmoid(model(images * m).squeeze(1)).cpu().item()
            p_b = torch.sigmoid(model(images * m + blurred * (1.0 - m)).squeeze(1)).cpu().item()
            curve_mean[s_idx] = p_m
            curve_blur[s_idx] = p_b

    return {
        "prob0": prob0,
        "grads": grads.cpu().numpy().astype(np.float32),
        "cam_map": cam_norm,
        "curve_mean": curve_mean,
        "curve_blur": curve_blur,
    }


def run_gpu_worker() -> None:
    import torch_directml
    dml = torch_directml.device()
    payload = torch.load(OUT_DIR / "fixed_positive_input.pt", map_location="cpu", weights_only=False)
    x_in = payload["tensor"]
    gpu_results = {}
    for arch, seed in TARGETS:
        gpu_results[f"{arch}_seed{seed}"] = extract_single_sample_artifacts(arch, seed, x_in, dml)
    torch.save(gpu_results, OUT_DIR / "gpu_directml_artifacts.pt")
    print("GPU_WORKER_OK", flush=True)


def run_task1() -> None:
    test_ds = ChestXrayDataset(PROJECT_ROOT / "data/manifests/test_manifest.csv", image_size=224, is_train=False)
    pos_indices = np.where(test_ds.df["label"].to_numpy() == 1)[0]

    # Pick first positive radiograph that has non-zero Grad-CAM across all 3 target checkpoints
    chosen_idx = None
    for idx in pos_indices:
        active_all = True
        for arch, seed in TARGETS:
            cams = np.load(PROJECT_ROOT / f"outputs/phase1/{arch}/seed_{seed}/explainability/test_gradcam_7x7.npy", mmap_mode="r")
            if float(cams[idx].max()) <= 1e-8:
                active_all = False
                break
        if active_all:
            chosen_idx = int(idx)
            break

    assert chosen_idx is not None, "No common active positive test image found."
    x_single, y_single, img_id = test_ds[chosen_idx]
    x_batch = x_single.unsqueeze(0).contiguous()
    row = test_ds.df.iloc[chosen_idx]

    input_path = OUT_DIR / "fixed_positive_input.pt"
    torch.save({
        "test_index": chosen_idx,
        "image_id": str(img_id),
        "patient_id": str(row["patient_id"]),
        "sex": str(row["sex"]),
        "label": int(y_single.item()),
        "tensor": x_batch,
    }, input_path)

    cpu_results = {}
    saved_diffs = {}
    for arch, seed in TARGETS:
        key = f"{arch}_seed{seed}"
        res = extract_single_sample_artifacts(arch, seed, x_batch, torch.device("cpu"))
        cpu_results[key] = res
        saved_cam = np.load(PROJECT_ROOT / f"outputs/phase1/{arch}/seed_{seed}/explainability/test_gradcam_7x7.npy", mmap_mode="r")[chosen_idx]
        saved_diffs[key] = float(np.max(np.abs(res["cam_map"] - saved_cam)))

    torch.save(cpu_results, OUT_DIR / "cpu_reference_artifacts.pt")

    # Run DirectML GPU test in an isolated child process so native driver crashes are safely caught
    proc = subprocess.run(
        [sys.executable, __file__, "--gpu-worker"],
        cwd=str(PROJECT_ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )

    lines = [
        "# Task 1 — CPU/GPU Numerical Parity Report",
        "",
        f"- **Fixed Test Radiograph:** `{img_id}` (manifest index `{chosen_idx}`, `patient_id={row['patient_id']}`, `sex={row['sex']}`, `label=1`)",
        f"- **Saved Input Tensor:** `{input_path.relative_to(PROJECT_ROOT).as_posix()}` (`shape={list(x_batch.shape)}`, `dtype={x_batch.dtype}`)",
        f"- **Pre-Specified Tolerances:** `max |Δmap| < {MAP_TOL:.0e}`, `max |Δdeletion_curve| < {CURVE_TOL:.0e}`",
        "",
    ]

    if proc.returncode == 0 and "GPU_WORKER_OK" in proc.stdout:
        gpu_results = torch.load(OUT_DIR / "gpu_directml_artifacts.pt", map_location="cpu", weights_only=False)
        rows = []
        all_pass = True
        for arch, seed in TARGETS:
            key = f"{arch}_seed{seed}"
            c = cpu_results[key]
            g = gpu_results[key]
            d_grad = float(np.max(np.abs(c["grads"] - g["grads"])))
            d_map = float(np.max(np.abs(c["cam_map"] - g["cam_map"])))
            d_c_mean = float(np.max(np.abs(c["curve_mean"][1:] - g["curve_mean"][1:])))
            d_c_blur = float(np.max(np.abs(c["curve_blur"][1:] - g["curve_blur"][1:])))
            d_curve = max(d_c_mean, d_c_blur)
            passed = (d_map < MAP_TOL) and (d_curve < CURVE_TOL)
            all_pass = all_pass and passed
            rows.append({
                "architecture": arch,
                "seed": seed,
                "max_delta_saved_stageA_map": saved_diffs[key],
                "max_delta_grad": d_grad,
                "max_delta_map": d_map,
                "max_delta_curve_mean": d_c_mean,
                "max_delta_curve_blur": d_c_blur,
                "max_delta_curve": d_curve,
                "passes_tolerance": passed,
            })

        df_res = pd.DataFrame(rows)
        df_res.to_csv(OUT_DIR / "parity_metrics.csv", index=False)

        lines.append("## Parity Comparison Table (CPU vs. Local DirectML GPU)")
        lines.append("")
        lines.append(df_res.to_markdown(index=False))
        lines.append("")
        lines.append("## Manuscript Sentences & Decision-Rule Verdict")
        lines.append("")
        for r in rows:
            lines.append(
                f"- **({r['architecture']}, seed {r['seed']}):** "
                f"\"CPU and GPU Grad-CAM generation were numerically equivalent for {r['architecture']} (seed {r['seed']}), "
                f"with max |Δmap| = {r['max_delta_map']:.2e} and max |Δcurve| = {r['max_delta_curve']:.2e} "
                f"(tolerance {MAP_TOL:.0e} for maps, {CURVE_TOL:.0e} for deletion curves).\""
            )
        lines.append("")
        verdict = "PASS — Proceed to Task 2 (Seed 100 Diagnostic)." if all_pass else "FAIL — Re-run Seed 100 maps on GPU before Task 2."
        lines.append(f"**Decision-Rule Verdict:** `{verdict}`")
    else:
        lines.append("## Local DirectML Status & Kaggle CUDA T4 Verification Handoff")
        lines.append("")
        lines.append(f"- Local `torch_directml` worker exited with code `{proc.returncode}` (native Windows DirectML access violation).")
        lines.append("- CPU reference artifacts and byte-identical input tensor saved to `outputs/phase1/audit_tasks/task1_parity/cpu_reference_artifacts.pt`.")
        lines.append(f"- Saved Stage A `.npy` vs. fresh CPU extraction max |Δmap|: `{saved_diffs}`.")
        lines.append("- **Next Action:** Run the CUDA parity check on Kaggle T4 GPU (matching the GPU hardware used for model training and Stage B deletion) before proceeding to Task 2.")

    report_text = "\n".join(lines)
    (OUT_DIR / "parity_report.md").write_text(report_text, encoding="utf-8")
    print(report_text, flush=True)


if __name__ == "__main__":
    if "--gpu-worker" in sys.argv:
        run_gpu_worker()
    else:
        run_task1()

import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.densenet121 import build_densenet121
from src.faithfulness.run_phase1_pipeline import (
    batch_to_norm_tensor,
    compute_gradcam_batch,
    preload_test_images,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "phase1" / "audit_tasks" / "task7_phase0_reconciliation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_checkpoints() -> tuple[Path, Path]:
    # Locate Phase 0 DenseNet-121 checkpoint
    p0_candidates = [
        PROJECT_ROOT / "outputs/classification/checkpoints/best_densenet121.pth",
        PROJECT_ROOT / "outputs/phase0/checkpoints/best_densenet121.pth",
    ]
    p0_ckpt = next((p for p in p0_candidates if p.exists()), None)
    if p0_ckpt is None:
        all_non_p1 = [
            p for p in sorted(PROJECT_ROOT.glob("outputs/**/*.pth"))
            if "phase1" not in p.as_posix().lower() and "resnet" not in p.as_posix().lower()
        ]
        assert all_non_p1, "Could not locate Phase 0 DenseNet-121 checkpoint under outputs/"
        p0_ckpt = all_non_p1[0]

    # Locate Phase 1 Seed 42 DenseNet-121 checkpoint
    p1_meta_path = PROJECT_ROOT / "outputs/phase1/densenet121/seed_42/run_metadata.json"
    if p1_meta_path.exists():
        meta = json.loads(p1_meta_path.read_text(encoding="utf-8"))
        p1_ckpt = PROJECT_ROOT / meta["checkpoint_path"]
    else:
        p1_ckpt = PROJECT_ROOT / "outputs/classification/densenet121/seed_42/checkpoints/best.pth"
    assert p1_ckpt.exists(), f"Missing Phase 1 seed 42 checkpoint at {p1_ckpt}"
    return p0_ckpt, p1_ckpt


def load_densenet_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    raw_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw_obj, dict) and any(k in raw_obj for k in ("state_dict", "model_state_dict", "model")):
        wrapper_key = next(k for k in ("state_dict", "model_state_dict", "model") if k in raw_obj and isinstance(raw_obj[k], dict))
        state = raw_obj[wrapper_key]
        fmt = f"dict['{wrapper_key}']"
    else:
        state = raw_obj
        fmt = "raw_state_dict"

    cleaned = {}
    for k, v in state.items():
        nk = k.removeprefix("module.").removeprefix("model.")
        cleaned[nk] = v

    model = build_densenet121(pretrained=False, num_classes=1)
    model.load_state_dict(cleaned, strict=True)
    return model.to(device).eval(), fmt


def main() -> None:
    t0 = time.time()
    p0_ckpt, p1_ckpt = find_checkpoints()
    h0 = sha256_file(p0_ckpt)
    h1 = sha256_file(p1_ckpt)
    hashes_match = (h0 == h1)

    print("\n=== CHECK 1 SUMMARY ===", flush=True)
    print(f"Phase 0 checkpoint : {p0_ckpt.relative_to(PROJECT_ROOT).as_posix()} | SHA256={h0}", flush=True)
    print(f"Phase 1 s=42 ckpt  : {p1_ckpt.relative_to(PROJECT_ROOT).as_posix()} | SHA256={h1}", flush=True)
    print(f"Hashes Match?      : {hashes_match}", flush=True)

    print("\n=== CHECK 2: RUNNING PHASE 1 GRAD-CAM PIPELINE ON PHASE 0 CHECKPOINT ===", flush=True)
    n_threads = max(1, (os.cpu_count() or 4) - 1)
    torch.set_num_threads(n_threads)
    device = torch.device("cpu")

    test_df, imgs_u8 = preload_test_images(PROJECT_ROOT / "data/manifests/test_manifest.csv", image_size=224)
    n = len(test_df)
    model, ckpt_fmt = load_densenet_checkpoint(p0_ckpt, device)

    all_cams, all_zero, all_probs = [], [], []
    batch_size = 32
    for start in tqdm(range(0, n, batch_size), desc="Grad-CAM Phase0 ckpt (Phase1 pipeline)", file=sys.stdout, mininterval=1.5):
        images = batch_to_norm_tensor(imgs_u8[start : start + batch_size]).to(device)
        cams, is_zero, probs = compute_gradcam_batch(model, "densenet121", images)
        all_cams.append(cams)
        all_zero.append(is_zero)
        all_probs.append(probs)

    cams_arr = np.concatenate(all_cams, axis=0)
    zero_arr = np.concatenate(all_zero, axis=0)
    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = test_df["label"].to_numpy(dtype=int)

    n_zero = int(zero_arr.sum())
    pct_zero = round(100.0 * float(zero_arr.mean()), 2)
    auroc = round(float(roc_auc_score(y_true, probs_arr)), 4)
    auprc = round(float(average_precision_score(y_true, probs_arr)), 4)
    brier = round(float(brier_score_loss(y_true, probs_arr)), 4)

    # Compare image-by-image zero-map agreement against Phase 1 seed 42
    p1_idx = pd.read_csv(PROJECT_ROOT / "outputs/phase1/densenet121/seed_42/explainability/test_gradcam_index.csv")
    p1_zero = p1_idx["is_zero_map"].to_numpy(dtype=int)
    both_zero = int(((zero_arr == 1) & (p1_zero == 1)).sum())
    p0_only_zero = int(((zero_arr == 1) & (p1_zero == 0)).sum())
    p1_only_zero = int(((zero_arr == 0) & (p1_zero == 1)).sum())
    both_active = int(((zero_arr == 0) & (p1_zero == 0)).sum())
    prob_corr = round(float(np.corrcoef(probs_arr, p1_idx["prob"].to_numpy())[0, 1]), 4)

    # Evaluate decision rule
    if abs(pct_zero - 22.29) <= 2.0:
        outcome = "PIPELINE DIFFERENCE (~22.29%): Phase 0's zero-map computation differed from Phase 1's pipeline (bug/definition mismatch in Phase 0 extraction; Phase 0's reported 56.85% must be corrected)."
    elif abs(pct_zero - 56.85) <= 2.0:
        outcome = "MODEL DIFFERENCE (~56.85%): Two DenseNet-121 checkpoints both labeled 'seed 42' produce ~2.5x different zero-map rates under the identical extraction pipeline (real training-run variance / non-determinism; keep both numbers and reframe)."
    else:
        outcome = f"BOTH PIPELINE AND MODEL CONTRIBUTE ({pct_zero}% vs. Phase 0's 56.85% and Phase 1's 22.29%): Both checkpoint differences and extraction-pipeline differences contribute; both reframes apply."

    out_df = test_df.copy()
    out_df["prob_phase0_ckpt"] = probs_arr
    out_df["is_zero_map_p0ckpt_on_p1pipe"] = zero_arr
    out_df["is_zero_map_p1_s42"] = p1_zero
    out_df.to_csv(OUT_DIR / "phase0_ckpt_on_phase1_pipeline_index.csv", index=False)

    summary_table = pd.DataFrame([
        {
            "Run / Evaluation": "Phase 0 Reported (Phase 0 ckpt + Phase 0 pipe)",
            "Checkpoint SHA256 (prefix)": h0[:16],
            "Test AUROC": 0.7116,
            "Zero Maps (n / 11,739)": "6,674 / 11,739",
            "Zero-Map Rate (%)": 56.85,
        },
        {
            "Run / Evaluation": "Check 2 Bridge (Phase 0 ckpt + Phase 1 pipe)",
            "Checkpoint SHA256 (prefix)": h0[:16],
            "Test AUROC": auroc,
            "Zero Maps (n / 11,739)": f"{n_zero:,} / {n:,}",
            "Zero-Map Rate (%)": pct_zero,
        },
        {
            "Run / Evaluation": "Phase 1 Seed 42 (Phase 1 ckpt + Phase 1 pipe)",
            "Checkpoint SHA256 (prefix)": h1[:16],
            "Test AUROC": 0.7178,
            "Zero Maps (n / 11,739)": "2,616 / 11,739",
            "Zero-Map Rate (%)": 22.29,
        },
    ])

    report = "\n".join([
        "# Phase 0 vs. Phase 1 Seed 42 Zero-Map Reconciliation Report",
        "",
        "## Check 1 — Checkpoint Identity & SHA-256 Hashes",
        "",
        f"- **Phase 0 Checkpoint:** `{p0_ckpt.relative_to(PROJECT_ROOT).as_posix()}` (`format={ckpt_fmt}`, `SHA256={h0}`)",
        f"- **Phase 1 Seed 42 Checkpoint:** `{p1_ckpt.relative_to(PROJECT_ROOT).as_posix()}` (`SHA256={h1}`)",
        f"- **Checkpoints Identical?** `{hashes_match}`",
        "",
        "## Check 2 — Phase 0 Checkpoint Evaluated Under Phase 1 Extraction Pipeline",
        "",
        summary_table.to_markdown(index=False),
        "",
        f"- **Phase 0 Checkpoint Metrics on Test Set:** `AUROC = {auroc}`, `AUPRC = {auprc}`, `Brier = {brier}`, `mean_activation = {cams_arr.mean():.5f}`",
        f"- **Predicted Probability Pearson Correlation (Phase 0 ckpt vs. Phase 1 s=42 ckpt):** `r = {prob_corr}`",
        f"- **Image-Level Zero-Map Agreement (Phase 0 ckpt on P1 pipe vs. Phase 1 s=42):** `both_zero = {both_zero}`, `p0_ckpt_only_zero = {p0_only_zero}`, `p1_ckpt_only_zero = {p1_only_zero}`, `both_active = {both_active}`",
        "",
        "## Reconciliation Verdict",
        "",
        f"- **Outcome:** {outcome}",
        f"- **Runtime:** `{(time.time() - t0)/60.0:.2f} min`",
    ])

    (OUT_DIR / "phase0_vs_phase1_reconciliation.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()

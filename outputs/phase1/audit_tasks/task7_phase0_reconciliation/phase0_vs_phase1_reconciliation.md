# Phase 0 vs. Phase 1 Seed 42 Zero-Map Reconciliation Report

## Check 1 — Checkpoint Identity & SHA-256 Hashes

- **Phase 0 Checkpoint:** `outputs/classification/checkpoints/best_densenet121.pth` (`format=raw_state_dict`, `SHA256=95237bed969d761fda9d26df3d8fde8f72ba0457a66b6c7f3e1a25d1db61450f`)
- **Phase 1 Seed 42 Checkpoint:** `outputs/phase1/densenet121/seed_42/checkpoints/best_densenet121_seed42.pth` (`SHA256=369a01adfbc0a04de8d7f624df4c1f4bbe3b14030a2a1e054658219114af568e`)
- **Checkpoints Identical?** `False`

## Check 2 — Phase 0 Checkpoint Evaluated Under Phase 1 Extraction Pipeline

| Run / Evaluation                               | Checkpoint SHA256 (prefix)   |   Test AUROC | Zero Maps (n / 11,739)   |   Zero-Map Rate (%) |
|:-----------------------------------------------|:-----------------------------|-------------:|:-------------------------|--------------------:|
| Phase 0 Reported (Phase 0 ckpt + Phase 0 pipe) | 95237bed969d761f             |       0.7116 | 6,674 / 11,739           |               56.85 |
| Check 2 Bridge (Phase 0 ckpt + Phase 1 pipe)   | 95237bed969d761f             |       0.7116 | 6,674 / 11,739           |               56.85 |
| Phase 1 Seed 42 (Phase 1 ckpt + Phase 1 pipe)  | 369a01adfbc0a04d             |       0.7178 | 2,616 / 11,739           |               22.29 |

- **Phase 0 Checkpoint Metrics on Test Set:** `AUROC = 0.7116`, `AUPRC = 0.3581`, `Brier = 0.1424`, `mean_activation = 0.04833`
- **Predicted Probability Pearson Correlation (Phase 0 ckpt vs. Phase 1 s=42 ckpt):** `r = 0.8704`
- **Image-Level Zero-Map Agreement (Phase 0 ckpt on P1 pipe vs. Phase 1 s=42):** `both_zero = 2281`, `p0_ckpt_only_zero = 4393`, `p1_ckpt_only_zero = 335`, `both_active = 4730`

## Reconciliation Verdict

- **Outcome:** MODEL DIFFERENCE (~56.85%): Two DenseNet-121 checkpoints both labeled 'seed 42' produce ~2.5x different zero-map rates under the identical extraction pipeline (real training-run variance / non-determinism; keep both numbers and reframe).
- **Runtime:** `22.43 min`
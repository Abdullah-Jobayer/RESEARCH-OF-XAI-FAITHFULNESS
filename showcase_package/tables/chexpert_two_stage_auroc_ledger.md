# CheXpert Two-Stage AUROC & Protocol Ledger

- Generated: `2026-12-19T12:27:35`
- **Stage 1**: Checkpoint selection / validation metadata (`outputs/requirement2` or `phase1`).
- **Stage 2**: Frozen frontal-only patient-disjoint evaluation (`run_chexpert_gradcam_faithfulness.py`, `--recalibrate-val-thresh`, `n = 29,031`).

| arch        |   seed | stage1_source   | stage1_is_chexpert_matched   |   stage1_val_auroc |   stage2_auroc |   stage2_brier |   stage2_zero_map_rate |   stage2_threshold_used | stage2_source_kind   |   stage2_n_test | included_in_pooled_tost   |
|:------------|-------:|:----------------|:-----------------------------|-------------------:|---------------:|---------------:|-----------------------:|------------------------:|:---------------------|----------------:|:--------------------------|
| densenet121 |     42 | requirement2    | True                         |             0.7195 |         0.7738 |         0.0587 |                 0.7638 |                 0.0709  | results_full_29031   |           29031 | True                      |
| densenet121 |    100 | requirement2    | True                         |             0.7153 |         0.7715 |         0.0592 |                 0.8116 |                 0.0575  | results_full_29031   |           29031 | True                      |
| densenet121 |   2026 | requirement2    | True                         |             0.7185 |         0.7727 |         0.059  |                 0.7717 |                 0.04846 | results_full_29031   |           29031 | True                      |
| resnet50    |     42 | phase1_fallback | False                        |             0.7064 |         0.7489 |         0.0612 |                 0.7195 |                 0.05914 | results_full_29031   |           29031 | True                      |
| resnet50    |    100 | phase1_fallback | False                        |             0.705  |         0.7751 |         0.0592 |                 0.7038 |                 0.06274 | results_full_29031   |           29031 | True                      |
| resnet50    |   2026 | requirement2    | True                         |             0.6848 |         0.734  |         0.0804 |                 0.0068 |                 0.20152 | results_full_29031   |           29031 | False                     |

## Detected Stage 1 vs. Stage 2 AUROC Differences (> 1e-4)
- densenet121 seed=42: Stage 1 AUROC (0.7195) != Stage 2 AUROC (0.7738) [delta=0.0543]
- densenet121 seed=100: Stage 1 AUROC (0.7153) != Stage 2 AUROC (0.7715) [delta=0.0562]
- densenet121 seed=2026: Stage 1 AUROC (0.7185) != Stage 2 AUROC (0.7727) [delta=0.0542]
- resnet50 seed=2026: Stage 1 AUROC (0.6848) != Stage 2 AUROC (0.7340) [delta=0.0492]

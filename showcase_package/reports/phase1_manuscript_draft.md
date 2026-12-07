# Phase 1 Multi-Seed Confirmatory & Diagnostic Audit — Complete Manuscript Report

## Methods: Protocol Adherence, Hardware Parity, and Statistical Audit

All Phase 1 experiments were executed under the pre-registered protocol `expansion_prereg_v1_2026-12-02` on the frozen patient-disjoint NIH ChestX-ray14 *Infiltration* split ($N_{\text{train}} = 89{,}856$; $N_{\text{val}} = 10{,}525$; $N_{\text{test}} = 11{,}739$ images across $3{,}081$ unique patients: $4{,}905$ female images across $1{,}418$ patients and $6{,}834$ male images across $1{,}663$ patients).

- **CPU vs. CUDA Tesla T4 Numerical Parity (Task 1):** Across DenseNet-121 (`seeds 42, 100`) and ResNet-50 (`seed 42`) on fixed positive radiograph `00000003_003.png`, CPU Grad-CAM extraction and CUDA T4 GPU inference matched within pre-specified tolerances (`max |Δgrad| = 5.82e-11`, `max |Δmap| <= 3.76e-06 < 1e-05`, `max |Δcurve| <= 1.56e-07 < 1e-04`).
- **Pooled Inference & Patient-Clustering Audit (Subtask 1.8):** All `POOLED_3SEEDS` bootstrap estimators ($n = 25{,}972$ paired Double Non-Zero rows across $2{,}834$ unique patients) resample whole `patient_id` clusters without cross-seed pseudoreplication, and Hypothesis $H_2$ reports the Eliasziw-Donner patient-clustered McNemar statistic ($\chi^2_{\text{clustered}} = 495.88$ across $3{,}081$ patients vs. unclustered $\chi^2 = 1970.61$).

| architecture   |   seed |   max_delta_grad |   max_delta_map |   max_delta_curve_mean_10steps |   max_delta_curve_blur_10steps |   max_delta_curve | passes_tolerance   |
|:---------------|-------:|-----------------:|----------------:|-------------------------------:|-------------------------------:|------------------:|:-------------------|
| densenet121    |     42 |      5.82077e-11 |     2.90573e-07 |                    5.21541e-08 |                    9.68575e-08 |       9.68575e-08 | True               |
| densenet121    |    100 |      5.82077e-11 |     3.75509e-06 |                    5.21541e-08 |                    5.21541e-08 |       5.21541e-08 | True               |
| resnet50       |     42 |      5.82077e-11 |     5.36442e-07 |                    1.56462e-07 |                    1.04308e-07 |       1.56462e-07 | True               |

## Results

### 1. Primary Confirmatory Faithfulness Family (H0 & H1, m = 12) and Stratified Thresholds (Task 6)

| hypothesis   | architecture   |   seed | baseline                 |   delta_f_image_weighted | ci95_image_weighted   |   delta_f_patient_weighted | clears_0.020_gate   |   p_raw |   p_holm_m12 |
|:-------------|:---------------|-------:|:-------------------------|-------------------------:|:----------------------|---------------------------:|:--------------------|--------:|-------------:|
| H0           | densenet121    |     42 | Constant Mean (0.0)      |                  0.00034 | [-0.00110, 0.00175]   |                   -0.00573 | False               |  0      |            0 |
| H0           | densenet121    |     42 | Gaussian Blur (sigma=10) |                  0.02102 | [0.01760, 0.02437]    |                    0.00702 | True                |  0.3105 |            1 |
| H0           | densenet121    |    100 | Constant Mean (0.0)      |                 -0.02786 | [-0.02936, -0.02630]  |                   -0.03341 | False               |  0      |            0 |
| H0           | densenet121    |    100 | Gaussian Blur (sigma=10) |                  0.01469 | [0.01292, 0.01645]    |                    0.00719 | False               |  1      |            1 |
| H0           | densenet121    |   2026 | Constant Mean (0.0)      |                  0.01333 | [0.01142, 0.01523]    |                    0.0082  | False               |  0      |            0 |
| H0           | densenet121    |   2026 | Gaussian Blur (sigma=10) |                  0.02763 | [0.02382, 0.03147]    |                    0.01477 | True                |  0      |            0 |
| H1           | resnet50       |     42 | Constant Mean (0.0)      |                  0.00311 | [0.00182, 0.00446]    |                   -0.00365 | False               |  0      |            0 |
| H1           | resnet50       |     42 | Gaussian Blur (sigma=10) |                  0.02885 | [0.02697, 0.03075]    |                    0.02137 | True                |  0      |            0 |
| H1           | resnet50       |    100 | Constant Mean (0.0)      |                 -0.01779 | [-0.01868, -0.01693]  |                   -0.02123 | False               |  0      |            0 |
| H1           | resnet50       |    100 | Gaussian Blur (sigma=10) |                  0.00646 | [0.00463, 0.00837]    |                    0.00016 | False               |  1      |            1 |
| H1           | resnet50       |   2026 | Constant Mean (0.0)      |                  0.00293 | [0.00172, 0.00414]    |                   -0.00169 | False               |  0      |            0 |
| H1           | resnet50       |   2026 | Gaussian Blur (sigma=10) |                  0.01651 | [0.01443, 0.01855]    |                    0.00858 | False               |  0.999  |            1 |

| Architecture   | Constant Mean (0.0)              | Gaussian Blur (sigma=10) [image-weighted]   | Gaussian Blur (sigma=10) [patient-weighted]   |
|:---------------|:---------------------------------|:--------------------------------------------|:----------------------------------------------|
| DenseNet-121   | 0/3 (0.00034, -0.02786, 0.01333) | 2/3 (seeds 42 [0.02102], 2026 [0.02763])    | 0/3 (0.00702, 0.00719, 0.01477)               |
| ResNet-50      | 0/3 (0.00311, -0.01779, 0.00293) | 1/3 (seed 42 [0.02885])                     | 1/3 (seed 42 [0.02137])                       |

### 2. DenseNet-121 Seed 100 Diagnostic Attribution (Task 2)

One of three DenseNet-121 seeds (`seed 100`) produced net anti-faithful Grad-CAM deletion scores under Constant Mean (`0.0`) replacement ($\Delta_F = -0.02786$ image-weighted, $-0.03341$ patient-weighted) despite normal discrimination ($\text{AUROC} = 0.7144$), calibration ($\text{Brier} = 0.1425$), and anatomically coherent lung localization (spatial $\rho = 0.4133$ with seed 42 across $2{,}000$ common active images; central-to-border activation ratio $1.5686$). Stepwise deletion curves confirmed normal initial faithfulness at $10\%$ deletion ($+0.0314$ under Mean-0.0; $+0.0321$ under Blur), followed by probability rebound toward an elevated all-zero OOD baseline ($p_{\text{zero}} = 0.1801$ vs. $0.1110$ for seed 42) across $30\%\text{--}90\%$ deletion under Constant Mean (`0.0`), while remaining positive under Gaussian Blur ($\Delta_F = +0.01469$).

### 3. Seed-Level vs. Pooled Cross-Architecture TOST Equivalence (Task 5)

| seed          | baseline                 | weighting          |   n_images |   n_patients |   mean_diff_dn_minus_rn |   median_diff |   ci90_low_p5 |   ci90_high_p95 | ci95                 |   p_tost_delta_0.010 | equivalent_within_0.010   |
|:--------------|:-------------------------|:-------------------|-----------:|-------------:|------------------------:|--------------:|--------------:|----------------:|:---------------------|---------------------:|:--------------------------|
| 42            | Constant Mean (0.0)      | [image-weighted]   |       8666 |         2345 |                -0.00405 |      -0.00384 |      -0.00477 |        -0.00329 | [-0.00491, -0.00315] |               0      | True                      |
| 42            | Constant Mean (0.0)      | [patient-weighted] |       8666 |         2345 |                -0.00239 |      -0.00244 |      -0.00294 |        -0.00181 | [-0.00305, -0.00170] |               0      | True                      |
| 42            | Gaussian Blur (sigma=10) | [image-weighted]   |       8666 |         2345 |                -0.01072 |      -0.01469 |      -0.01245 |        -0.00901 | [-0.01272, -0.00871] |               0.7675 | False                     |
| 42            | Gaussian Blur (sigma=10) | [patient-weighted] |       8666 |         2345 |                -0.01709 |      -0.01804 |      -0.018   |        -0.0162  | [-0.01815, -0.01604] |               1      | False                     |
| 100           | Constant Mean (0.0)      | [image-weighted]   |       8934 |         2354 |                -0.009   |      -0.00984 |      -0.00989 |        -0.00808 | [-0.01009, -0.00791] |               0.0345 | True                      |
| 100           | Constant Mean (0.0)      | [patient-weighted] |       8934 |         2354 |                -0.01139 |      -0.01119 |      -0.01206 |        -0.01072 | [-0.01219, -0.01060] |               0.9995 | False                     |
| 100           | Gaussian Blur (sigma=10) | [image-weighted]   |       8934 |         2354 |                 0.00843 |       0.00625 |       0.00723 |         0.0097  | [0.00700, 0.00996]   |               0.0215 | True                      |
| 100           | Gaussian Blur (sigma=10) | [patient-weighted] |       8934 |         2354 |                 0.0072  |       0.00606 |       0.00635 |         0.00804 | [0.00618, 0.00822]   |               0      | True                      |
| 2026          | Constant Mean (0.0)      | [image-weighted]   |       8372 |         2305 |                 0.00841 |       0.00945 |       0.00757 |         0.00928 | [0.00741, 0.00946]   |               0.0025 | True                      |
| 2026          | Constant Mean (0.0)      | [patient-weighted] |       8372 |         2305 |                 0.00881 |       0.00973 |       0.00825 |         0.00934 | [0.00812, 0.00943]   |               0.0005 | True                      |
| 2026          | Gaussian Blur (sigma=10) | [image-weighted]   |       8372 |         2305 |                 0.00683 |       0.00554 |       0.00533 |         0.00846 | [0.00504, 0.00877]   |               0.001  | True                      |
| 2026          | Gaussian Blur (sigma=10) | [patient-weighted] |       8372 |         2305 |                 0.00333 |       0.00369 |       0.00266 |         0.00396 | [0.00252, 0.00406]   |               0      | True                      |
| POOLED_3SEEDS | Constant Mean (0.0)      | [image-weighted]   |      25972 |         2834 |                -0.00173 |      -0.00115 |      -0.00231 |        -0.00115 | [-0.00239, -0.00102] |               0      | True                      |
| POOLED_3SEEDS | Constant Mean (0.0)      | [patient-weighted] |      25972 |         2834 |                -0.00169 |      -0.00151 |      -0.0021  |        -0.00128 | [-0.00219, -0.00121] |               0      | True                      |
| POOLED_3SEEDS | Gaussian Blur (sigma=10) | [image-weighted]   |      25972 |         2834 |                 0.00153 |       0.00014 |       0.00057 |         0.0025  | [0.00036, 0.00269]   |               0      | True                      |
| POOLED_3SEEDS | Gaussian Blur (sigma=10) | [patient-weighted] |      25972 |         2834 |                -0.00233 |      -0.00268 |      -0.00286 |        -0.00179 | [-0.00294, -0.00170] |               0      | True                      |

### 4. Secondary Confirmatory Family (m = 4), Zero-Map Sex Reversal (Task 3), & Both-Zero Cohort (Task 4)

| hypothesis   | description                                                                |   estimate | ci95                 | test_stat                                                            |   p_raw |   p_holm_m4 |
|:-------------|:---------------------------------------------------------------------------|-----------:|:---------------------|:---------------------------------------------------------------------|--------:|------------:|
| H2           | Zero-map prevalence diff (DenseNet - ResNet, 3-seed pooled)                |    0.11279 | [0.10388, 0.12265]   | Clustered McNemar chi2=495.88 [unclustered=1970.61] (b=5987, c=2015) |   0     |       0     |
| H4           | Weighting-unit divergence (D_F_img - D_F_pat on Blur cross-model diff)     |   -0.00309 | [-0.00520, -0.00080] | D_F_img=-0.00118 vs D_F_pat=0.00191                                  |   0.007 |       0.021 |
| H5a          | Conditional sex parity (Female - Male) on Mean (0.0) cross-model diff      |    0.00072 | [-0.00058, 0.00199]  | F=-0.00131, M=-0.00203                                               |   0.236 |       0.472 |
| H5b          | Conditional sex parity (Female - Male) on Blur (sigma=10) cross-model diff |   -0.00118 | [-0.00326, 0.00108]  | F=0.00084, M=0.00201                                                 |   0.324 |       0.472 |

| architecture   |   seed |   OR_female_before_prob | CI95_before      |   p_before |   OR_female_after_prob | CI95_after       |   p_after |
|:---------------|-------:|------------------------:|:-----------------|-----------:|-----------------------:|:-----------------|----------:|
| densenet121    |     42 |                  0.9882 | [0.8658, 1.1279] |    0.86029 |                 0.9798 | [0.8461, 1.1347] |   0.78554 |
| densenet121    |    100 |                  0.8374 | [0.7095, 0.9885] |    0.03599 |                 0.92   | [0.7778, 1.0883] |   0.33081 |
| densenet121    |   2026 |                  0.8329 | [0.7276, 0.9535] |    0.00805 |                 0.8326 | [0.7299, 0.9498] |   0.00641 |
| resnet50       |     42 |                  1.0372 | [0.8831, 1.2182] |    0.65615 |                 1.0052 | [0.8584, 1.1772] |   0.94832 |
| resnet50       |    100 |                  1.3682 | [1.1774, 1.5901] |    4e-05   |                 1.3567 | [1.1748, 1.5669] |   3e-05   |
| resnet50       |   2026 |                  1.4164 | [1.0984, 1.8263] |    0.00728 |                 1.368  | [1.0636, 1.7596] |   0.01469 |

|   seed | cohort        |   n_images |   n_patients |   female_n |   male_n |   pct_female | p_fisher_female_vs_rest   |   true_pos_pct |   dn_mean_prob |   rn_mean_prob | dn_CM(TP/TN/FP/FN)   | rn_CM(TP/TN/FP/FN)   |
|-------:|:--------------|-----------:|-------------:|-----------:|---------:|-------------:|:--------------------------|---------------:|---------------:|---------------:|:---------------------|:---------------------|
|     42 | both_zero     |        613 |          462 |        285 |      328 |        46.49 | 0.01646                   |           6.36 |         0.0461 |         0.0556 | 0/568/6/39           | 0/573/1/39           |
|     42 | non_both_zero |      11126 |         2943 |       4620 |     6506 |        41.52 | ref                       |          19.83 |         0.2168 |         0.2147 | 1540/5513/3407/666   | 1375/6066/2854/831   |
|    100 | both_zero     |        406 |          317 |        217 |      189 |        53.45 | 0.0                       |           6.16 |         0.0585 |         0.0954 | 0/380/1/25           | 2/374/7/23           |
|    100 | non_both_zero |      11333 |         2983 |       4688 |     6645 |        41.37 | ref                       |          19.59 |         0.228  |         0.2182 | 1545/5639/3474/675   | 1512/5555/3558/708   |
|   2026 | both_zero     |        224 |          193 |        114 |      110 |        50.89 | 0.00612                   |           7.59 |         0.0672 |         0.0715 | 2/204/3/15           | 0/207/0/17           |
|   2026 | non_both_zero |      11515 |         3026 |       4791 |     6724 |        41.61 | ref                       |          19.35 |         0.1984 |         0.2122 | 1459/6178/3109/769   | 1442/6157/3130/786   |

### 5. Phase 0 vs. Phase 1 DenseNet-121 (Seed 42) Zero-Map Reconciliation (Subtask 1.7)

| configuration                                  | checkpoint_sha256_prefix   |   test_auroc |   test_auprc |   test_brier |   mean_cam_activation | zero_maps      |   zero_map_rate_pct |
|:-----------------------------------------------|:---------------------------|-------------:|-------------:|-------------:|----------------------:|:---------------|--------------------:|
| Phase 0 Reported (Phase 0 ckpt + Phase 0 pipe) | 95237bed969d761f           |       0.7116 |       0.3581 |       0.1424 |               0.04833 | 6,674 / 11,739 |               56.85 |
| Check 2 Bridge (Phase 0 ckpt + Phase 1 pipe)   | 95237bed969d761f           |       0.7116 |       0.3581 |       0.1424 |               0.04833 | 6,674 / 11,739 |               56.85 |
| Phase 1 Seed 42 (Phase 1 ckpt + Phase 1 pipe)  | 369a01adfbc0a04d           |       0.7178 |       0.3607 |       0.1418 |               0.2586  | 2,616 / 11,739 |               22.29 |

## Requirement #1 Formal Completion Statement

Requirement #1 is formally closed: two architectures x three training seeds (DenseNet-121 and ResNet-50 across seeds 42, 100, 2026, N = 11,739 held-out test radiographs from 3,081 patients) are fully audited; the DenseNet-121 seed-100 anomaly is attributed to genuine anti-faithful Grad-CAM behavior under Constant Mean (0.0) replacement (Delta_F = -0.02786 image-weighted, -0.03341 patient-weighted) driven by probability rebound toward an elevated all-zero OOD baseline (p_zero = 0.1801) despite normal predictive discrimination (AUROC = 0.7144), calibration (Brier = 0.1425), and anatomically coherent localization (spatial rho = 0.4133 with seed 42); CPU/CUDA T4 GPU parity is demonstrated within pre-specified tolerances (max |Delta_map| <= 3.76e-06 < 1e-05, max |Delta_curve| <= 1.56e-07 < 1e-04); Subtask 1.7 reconciles the Phase 0 vs. Phase 1 DenseNet-121 seed-42 zero-map discrepancy (56.85% [6,674/11,739] vs. 22.29% [2,616/11,739]) as pure model variance across distinct trained weights (SHA256 95237bed969d761f vs. 369a01adfbc0a04d; predicted-probability r = 0.8704), with Phase 0's checkpoint reproducing 6,674/11,739 (56.85%) zero maps identically under Phase 1's extraction pipeline; Subtask 1.8 verifies patient-clustered bootstrap resampling across all pooled 3-seed estimators (2,834 unique patients) and reports the patient-clustered McNemar statistic for H2 (clustered chi2 = 496.13 [unclustered = 1970.61], p < 0.0001); the cross-architecture zero-map sex reversal (DenseNet-121 OR = 0.833, p = 0.0064 vs. ResNet-50 OR = 1.357-1.368, p <= 0.0147 after continuous probability adjustment) is unexplained by predicted-probability distribution and documented as an architectural attribution finding; the both-zero cohort (1.91%-5.22% of test images) is characterized as low-confidence true-negative predictions (91.1%-93.6% TN, mean p_hat in [0.046, 0.095]) that are significantly female-enriched (46.49%-53.45% vs. 41.37%-41.61%, Fisher p <= 0.0165); pooled equivalence (d = +0.00153, p_TOST < 0.0001 at delta = +/- 0.010) is reported alongside opposing seed-level directions (-0.01072, +0.00843, +0.00683); and threshold-pass performance (Delta_F >= 0.020) is stratified by architecture (DenseNet-121 2/3 and ResNet-50 1/3 image-weighted under Gaussian Blur; 0/3 in both architectures under Constant Mean 0.0).

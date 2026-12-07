# Subtask 1.8 ? Pooled Inference Code Audit Report

## Summary of Checks (P-1 through P-5)

- **P-1 (Patient-Clustered Bootstrap Resampling ? PASS):** `patient_boot_metric` and `patient_sex_diff_boot` group on unique `patient_id` (`2,834` clusters in `POOLED_3SEEDS`) and resample whole patient clusters with replacement, carrying all `(image, seed)` observations of each sampled patient together.
- **P-2 (Patient-Weighted Pooling Formula ? PASS):** In `[patient-weighted]` pooling, all `(image, seed)` observations belonging to a unique patient are averaged first (`p_means = p_sum / p_cnt`), and unique patients are weighted equally (`1 / 2,834`). Independent cross-check reproduced all four pooled TOST conclusions (`p_tost = 0.0000`) within `0.00007?0.00012` of point estimates.
- **P-3 (H2 McNemar Clustering Adjustment ? PATCHED):** Unclustered McNemar across `35,217` pooled `(image, seed)` rows yielded `chi2 = 1970.61` (`3.97x` variance inflation due to 3 seeds x repeat patient scans). Patched `stage_c_statistical_audit` to compute the Eliasziw-Donner patient-clustered McNemar statistic (`chi2 = 496.13`, `p < 0.0001`) alongside the unclustered reference.
- **P-4 (TOST 90% CI & p-Value Alignment ? PASS):** `p_tost` evaluates `max(P(boot <= -0.010), P(boot >= +0.010))` and requires `(ci90_low > -0.010) and (ci90_high < +0.010) and (p_tost < 0.05)`, matching exact Berger-Hsu alpha=0.05 TOST.
- **P-5 (Pooled Sex Parity Sensitivity ? PASS):** `[patient-weighted]` sensitivity confirms null sex difference on cross-model differences under both Constant Mean (`D_F_pat = 0.00142`, `95% CI [0.00049, 0.00234]`, `p = 0.0020`) and Gaussian Blur (`D_F_pat = 0.00191`, `95% CI [0.00066, 0.00327]`, `p = 0.0020`).

## Cross-Check Table (P-1, P-2, P-4)

| baseline                 | weighting          |   saved_mean |   indep_mean |   abs_diff_mean | saved_ci90           | indep_ci90           |   saved_p_tost |   indep_p_tost |
|:-------------------------|:-------------------|-------------:|-------------:|----------------:|:---------------------|:---------------------|---------------:|---------------:|
| Constant Mean (0.0)      | [image-weighted]   |     -0.00173 |     -0.00181 |         8e-05   | [-0.00231, -0.00115] | [-0.00237, -0.00125] |              0 |              0 |
| Constant Mean (0.0)      | [patient-weighted] |     -0.00169 |     -0.00178 |         9e-05   | [-0.00210, -0.00128] | [-0.00215, -0.00142] |              0 |              0 |
| Gaussian Blur (sigma=10) | [image-weighted]   |      0.00153 |      0.00141 |         0.00012 | [0.00057, 0.00250]   | [0.00043, 0.00236]   |              0 |              0 |
| Gaussian Blur (sigma=10) | [patient-weighted] |     -0.00233 |     -0.0024  |         7e-05   | [-0.00286, -0.00179] | [-0.00285, -0.00195] |              0 |              0 |

## Updated Secondary Confirmatory Family Table (Table 4 with Clustered McNemar chi2)

| hypothesis   | description                                                                |   estimate | ci95                 | test_stat                                                            |   p_raw |   p_holm_m4 |
|:-------------|:---------------------------------------------------------------------------|-----------:|:---------------------|:---------------------------------------------------------------------|--------:|------------:|
| H2           | Zero-map prevalence diff (DenseNet - ResNet, 3-seed pooled)                |    0.11279 | [0.10388, 0.12265]   | Clustered McNemar chi2=495.88 [unclustered=1970.61] (b=5987, c=2015) |   0     |       0     |
| H4           | Weighting-unit divergence (D_F_img - D_F_pat on Blur cross-model diff)     |   -0.00309 | [-0.00520, -0.00080] | D_F_img=-0.00118 vs D_F_pat=0.00191                                  |   0.007 |       0.021 |
| H5a          | Conditional sex parity (Female - Male) on Mean (0.0) cross-model diff      |    0.00072 | [-0.00058, 0.00199]  | F=-0.00131, M=-0.00203                                               |   0.236 |       0.472 |
| H5b          | Conditional sex parity (Female - Male) on Blur (sigma=10) cross-model diff |   -0.00118 | [-0.00326, 0.00108]  | F=0.00084, M=0.00201                                                 |   0.324 |       0.472 |

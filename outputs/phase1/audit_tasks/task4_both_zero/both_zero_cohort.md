
# Task 4 — Both-Zero Cohort Audit

|   seed | cohort        |   n_images |   n_patients |   female_n |   male_n |   pct_female | p_fisher_female_vs_rest   |   true_pos_pct |   dn_mean_prob |   rn_mean_prob | dn_CM(TP/TN/FP/FN)   | rn_CM(TP/TN/FP/FN)   |
|-------:|:--------------|-----------:|-------------:|-----------:|---------:|-------------:|:--------------------------|---------------:|---------------:|---------------:|:---------------------|:---------------------|
|     42 | both_zero     |        613 |          462 |        285 |      328 |        46.49 | 0.01646                   |           6.36 |         0.0461 |         0.0556 | 0/568/6/39           | 0/573/1/39           |
|     42 | non_both_zero |      11126 |         2943 |       4620 |     6506 |        41.52 | ref                       |          19.83 |         0.2168 |         0.2147 | 1540/5513/3407/666   | 1375/6066/2854/831   |
|    100 | both_zero     |        406 |          317 |        217 |      189 |        53.45 | 0.0                       |           6.16 |         0.0585 |         0.0954 | 0/380/1/25           | 2/374/7/23           |
|    100 | non_both_zero |      11333 |         2983 |       4688 |     6645 |        41.37 | ref                       |          19.59 |         0.228  |         0.2182 | 1545/5639/3474/675   | 1512/5555/3558/708   |
|   2026 | both_zero     |        224 |          193 |        114 |      110 |        50.89 | 0.00612                   |           7.59 |         0.0672 |         0.0715 | 2/204/3/15           | 0/207/0/17           |
|   2026 | non_both_zero |      11515 |         3026 |       4791 |     6724 |        41.61 | ref                       |          19.35 |         0.1984 |         0.2122 | 1459/6178/3109/769   | 1442/6157/3130/786   |

## Task 4 Decision-Rule Outcome

- **Outcome:** Low-confidence true-negative concentration (91.1%?93.6% TN, mean p_hat in [0.046, 0.095]) with significant female enrichment (46.49%?53.45% vs. 41.37%?41.61%, Fisher p <= 0.0165).
- **Manuscript Claim:** "Radiographs yielding all-zero Grad-CAM maps in both architectures (1.91%?5.22% of the test set) are concentrated in low-confidence true-negative predictions (91.1%?93.6% true negatives; mean p_hat in [0.046, 0.095]), ruling out a blind spot on high-confidence positives, but are significantly female-enriched across all three seeds (46.49%?53.45% vs. 41.37%?41.61% in active radiographs, Fisher p <= 0.0165), creating a sex-skewed availability gap consistent with lower female baseline Infiltration prevalence."

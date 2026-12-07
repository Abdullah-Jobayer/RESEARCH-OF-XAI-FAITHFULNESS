
# Task 3 — Cross-Architecture Zero-Map Sex Reversal Diagnostic

## 3a. Predicted Probability Distribution by Sex, Seed, and Architecture

| architecture   |   seed | sex    |   n_images |   n_patients |   infiltration_prev_pct |   mean_prob |   median_prob |     Q1 |     Q3 |   pct_above_thresh |   pct_zero_map |
|:---------------|-------:|:-------|-----------:|-------------:|------------------------:|------------:|--------------:|-------:|-------:|-------------------:|---------------:|
| densenet121    |     42 | Female |       4905 |         1418 |                   16.64 |      0.1912 |        0.1544 | 0.0836 | 0.2467 |              38.04 |          23.28 |
| densenet121    |     42 | Male   |       6834 |         1663 |                   20.91 |      0.2198 |        0.1699 | 0.0899 | 0.3207 |              45.17 |          21.57 |
| densenet121    |    100 | Female |       4905 |         1418 |                   16.64 |      0.2112 |        0.1764 | 0.1008 | 0.2806 |              39.37 |          11.44 |
| densenet121    |    100 | Male   |       6834 |         1663 |                   20.91 |      0.23   |        0.1903 | 0.1016 | 0.3376 |              45.2  |          12.06 |
| densenet121    |   2026 | Female |       4905 |         1418 |                   16.64 |      0.1816 |        0.1414 | 0.096  | 0.2174 |              34.9  |          26.91 |
| densenet121    |   2026 | Male   |       6834 |         1663 |                   20.91 |      0.2062 |        0.1512 | 0.095  | 0.2671 |              41.86 |          27.93 |
| resnet50       |     42 | Female |       4905 |         1418 |                   16.64 |      0.19   |        0.1522 | 0.0996 | 0.2378 |              31.05 |           9.85 |
| resnet50       |     42 | Male   |       6834 |         1663 |                   20.91 |      0.2182 |        0.1704 | 0.1102 | 0.309  |              39.61 |           8.59 |
| resnet50       |    100 | Female |       4905 |         1418 |                   16.64 |      0.1977 |        0.1584 | 0.1158 | 0.2299 |              38.49 |          18.78 |
| resnet50       |    100 | Male   |       6834 |         1663 |                   20.91 |      0.2256 |        0.1734 | 0.1235 | 0.2851 |              46.69 |          13.24 |
| resnet50       |   2026 | Female |       4905 |         1418 |                   16.64 |      0.1885 |        0.1484 | 0.1013 | 0.2249 |              33.23 |           3.85 |
| resnet50       |   2026 | Male   |       6834 |         1663 |                   20.91 |      0.2246 |        0.1694 | 0.1126 | 0.2979 |              43.05 |           2.53 |

## 3b. Sensitivity Test: Cluster-Robust Zero-Map Logistic Regression With vs. Without Continuous Predicted Probability

| architecture   |   seed |   OR_female_before_prob | CI95_before      |   p_before |   OR_female_after_prob | CI95_after       |   p_after |
|:---------------|-------:|------------------------:|:-----------------|-----------:|-----------------------:|:-----------------|----------:|
| densenet121    |     42 |                  0.9882 | [0.8658, 1.1279] |    0.86029 |                 0.9798 | [0.8461, 1.1347] |   0.78554 |
| densenet121    |    100 |                  0.8374 | [0.7095, 0.9885] |    0.03599 |                 0.92   | [0.7778, 1.0883] |   0.33081 |
| densenet121    |   2026 |                  0.8329 | [0.7276, 0.9535] |    0.00805 |                 0.8326 | [0.7299, 0.9498] |   0.00641 |
| resnet50       |     42 |                  1.0372 | [0.8831, 1.2182] |    0.65615 |                 1.0052 | [0.8584, 1.1772] |   0.94832 |
| resnet50       |    100 |                  1.3682 | [1.1774, 1.5901] |    4e-05   |                 1.3567 | [1.1748, 1.5669] |   3e-05   |
| resnet50       |   2026 |                  1.4164 | [1.0984, 1.8263] |    0.00728 |                 1.368  | [1.0636, 1.7596] |   0.01469 |

## Task 3 Decision-Rule Outcome

- **Outcome:** Unexplained by predicted-probability distribution (Option 3).
- **Manuscript Claim:** "The cross-architecture sex reversal in zero-map prevalence?where female radiographs exhibit lower zero-map odds in DenseNet-121 (OR = 0.833, p = 0.0064 in seed 2026) but higher zero-map odds in ResNet-50 (OR = 1.357?1.368, p <= 0.0147 in seeds 100 and 2026) even after controlling for continuous predicted probability?is not explained by predicted-probability distributions or operating-point shifts and is reported as an unexplained architectural attribution property requiring last-layer feature-map analysis."

# Task 1 & Task 2 Report — Zero-Map Regression Sensitivity & Infiltration Prevalence by Sex

## Task 1 — Zero-Map Logistic Regression Sensitivity (Patient-Clustered SEs, No `pred` Overadjustment)
- **One-line interpretation:** Adding age and scan frequency attenuates the female zero-map odds ratio from aOR=1.2511 (p=0.0973) to aOR=1.0176 (p=0.8531), adding true label yields aOR=0.9946 (p=0.9531), and entering predicted probability reverses the association to aOR=0.7947 (95% CI [0.6748, 0.9359], p=0.0059; aOR=0.7427, p=0.0004 with image features).
- **Mechanistic interpretation:** When predicted probability enters the model, the sex coefficient shifts below unity and reverses sign, indicating mediation (sex -> operating point -> predicted probability -> zero-map) rather than direct confounding.

| Specification | $n_{\text{img}}$ / $n_{\text{pat}}$ | Female aOR | 95% CI | $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| 1. Sex only (unadjusted) | 11739 / 3081 | 1.2511 | [0.9600, 1.6305] | 0.0973 |
| 2. Sex + age + scan frequency | 11739 / 3081 | 1.0176 | [0.8461, 1.2238] | 0.8531 |
| 3. Sex + age + scan frequency + true label | 11739 / 3081 | 0.9946 | [0.8314, 1.1899] | 0.9531 |
| 4. Sex + age + scan frequency + true label + predicted probability [PRIMARY ADJUSTED] | 11739 / 3081 | 0.7947 | [0.6748, 0.9359] | 0.0059 |
| 5. Sex + age + scan frequency + true label + predicted probability + image characteristics | 11739 / 3081 | 0.7427 | [0.6307, 0.8746] | 0.0004 |

## Task 2 — Infiltration Prevalence by Sex
- **Female:** `816/4905` (`0.1664`, 95% CI `[0.1476, 0.1841]`)
- **Male:** `1429/6834` (`0.2091`, 95% CI `[0.1854, 0.2313]`)
- **Risk Difference (Female − Male):** `-0.0427 [-0.0713, -0.0131]` ($p = 0.005$)

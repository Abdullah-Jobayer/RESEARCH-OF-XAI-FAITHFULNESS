# Stage 1 — Dataset Feasibility Report

- **Dataset:** NIH_Chest_Xray
- **Target Finding:** Infiltration
- **Gate 1 Status:** **PASS**

## Summary Metrics
| metric                         | value        |
|:-------------------------------|:-------------|
| total_images_in_csv            | 112120       |
| images_found_locally           | 112120       |
| unique_patients                | 30805        |
| mean_images_per_patient        | 3.64         |
| max_images_per_patient         | 184          |
| target_finding                 | Infiltration |
| positive_images                | 19894        |
| positive_image_prevalence      | 0.1774       |
| positive_patients              | 8035         |
| missing_sex_records            | 0            |
| missing_age_records            | 0            |
| patients_with_inconsistent_sex | 0            |

## Patient-Level Demographic Distribution (Est. 10% Test Split)
| sex   |   total_patients |   positive_patients |   total_images |   mean_age |   median_age |   negative_patients |   positive_rate |   est_test_patients |   est_test_positives |
|:------|-----------------:|--------------------:|---------------:|-----------:|-------------:|--------------------:|----------------:|--------------------:|---------------------:|
| F     |            14175 |                3517 |          48780 |    44.9117 |           46 |               10658 |          0.2481 |                1417 |                  351 |
| M     |            16630 |                4518 |          63340 |    46.425  |           48 |               12112 |          0.2717 |                1663 |                  451 |

## Gate 1 Checks
- Group `F`: est. test patients = 1417 (min 100), est. test positives = 351 (min 20) -> PASS
- Group `M`: est. test patients = 1663 (min 100), est. test positives = 451 (min 20) -> PASS

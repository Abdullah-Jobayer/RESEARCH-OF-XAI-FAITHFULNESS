# Task 6 ? Architecture-Stratified Threshold Performance (Delta_F >= 0.020)

| Architecture | Constant Mean (0.0) | Gaussian Blur (sigma=10) [image-weighted] | Gaussian Blur (sigma=10) [patient-weighted] |
| :--- | :---: | :---: | :---: |
| DenseNet-121 | 0/3 | 2/3 (seeds 42, 2026) | 0/3 |
| ResNet-50 | 0/3 | 1/3 (seed 42) | 1/3 (seed 42) |

> "Under the primary Constant Mean (0.0) baseline, no run in either architecture cleared the pre-registered Delta_F >= 0.020 practical threshold (0/3 DenseNet-121, 0/3 ResNet-50). Under Gaussian Blur (sigma = 10) with image-weighted aggregation, two of three DenseNet-121 runs (seeds 42 and 2026) and one of three ResNet-50 runs (seed 42) cleared Delta_F >= 0.020 (0/3 and 1/3 under patient-weighted aggregation), indicating that practical threshold attainment is sensitive to architecture, training initialization, and aggregation unit."

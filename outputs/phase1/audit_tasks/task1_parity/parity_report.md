# Task 1 — CPU vs. CUDA T4 GPU Numerical Parity Report

- **GPU Hardware:** `Tesla T4`
- **Fixed Test Radiograph:** `00000003_003.png` (`patient_id=3`, `sex=Female`, `label=1`)
- **Pre-Specified Tolerances:** `max |Δmap| < 1e-05`, `max |Δdeletion_curve| < 1e-04` (across the 10 deletion fractions `10%–100%`)

## Parity Comparison Table (CPU vs. CUDA GPU)

| architecture   |   seed |   max_delta_grad |   max_delta_map |   max_delta_curve_mean_10steps |   max_delta_curve_blur_10steps |   max_delta_curve | passes_tolerance   |
|:---------------|-------:|-----------------:|----------------:|-------------------------------:|-------------------------------:|------------------:|:-------------------|
| densenet121    |     42 |      5.82077e-11 |     2.90573e-07 |                    5.21541e-08 |                    9.68575e-08 |       9.68575e-08 | True               |
| densenet121    |    100 |      5.82077e-11 |     3.75509e-06 |                    5.21541e-08 |                    5.21541e-08 |       5.21541e-08 | True               |
| resnet50       |     42 |      5.82077e-11 |     5.36442e-07 |                    1.56462e-07 |                    1.04308e-07 |       1.56462e-07 | True               |

## Manuscript Sentences & Decision-Rule Verdict

- **(densenet121, seed 42):** "CPU and GPU Grad-CAM generation were numerically equivalent for densenet121 (seed 42), with max |Δmap| = 2.91e-07 and max |Δcurve| = 9.69e-08 (tolerance 1e-05 for maps, 1e-04 for deletion curves)."
- **(densenet121, seed 100):** "CPU and GPU Grad-CAM generation were numerically equivalent for densenet121 (seed 100), with max |Δmap| = 3.76e-06 and max |Δcurve| = 5.22e-08 (tolerance 1e-05 for maps, 1e-04 for deletion curves)."
- **(resnet50, seed 42):** "CPU and GPU Grad-CAM generation were numerically equivalent for resnet50 (seed 42), with max |Δmap| = 5.36e-07 and max |Δcurve| = 1.56e-07 (tolerance 1e-05 for maps, 1e-04 for deletion curves)."

**Decision-Rule Verdict:** `PASS — Proceed to Task 2 (Seed 100 Diagnostic).`
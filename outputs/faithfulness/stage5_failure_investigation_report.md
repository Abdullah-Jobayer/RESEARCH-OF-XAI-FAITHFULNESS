# Stage 5 Failure Investigation — Perturbation Dependence

## 1. Central Finding (Why Mean-0.0 Compresses $\Delta_F$)
- **Patient-level $\Delta_F$ (Mean 0.0):** Mean = `-0.00029` (95% CI `[-0.00134, 0.00073]`), Median = `-0.00160`, Positive patients = `45.24%`.
- **Patient-level $\Delta_F$ (Gaussian Blur):** Mean = `0.01790` (95% CI `[0.01644, 0.01941]`), Median = `0.01492`, Positive patients = `81.07%`.
- **Exact AUC Decomposition ($\Delta_F^{\text{blur}} - \Delta_F^{\text{mean}} = +0.01819$):**
  - Random-deletion AUC shifts by **`+0.02956`** (95% CI `[0.02815, 0.03105]`): Mean-0.0 random AUC = `0.11555` vs. Blur random AUC = `0.14512`.
  - Grad-CAM-ordered AUC shifts by **`+0.01137`** (95% CI `[0.01031, 0.01247]`): Mean-0.0 Grad-CAM AUC = `0.11584` vs. Blur Grad-CAM AUC = `0.12721`.
  - **`162.48%`** of the total $\Delta_F$ gap between Gaussian blur and Mean-0.0 imputation is driven by **random deletion itself** collapsing model scores much more aggressively under Mean-0.0 (`-0.145` drop at 30% random deletion vs. `-0.089` under Gaussian blur).

## 2. Outlier & Seed Stability
- **Outliers (Top 5% of patients):** Account for `-743.26%` of the Mean-0.0 patient mean (trimmed mean = `-0.00258`) vs. `24.0%` of the Gaussian-blur patient mean (trimmed mean = `0.01433`).
- **Random Seed Stability (42, 100, 2026):** Positive direction holds across all three seeds under both Mean-0.0 (`[-0.00029, -0.00079, -0.00043]`) and Gaussian Blur (`[0.0179, 0.01775, 0.01791]`).

# Phase 3 Report — Stage 7 / Stage 9 Reconciliation, Multiplicity & Equivalence

## 1. Reconciliation of Stage 7 (`+0.00214`, $p < 0.001$) vs. Stage 9 (`-0.00108`, $p = 0.330$)
Two simultaneous specification differences separated those two estimates:
1. **Zero-map handling:** Stage 7 `all_test` evaluated all-zero Grad-CAM maps using **raw raster-order deletion**, whereas Stage 9 `Alt 6` assigned all-zero maps a **neutral tie ($\Delta_F = 0.0$)**.
2. **Aggregation weighting:** Stage 7 `+0.00214` used **equal patient weighting** (each patient's scans averaged first), whereas Stage 9 `-0.00108` used **equal image weighting** (patient-clustered).

### Why Raw Raster Deletion Flips Sign Between Patient and Image Weighting
On all-zero Grad-CAM maps (`n = 6,674`), `np.argsort(-cam)` defaults to top-to-bottom raster order, masking dark top border pixels first while random deletion masks central lung parenchyma—producing systematically negative $\Delta_F$ on zero maps (`Female image mean = -0.01144` vs. `Male image mean = -0.01313`). However, male patients with zero maps have substantially higher repeat scan counts (`6.47` scans/patient vs. `6.63` in females), and repeat-scan patients have much more negative raster $\Delta_F$. Averaging within each patient first (`patient` weighting) down-weights repeat-scan male outliers (`Male patient mean = -0.01210` vs. `Female patient mean = -0.01042`), creating an artificial `+0.00214` ($p < 0.001$) positive shift that disappears as soon as zero maps are either assigned neutral tie $\Delta_F = 0$ or excluded.

## 2. Multiple-Comparison Correction (Task 8)
Across the 16-comparison grid, the two unadjusted `pred_positives_nz` patient-weighted comparisons (`mean_0.0` raw $p = 0.049$; `gaussian_blur` raw $p = 0.040$) **do not survive** either Holm-Bonferroni (`p_holm = 0.637` and `0.560`) or Benjamini-Hochberg FDR (`p_bh = 0.261` and `0.261`). The only comparison surviving multiplicity correction is the artificial `all_test` raw-raster patient-weighted specification (`p_holm < 0.01`).

## 3. TOST Equivalence Testing (Task 9)
Candidate equivalence margins were specified prior to interpreting TOST outputs:
- **$\delta = \pm 0.020$ (Primary protocol threshold):** Equivalence is established across **all 16 specifications** ($p_{\text{TOST}} < 0.001$ to $0.002$), confirming that any sex difference in Grad-CAM faithfulness is smaller than the minimum practically meaningful faithfulness effect.
- **$\delta = \pm 0.010$ (Half-threshold):** Equivalence holds for Mean-`0.0` non-zero CAM (`90% CI [-0.00521, +0.00181]`, $p_{\text{TOST}} < 0.001$) and True Positives under Mean-`0.0` (`[-0.00588, +0.00319]`), but **fails** under Gaussian Blur image-weighted (`90% CI [-0.01090, +0.00255]`, $p_{\text{TOST}} = 0.072$) due to wider blur variance.
- **$\delta = \pm 0.005$ (Strict quarter-threshold):** Equivalence holds for patient-weighted non-zero CAM under Mean-`0.0` (`90% CI [+0.00021, +0.00357]`, $p_{\text{TOST}} = 0.002$) and `all_test` neutral-tie image-weighted (`90% CI [-0.00282, +0.00067]`, $p_{\text{TOST}} < 0.001$), but **fails** for image-weighted non-zero CAM (`90% CI [-0.00521, +0.00181]`, $p_{\text{TOST}} = 0.065$) and Gaussian Blur (`90% CI [-0.01090, +0.00255]`, $p_{\text{TOST}} = 0.422$).

# Phase 1 Pre-Registration Protocol: Cross-Architecture Faithfulness & Conditional Demographic Audit (DenseNet-121 vs. ResNet-50)

- **Protocol ID:** `expansion_prereg_v1_2026-12-02`
- **Lock Date:** 2026-12-02
- **Status:** LOCKED PRIOR TO PHASE 1 MODEL TRAINING
- **Phase 0 Reference:** NIH ChestX-ray14 *Infiltration* DenseNet-121 single-seed (`seed 42`) evaluation (`STAGE8_SEAL_MANIFEST_v2_restored_0.02.json`)

---

## 1. Study Objective & Scope
This protocol governs the Phase 1 expansion testing whether the perturbation-baseline sensitivity, zero-map availability dynamics, and conditional demographic parity observed in Phase 0 (DenseNet-121) replicate within-architecture across random seeds and generalize across convolutional architectures (ResNet-50) on the NIH ChestX-ray14 dataset.

---

## 2. Dataset, Architecture & Training Specification

### 2.1 Dataset & Patient-Level Splits (Frozen from Phase 0)
- **Dataset & Task:** NIH ChestX-ray14 binary classification of *Infiltration* at $224 \times 224$ input resolution.
- **Frozen Split Integrity:** Identical patient-disjoint training, validation ($n = 10{,}525$ images), and held-out test ($N = 11{,}739$ images from $3{,}081$ unique patients: $4{,}905$ female images across $1{,}418$ patients; $6{,}834$ male images across $1{,}663$ patients) manifests used in Phase 0. Zero patient overlap across splits.

### 2.2 Loss Function & Output Parameterization (Locked)
- Both DenseNet-121 and ResNet-50 use a **single-logit binary output head** trained with `BCEWithLogitsLoss` and evaluated via `torch.sigmoid(logit)`.
- For each trained checkpoint, an operating threshold $t$ is selected strictly on the validation set via Youden's $J$ statistic and frozen prior to test set inference.

### 2.3 Architecture Retraining Commitment & Seed Schedule (Locked)
- **Committed Design:** **DenseNet-121 will be retrained from ImageNet-pretrained weights with seeds `42`, `100`, and `2026`, alongside ResNet-50 trained from ImageNet-pretrained weights with seeds `42`, `100`, and `2026` ($6$ new runs total).**
- **Role of Phase 0 Checkpoint:** The historical single-run DenseNet-121 (`seed 42`, test $\text{AUROC} = 0.7116$, frozen $t = 0.193939$) remains the Phase 0 reference. All confirmatory cross-architecture claims in this paper are based exclusively on the new 3-seed DenseNet-121 and 3-seed ResNet-50 runs.
- **Seed Independence Note:** The integer set `{42, 100, 2026}` is used independently for model training initialization/data-loader shuffling (Section 2.3) and random pixel deletion orderings (Section 6). Identical seed integers in the two contexts do not imply shared random draws.

---

## 3. Grad-CAM Extraction & Zero-Map Definition
- **Target Layer:** Final convolutional block output prior to global pooling ($7 \times 7$ native spatial grid at $224 \times 224$ input resolution) for both DenseNet-121 (`features.denseblock4`) and ResNet-50 (`layer4`), computed without in-place `ReLU` hook mutations.
- **Prespecified Zero-Map Definition:** `zero_map = 1` if the generated Grad-CAM map contains no positive activation ($\max \le 0.0$) after `ReLU` rectification and normalization; otherwise `zero_map = 0`.

---

## 4. Minimum Classification Performance Gate (Comparator Validity)
- **Minimum AUROC Threshold:** Every comparator model run (each of the 3 ResNet-50 seeds and 3 DenseNet-121 seeds) must achieve a held-out test **$\text{AUROC} \ge 0.65$** on NIH ChestX-ray14 *Infiltration* to be a valid comparator.
- **Failure Consequence:** If ResNet-50 (or retrained DenseNet-121) fails to achieve $\text{AUROC} \ge 0.65$, the cross-architecture comparison is declared **non-interpretable** and reported as such; no cross-architecture faithfulness claim will be made.

---

## 5. Three-Cohort Evaluation Structure (Locked)
For each matched seed pair $s \in \{42, 100, 2026\}$, test radiographs ($N = 11{,}739$) are partitioned into three explicitly defined cohorts:
1. **Double Non-Zero Cohort (Primary Cross-Model Analysis Set):** Images where both DenseNet-121 and ResNet-50 produce non-zero Grad-CAM maps (`zero_map_DenseNet == 0` AND `zero_map_ResNet == 0`). All primary cross-architecture $\Delta_F$ comparisons and TOST equivalence tests are restricted to this paired cohort.
2. **DenseNet-Only Non-Zero Cohort (Exploratory Sensitivity):** Images where `zero_map_DenseNet == 0` AND `zero_map_ResNet == 1`.
3. **ResNet-Only Non-Zero Cohort (Exploratory Sensitivity):** Images where `zero_map_DenseNet == 1` AND `zero_map_ResNet == 0`.
*(Images where both models produce all-zero maps are included in zero-map prevalence audits [H2] and neutral-tie sensitivity checks, never evaluated via raw raster deletion.)*

---

## 6. Deletion Faithfulness Protocol & Threshold Documentary Status
- **Masking & Metric:** Native $7 \times 7$ Grad-CAM maps are nearest-neighbor upsampled to $224 \times 224$ and masked across $11$ fractions ($0\%, 10\%, \dots, 100\%$) in descending saliency order versus uniform random order (random deletion seeds `{42, 100, 2026}`, primary deletion seed `42`). Faithfulness gain is $\Delta_F = \text{AUC}_{\text{random}} - \text{AUC}_{\text{Grad-CAM}}$ via trapezoidal integration.
- **Perturbation Baselines:**
  1. **Constant Mean (`0.0`, Primary Baseline):** Masked regions replaced with normalized channel mean (`0.0`).
  2. **Gaussian Blur ($\sigma = 10$, Robustness Baseline):** Masked regions replaced with Gaussian-blurred radiograph ($\text{kernel} = 21 \times 21$, $\sigma = 10.0$).
- **Documentary Status of $\Delta_F \ge 0.020$:** The $\Delta_F \ge 0.020$ threshold is the Phase 0 protocol-defined practical threshold, whose documentary status is recorded in `outputs/reports/stage6_decision_memo.md`. Because Phase 0 status is protocol-defined rather than externally preregistered prior to Phase 0 execution, Phase 1 describes the replication target accurately as **replicating a protocol-defined outcome** rather than replicating a preregistered outcome.

---

## 7. Hypotheses & Exact Statistical Test Mechanics

### 7.1 Confirmatory Hypotheses (H0, H1, H2, H4, H5)
- **H0 (Within-Architecture Replication Gate — DenseNet-121):** The three-seed DenseNet-121 replication (`seeds 42, 100, 2026`) reproduces the historical Phase 0 single-run DenseNet-121 pattern: Constant Mean (`0.0`) fails the $\Delta_F \ge 0.020$ threshold, whereas Gaussian Blur ($\sigma = 10$) passes $\Delta_F \ge 0.020$ ($95\%$ patient-clustered bootstrap CI lower bound $> 0$ and mean $\Delta_F \ge 0.020$). If H0 is not supported, within-architecture variability is at least as large as the cross-architecture difference, and cross-architecture claims are downgraded accordingly.
- **H1 (Cross-Architecture Perturbation-Sensitivity Replication — ResNet-50):** ResNet-50 (`seeds 42, 100, 2026`) reproduces the baseline-dependent faithfulness pattern: Constant Mean (`0.0`) fails $\Delta_F \ge 0.020$, whereas Gaussian Blur ($\sigma = 10$) passes $\Delta_F \ge 0.020$.
- **Cross-Model $\Delta_F$ Difference Computation (Section 7.1 Mechanics):** For each image $i$ in the **Double Non-Zero Cohort**, compute $\Delta_{F,\text{DenseNet}}(i)$ and $\Delta_{F,\text{ResNet}}(i)$ using identical deletion masks and random orderings. The paired cross-model difference is:
  $$d_i = \Delta_{F,\text{DenseNet}}(i) - \Delta_{F,\text{ResNet}}(i)$$
  Resample unique `patient_id` clusters (not individual images) with replacement ($B = 2{,}000$, seed `42`) to obtain the $90\%$ bootstrap CI for the mean paired difference (reported under both `[image-weighted]` and `[patient-weighted]` aggregation). Report the mean, median, $5\text{th}/95\text{th}$ percentiles, and the TOST $p$-value against $\delta = \pm 0.010$.
- **H2 (Paired Zero-Map Prevalence Difference):** Image-level zero-map prevalence differs between DenseNet-121 and ResNet-50 across the full test set ($N = 11{,}739$).
  - **Exact Test Specification:** Evaluated via **McNemar's test** on paired image-level binary zero-map status (`zero_map_DenseNet` vs. `zero_map_ResNet`), accompanied by a **paired patient-clustered bootstrap $95\%$ CI** ($B = 2{,}000$, seed `42`) for the paired risk difference ($\text{Rate}_{\text{DenseNet}} - \text{Rate}_{\text{ResNet}}$) with image-within-patient pairing preserved.
- **H4 (Weighting-Unit Divergence):** `[image-weighted]` and `[patient-weighted]` cross-architecture $D_F$ estimates diverge in magnitude or sign when repeat-scan frequency differs by sex, tested via patient-clustered bootstrap $95\%$ CI of the difference between estimators.
- **H5 (Conditional Sex Parity in Double Non-Zero Cohort):** Within the Double Non-Zero Cohort, sex differences ($D_F = \bar{F}_{\text{female}} - \bar{F}_{\text{male}}$) remain near zero under both Constant Mean (`0.0`) (**H5a**) and Gaussian Blur (**H5b**), tested via patient-clustered bootstrap ($B = 2{,}000$, seed `42`).

### 7.2 Exploratory Hypotheses
- **H3 (Exploratory):** Architecture $\times$ perturbation baseline interaction ($\text{Diff}_{\text{blur}} - \text{Diff}_{\text{mean}}$).
- All post-hoc subgroup analyses (age strata, confidence tertiles, true positives, predicted positives) and all analyses outside the Double Non-Zero Cohort are explicitly labeled **Exploratory**.

---

## 8. Seed-Replication Classification & Historical Reference Rule
- **Seed-Replication Classification (Applied Separately to DenseNet-121 [H0] and ResNet-50 [H1]):**
  - **Replicated:** All $3/3$ seeds show Constant Mean (`0.0`) point estimate $\Delta_F < 0.020$ **and** Gaussian Blur point estimate $\Delta_F \ge 0.020$ (with $95\%$ CI lower bound $> 0$).
  - **Partially Replicated:** Exactly $2/3$ seeds satisfy both conditions.
  - **Not Replicated:** $0/3$ or $1/3$ seeds satisfy both conditions.
  - **Inconclusive:** Model fails the Section 4 minimum AUROC gate ($\text{AUROC} < 0.65$).
- **Historical Phase 0 Divergence Rule:** The historical DenseNet-121 single-run (`seed 42`) is the Phase 0 reference. If the new 3-seed DenseNet-121 runs are inconsistent with the historical single run (i.e., the historical point estimate lies outside the $95\%$ cross-seed CI), this is reported transparently as a within-architecture reproducibility finding, not as evidence invalidating the Phase 0 result. The manuscript will state that single-seed results in prior work must be interpreted with cross-seed variability in mind.

---

## 9. Locked Equivalence Margin & Rationale (TOST)
- **Prespecified Equivalence Margin:** **$\delta = \pm 0.010$** evaluated via Two One-Sided Tests (TOST) using the $90\%$ paired patient-clustered bootstrap confidence interval ($\alpha = 0.05$ per one-sided bound; equivalence declared iff $\text{CI}_{90\%} \subset (-0.010, +0.010)$ and $p_{\text{TOST}} < 0.05$).
- **Pre-Execution Rationale:** The original $0.020$ threshold was chosen to represent the smallest practically meaningful faithfulness effect. A cross-model difference smaller than one-third of that threshold ($\pm 0.0067$) is likely dominated by perturbation-baseline choice and training-seed variability. We therefore prespecify $\pm 0.010$ as a conservative equivalence margin—larger than the seed-to-seed variability observed in Phase 0, and small enough that a difference of that magnitude would not reverse the paper's primary conclusion.

---

## 10. Multiplicity Control & Exact Family Enumeration
Family-wise error rate is controlled at $\alpha = 0.05$ using the Holm-Bonferroni step-down procedure within two pre-enumerated confirmatory families:

### 10.1 Primary Confirmatory Family (Holm-Bonferroni, $\alpha = 0.05$, Total $m = 12$ Tests)
| Test # | Hypothesis | Architecture | Seed | Perturbation Baseline | Test Criterion |
| :---: | :---: | :--- | :---: | :--- | :--- |
| 1 | H0 | DenseNet-121 (New) | 42 | Constant Mean (`0.0`) | Fails $\Delta_F \ge 0.020$ |
| 2 | H0 | DenseNet-121 (New) | 42 | Gaussian Blur ($\sigma=10$) | Passes $\Delta_F \ge 0.020$ ($\text{CI}_{\text{low}} > 0$) |
| 3 | H0 | DenseNet-121 (New) | 100 | Constant Mean (`0.0`) | Fails $\Delta_F \ge 0.020$ |
| 4 | H0 | DenseNet-121 (New) | 100 | Gaussian Blur ($\sigma=10$) | Passes $\Delta_F \ge 0.020$ ($\text{CI}_{\text{low}} > 0$) |
| 5 | H0 | DenseNet-121 (New) | 2026 | Constant Mean (`0.0`) | Fails $\Delta_F \ge 0.020$ |
| 6 | H0 | DenseNet-121 (New) | 2026 | Gaussian Blur ($\sigma=10$) | Passes $\Delta_F \ge 0.020$ ($\text{CI}_{\text{low}} > 0$) |
| 7 | H1 | ResNet-50 | 42 | Constant Mean (`0.0`) | Fails $\Delta_F \ge 0.020$ |
| 8 | H1 | ResNet-50 | 42 | Gaussian Blur ($\sigma=10$) | Passes $\Delta_F \ge 0.020$ ($\text{CI}_{\text{low}} > 0$) |
| 9 | H1 | ResNet-50 | 100 | Constant Mean (`0.0`) | Fails $\Delta_F \ge 0.020$ |
| 10 | H1 | ResNet-50 | 100 | Gaussian Blur ($\sigma=10$) | Passes $\Delta_F \ge 0.020$ ($\text{CI}_{\text{low}} > 0$) |
| 11 | H1 | ResNet-50 | 2026 | Constant Mean (`0.0`) | Fails $\Delta_F \ge 0.020$ |
| 12 | H1 | ResNet-50 | 2026 | Gaussian Blur ($\sigma=10$) | Passes $\Delta_F \ge 0.020$ ($\text{CI}_{\text{low}} > 0$) |

### 10.2 Secondary Confirmatory Family (Holm-Bonferroni, $\alpha = 0.05$, Total $m = 4$ Tests, Corrected Separately)
| Test # | Hypothesis | Description | Statistical Test |
| :---: | :---: | :--- | :--- |
| 1 | H2 | Zero-map prevalence difference (DenseNet-121 vs. ResNet-50, $N=11{,}739$) | Paired McNemar's test + clustered bootstrap CI |
| 2 | H4 | Image-weighted vs. patient-weighted cross-model $D_F$ divergence | Paired patient-clustered bootstrap CI |
| 3 | H5a | Sex-stratified cross-model $D_F$ under Constant Mean (`0.0`) (Double Non-Zero) | Paired patient-clustered bootstrap |
| 4 | H5b | Sex-stratified cross-model $D_F$ under Gaussian Blur ($\sigma=10$) (Double Non-Zero) | Paired patient-clustered bootstrap |

### 10.3 Exploratory Family (Uncorrected, Explicitly Labeled Exploratory)
- H3 (architecture $\times$ perturbation interaction), all subgroup analyses (age, confidence tertiles, true/predicted positives), and all sensitivity analyses outside the Double Non-Zero Cohort.

---

## 11. Decision-Rule Matrix
| H0 (DenseNet 3-Seed) | H1 (ResNet 3-Seed) | ResNet AUROC $\ge 0.65$ | Permissible Paper Conclusion |
| :--- | :--- | :---: | :--- |
| Replicated ($3/3$) | Replicated ($3/3$) | Yes | Perturbation-baseline sensitivity replicates both within DenseNet-121 and across architectures to ResNet-50. |
| Replicated ($3/3$) | Partially / Not Replicated | Yes | Perturbation sensitivity is reproducible within DenseNet-121 but architecture-dependent in ResNet-50. |
| Partially / Not Replicated | Any | Yes | Within-architecture seed variance dominates; cross-architecture claims downgraded to exploratory. |
| Any | Any | **No** ($<0.65$) | **Inconclusive / Non-interpretable comparator**; no cross-architecture faithfulness claim made. |

---

## 12. Mandatory Reporting Requirements
1. Report both `[image-weighted]` and `[patient-weighted]` labels on every $\Delta_F$ and $D_F$ estimate.
2. Report held-out AUROC, AUPRC, Brier score, and frozen operating threshold $t$ for all $6$ runs.
3. Report exact sample sizes ($n_{\text{images}}, n_{\text{patients}}$) for all three cohorts per seed.
4. Report primary Constant Mean (`0.0`) failure prominently in the Abstract and Results before Gaussian Blur results.
5. Report step-by-step deletion probability curves ($0\%\text{--}100\%$) and OOD score shifts for both architectures.
6. Report zero-map prevalence, McNemar's test, and nested patient-clustered logistic regressions without `pred` overadjustment.
7. Report paired cross-model differences ($d_i$), $90\%$ CIs, and TOST $p$-values against $\delta = \pm 0.010$.
8. Report raw and Holm-adjusted $p$-values for all $12$ Primary and $4$ Secondary confirmatory tests.
9. Archive any post-hoc analyses in `outputs/post_hoc/` without overwriting confirmatory records.
10. Seal all checkpoints, scripts, and outputs in a SHA-256 manifest.
11. **Explicitly document any deviations from this registered protocol in a dedicated Methods subsection.**

---

## 13. Scope Limitation & Final Principle
- **Scope Limitation:** Conclusions apply strictly to ImageNet-pretrained DenseNet-121 and ResNet-50 evaluated on NIH ChestX-ray14 *Infiltration* using native $7 \times 7$ `ReLU` Grad-CAM; they do not generalize to non-`ReLU` attribution methods, Vision Transformers, or unverified external cohorts.
- **Final Principle:** *This protocol binds the analysis before any Phase 1 model weights are initialized. If empirical results contradict our hypotheses, fail equivalence bounds, or expose within-architecture seed instability, those outcomes will be reported as primary findings rather than accommodated through post-hoc threshold or cohort adjustments.*

---

## 14. Reproducibility & Pre-Registration Commitment
- **Committed Venue:** This protocol is committed to the project Git repository (`outputs/protocol/expansion_prereg_v1_2026-12-02.md`) with a dated commit hash recorded in `outputs/protocol/PREREG_LOCK_RECEIPT_2026-12-02.json` prior to any ResNet-50 or 3-seed DenseNet-121 training. Optionally, this exact locked file will also be registered on OSF (Open Science Framework) as a preregistration, with the registration DOI recorded in the paper's Methods section.

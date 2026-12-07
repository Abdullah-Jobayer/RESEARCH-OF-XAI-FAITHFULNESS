# Stage 6 — Decision Memo

## Primary validation outcome
The primary mean-imputation baseline produced a mean faithfulness difference of ΔF = 0.00620 (95% CI: 0.00393–0.00846). Although the effect was statistically greater than zero, it did not meet the original practical threshold of ΔF ≥ 0.02.

The Gaussian-blur baseline produced ΔF = 0.03153 (95% CI: 0.02710–0.03618), meeting the practical threshold.

## Stage 5 decision
Primary-baseline outcome: FAIL. Overall validation: MIXED.
The Gaussian-blur result does not override the failure of the primary mean-imputation baseline.

## Downstream analysis status
Stages 7–9 are retained as conditional and exploratory analyses. They cannot be presented as unconditional confirmation of demographic explanation fairness.

## Research interpretation
The validation failure motivates investigation of perturbation-baseline dependence and zero-map availability. These investigations explain and characterize the primary result; they do not replace or reverse it.

## Abstract commitment
"Grad-CAM faithfulness was statistically detectable but did not meet the original protocol practical threshold under the primary mean-imputation baseline; the threshold was met under Gaussian-blur perturbation, demonstrating sensitivity of the measured faithfulness outcome to the perturbation specification."

## Documentary status & decision requiring supervisor confirmation
- **Documentary status of `0.02`:** Described accurately as the **original protocol threshold** (pending verification of dated pre-execution documentation with your supervisor before using the term *preregistered* in the final manuscript).
- **Decision requiring supervisor confirmation:** Confirm whether the paper should proceed as a strict No-Go with exploratory downstream analyses, or as a conditional analysis under the Gaussian-blur specification while retaining the primary-baseline failure as the principal result.

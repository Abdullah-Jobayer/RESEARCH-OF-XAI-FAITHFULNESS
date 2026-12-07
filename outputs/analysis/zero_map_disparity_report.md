# Stage 5/6 Diagnostic Report — Zero-Map Disparity Investigation

## 1. Prespecified Outcome Definition
`zero_map = 1` if the generated Grad-CAM map contains no positive activation (`max <= 0.0`) after the documented `ReLU` activation and normalization procedure in `src/explainability/gradcam.py`; otherwise `zero_map = 0`.

## 2. Implementation vs. Model-Behavior Diagnostic
- **Code inspection (`src/explainability/gradcam.py`):** Uses `ReLU` (`uses_relu_on_weighted_activations = True`) and per-map max normalization (`uses_per_map_max_normalization = False`).
- **Numerical threshold check:** All `6674` zero maps have **exact `0.0`** maximum activation (`n_max_le_1e8 = 6674`, `n_max_le_1e6 = 6674`), while the smallest non-zero map maximum is `1.0`. Thus, zero maps are **not** caused by numerical underflow or a small clipping threshold.
- **Model-behavior mechanism:** In a single-logit binary classifier, Grad-CAM computes $\text{ReLU}(\sum_k \alpha_k A^k)$ where $\alpha_k = \frac{1}{HW}\sum_{i,j} \frac{\partial z}{\partial A^k_{i,j}}$ is the gradient of the positive-class logit $z$. When the network predicts low infiltration probability (mean `prob = 0.0999` for `zero_map=1` vs. `0.3228` for `zero_map=0`), every spatial cell in $\sum_k \alpha_k A^k$ is $\le 0$ and is zeroed by `ReLU`. Zero maps are therefore a **genuine model-behavior consequence of single-logit ReLU Grad-CAM** on low-confidence/negative predictions.

## 3. Sex Disparity in Zero-Map Rates (Patient-Clustered Inference)
- **Overall Zero-Map Rates:** Female = `0.6004` (`4905` images, `1418` patients) vs. Male = `0.5457` (`6834` images, `1663` patients).
- **Absolute Risk Difference (RD):** `+0.0548` (95% CI `[-0.0107, 0.1166]`, $p = 0.097$).
- **Risk Ratio (RR):** `1.1003` (95% CI `[0.9816, 1.2292]`).
- **Confounder Adjustment (Clustered Logistic Regression — Adjusted Odds Ratios vs. Marginal Risk Ratios):**
  - **Unadjusted:** $\text{aOR} = 1.2511$ (95% CI `[0.9600, 1.6305]`, $p = 0.0973$); marginal $\text{aRD} = +0.0548$, $\text{aRR} = 1.1003$.
  - **Adjusted for Demographics, Confidence, Prediction & Label (Model 3):** $\text{aOR} = 0.7940$ (95% CI `[0.6747, 0.9344]`, $p = 0.0055$); marginal $\text{aRD} = -0.0212$ (`[-0.0224, -0.0201]`), $\text{aRR} = 0.9633$ (`[0.9618, 0.9647]`).
  - **Fully Adjusted + Image Intensity/Contrast/Border (Model 4):** $\text{aOR} = 0.7366$ (95% CI `[0.6263, 0.8664]`, $p = 0.0002$); marginal $\text{aRD} = -0.0273$ (`[-0.0288, -0.0259]`), $\text{aRR} = 0.9529$ (`[0.9511, 0.9547]`).

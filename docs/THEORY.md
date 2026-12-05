# Mathematical Foundations of `deep-nonlinear-causality` (`v1.3.0`)

**Author:** Dr. Abdullah Mohammad Ghazi Al khatib  
**Affiliation:** Al-Sham Private University, Al-Tal, Syrian Arab Republic  

## 1. Effect Sizes & Transfer Entropy Equivalence
Let $\text{MSE}_r$ and $\text{MSE}_f$ denote the out-of-sample restricted and full model errors:
$$R^2_{\text{partial}} = \max\!\left(0,\; \frac{\text{MSE}_r - \text{MSE}_f}{\text{MSE}_r + \epsilon}\right), \qquad f^2 = \frac{R^2_{\text{partial}}}{1 - R^2_{\text{partial}} + \epsilon}$$
$$\text{TE}_{\text{nats}} = \max\!\left(0,\; \frac{1}{2}\ln\frac{\text{MSE}_r}{\text{MSE}_f}\right), \qquad \text{TE}_{\text{bits}} = \frac{\text{TE}_{\text{nats}}}{\ln 2}$$

## 2. Calibrated Conditional Nulls (`residual` & `knn`)
For $X \to Y \mid Z$, `conditional_null='residual'` uses 5-fold cross-fitted nonlinear predictions $\hat{X}_t = \hat{h}(Z_t, Z_{t-1:t-p}, Y_{t-1:t-p})$ and block-permutes innovations $u_t = X_t - \hat{X}_t$ to preserve $X$–$Z$ dependence under $H_0$.

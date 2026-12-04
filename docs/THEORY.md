# Mathematical and Statistical Foundations of `deep-nonlinear-causality` (`v1.2.0`)

**Author:** Dr. Abdullah Mohammad Ghazi Al khatib  
**Department:** Department of Banking and Financial Institutions  
**Faculty:** Faculty of Administrative Sciences  
**Affiliation:** Al-Sham Private University, Al-Tal, Syrian Arab Republic  
**ORCID:** https://orcid.org/0000-0002-1352-2348  

---

## 1. Single-Series & Conditional Nonlinear Granger Causality
Let $Y = \{y_t\}_{t=1}^T \in \mathbb{R}$, $X = \{x_t\}_{t=1}^T \in \mathbb{R}^{d_x}$, and optional conditioning confounders $Z = \{z_t\}_{t=1}^T \in \mathbb{R}^{d_z}$ be stochastic processes with lag order $p \ge 1$.

### Restricted Model (Baseline $H_0$: $X \not\to Y \mid Z$)
$$y_t = g\left(y_{t-1}, \dots, y_{t-p},\; z_{t-1}, \dots, z_{t-p}\right) + \varepsilon_t^{(r)}$$

### Full Model (Alternative $H_1$: $X \to Y \mid Z$)
$$y_t = f\left(y_{t-1}, \dots, y_{t-p},\; x_{t-1}, \dots, x_{t-p},\; z_{t-1}, \dots, z_{t-p}\right) + \varepsilon_t^{(f)}$$

When `lag='auto'`, $p \in \{1, \dots, p_{\max}\}$ is selected strictly on an internal validation tail of the training split using **only** the restricted model $(Y, Z)$, preventing test-set leakage and post-selection bias.

---

## 2. Calibrated Conditional Null Resampling ($X \to Y \mid Z$)
Unconditional permutation of $X$ breaks $X$–$Z$ dependence and can distort finite-sample calibration when $Z$ strongly confounds $X$ and $Y$ (moving $(X_{\text{past}}^{(b)}, Z_{\text{past}})$ off the joint data manifold). Version `1.2.0` defaults to **`conditional_null='residual'`** whenever `z` is provided, and also supports **`conditional_null='knn'`**:

- **Residualized Conditional Block Permutation (`residual`):**
  1. Fit an out-of-fold nonlinear estimator $\hat{X}_t = \hat{h}(Z_t, Z_{t-1:t-p}, Y_{t-1:t-p})$ on the training horizon (5-fold contiguous cross-fitting) and predict $\hat{X}_t$ out-of-sample on the test horizon.
  2. Extract conditional innovations $u_t = X_t - \hat{X}_t$.
  3. Circularly (or stationarily) block-permute $u_t \mapsto u_t^{(b)}$ separately within train and test (and within each panel entity), then reconstruct $X_t^{(b)} = \hat{X}_t + u_t^{(b)}$.

- **Local $k$-NN Conditional Permutation (`knn`):**
  1. Standardize conditioning vectors $W_t = (Y_{t-1:t-p}, Z_{t-1:t-p})$ and locate the $k$ nearest neighbors of each $W_t$ excluding a Theiler temporal window $|j - t| \le p$.
  2. Perform without-replacement local matching of $X_{t-1:t-p}$ blocks among conditioning neighbors, keeping $(X_{\text{past}}^{(b)}, W_t)$ strictly on the joint manifold.

---

## 3. Panel Data Nonlinear Granger Causality
For a balanced or unbalanced panel of $N$ entities $i \in \{1, \dots, N\}$ observed over $T_i > p + 1$ chronological periods:
- **Boundary-Preserving Lags & Chronological Splits:** Lags are built strictly within each entity $i$, split chronologically into train/test per entity, and stacked.
- **Leak-Free Entity Fixed Effects:** `demean` subtracts training-window per-entity means; `dummies` adds entity indicators; `none` pools raw values.
- **Weighting:** `pooled` computes overall test MSE; `entity_equal` averages per-entity test MSEs.

---

## 4. Test Statistic, Standardized Effect & Multiple-Testing Control
$$\mathcal{S}_{\text{obs}} = \frac{\text{MSE}_{\text{restr}} - \text{MSE}_{\text{full}}}{\text{MSE}_{\text{restr}} + \epsilon}, \qquad p = \frac{1 + \sum_{b=1}^B \mathbb{I}(\mathcal{S}^{(b)} \ge \mathcal{S}_{\text{obs}})}{B + 1}, \qquad z = \frac{\mathcal{S}_{\text{obs}} - \bar{\mathcal{S}}_{\text{null}}}{s_{\text{null}} + \epsilon}$$

Network tests support Benjamini–Hochberg False Discovery Rate (FDR) adjustment across all directed pairs.

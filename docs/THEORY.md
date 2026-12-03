# Mathematical and Statistical Foundations of `deep-nonlinear-causality`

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

When `lag='auto'`, $p \in \{1, \dots, p_{\max}\}$ is selected strictly on an internal validation tail of the training split using **only** the restricted model $(Y, Z)$, avoiding test-set leakage and post-selection bias.

---

## 2. Panel Data Nonlinear Granger Causality
Consider a balanced or unbalanced panel of $N$ entities $i \in \{1, \dots, N\}$, where entity $i$ is observed over $T_i > p + 1$ chronological periods.

### 2.1 Boundary-Preserving Lags & Per-Entity Chronological Splitting
Lags are constructed strictly within each entity $i$. Each entity's $m_i = T_i - p$ lagged observations are split chronologically into training ($s_i = \lfloor (1 - \tau) m_i \rfloor$) and test ($m_i - s_i$) partitions, then pooled into $\mathcal{D}_{\text{train}}$ and $\mathcal{D}_{\text{test}}$.

### 2.2 Leak-Free Entity Fixed Effects ($\alpha_i$)
- **`demean` (default):** Subtracts each entity's mean computed strictly on its raw training horizon $\{1, \dots, p + s_i\}$ from both training and test series.
- **`dummies`:** Augments both restricted and full feature matrices with entity one-hot indicators.
- **`none`:** Pooled estimation without entity adjustments.

### 2.3 Evaluation Weighting
- **`pooled`:** Overall MSE across all stacked test observations.
- **`entity_equal`:** Unweighted average of per-entity test MSEs, preventing long entities from dominating unbalanced panels.

---

## 3. Test Statistic, Standardized Effect & Permutation Inference
$$\mathcal{S}_{\text{obs}} = \frac{\text{MSE}_{\text{restr}} - \text{MSE}_{\text{full}}}{\text{MSE}_{\text{restr}} + \epsilon}$$

Under $H_0$, $X$ (or $X_i$ within each entity $i$) is resampled via either **Circular Block Bootstrap** or **Politis-Romano Stationary Bootstrap** with default expected block length $b = \max(p+1, \lceil T^{1/3}\rceil)$.
$$p = \frac{1 + \sum_{b=1}^B \mathbb{I}(\mathcal{S}^{(b)} \ge \mathcal{S}_{\text{obs}})}{B + 1}, \qquad z = \frac{\mathcal{S}_{\text{obs}} - \bar{\mathcal{S}}_{\text{null}}}{s_{\text{null}} + \epsilon}$$

For multivariate causal networks, multiple-testing $p$-values are adjusted using the **Benjamini-Hochberg** False Discovery Rate (FDR) procedure.

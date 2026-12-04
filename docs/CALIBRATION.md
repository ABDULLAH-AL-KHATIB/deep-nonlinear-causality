# Empirical Size and Power Calibration (`v1.2.0`)

**Author:** Dr. Abdullah Mohammad Ghazi Al khatib  
**Affiliation:** Al-Sham Private University, Al-Tal, Syrian Arab Republic  

## Conditional Granger Causality under Strong Confounding ($Z \to X$, $Z \to Y$)
Monte Carlo evaluation at exact permutation resolution (`n_permutations = 99`, nominal $\alpha = 0.05$; $N_{\text{reps}} = 100$ for `kernel_ridge`, $N_{\text{reps}} = 60$ for `gradient_boosting`):

| Estimator | Setting | Method | Null Size ($\alpha=0.05$) | 95% CI | Power ($\alpha=0.05$) | 95% CI |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `kernel_ridge` | Time Series (Contemp $Z_t \to X_t$) | `v1.1.0` (`unconditional`) | **0.930** | ±0.050 | 1.000 | ±0.000 |
| `kernel_ridge` | Time Series (Contemp $Z_t \to X_t$) | **`v1.2.0` (`residual`)** | **0.080** | ±0.053 | **1.000** | ±0.000 |
| `kernel_ridge` | Panel Data (Lagged $Z \to X$) | `v1.1.0` (`unconditional`) | 0.100 | ±0.059 | 0.940 | ±0.047 |
| `kernel_ridge` | Panel Data (Lagged $Z \to X$) | **`v1.2.0` (`residual`)** | **0.060** | ±0.047 | **0.960** | ±0.038 |
| `gradient_boosting` | Time Series (Contemp $Z_t \to X_t$) | `v1.1.0` (`unconditional`) | 0.050 | ±0.055 | 0.983 | ±0.032 |
| `gradient_boosting` | Time Series (Contemp $Z_t \to X_t$) | **`v1.2.0` (`residual`)** | **0.033** | ±0.045 | **0.983** | ±0.032 |
| `gradient_boosting` | Panel Data (Lagged $Z \to X$) | `v1.1.0` (`unconditional`) | 0.017 | ±0.032 | 0.867 | ±0.086 |
| `gradient_boosting` | Panel Data (Lagged $Z \to X$) | **`v1.2.0` (`residual`)** | **0.000** | ±0.000 | **0.800** | ±0.101 |

### Key Finding
Unconditional permutation breaks $X$–$Z$ dependence and causes a **93.0% false-positive rate** on distance/kernel-based nonlinear estimators (`kernel_ridge`) under strong contemporaneous confounding. Switching to **`conditional_null='residual'`** restores near-nominal null size (**0.080** in Time Series, **0.060** in Panel Data) while preserving **80%–100% power**.

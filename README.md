# Deep Nonlinear Causality (`deep-nonlinear-causality`)

[![PyPI version](https://badge.fury.io/py/deep-nonlinear-causality.svg)](https://pypi.org/project/deep-nonlinear-causality/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ABDULLAH-AL-KHATIB/deep-nonlinear-causality/blob/main/notebooks/quickstart_colab.ipynb)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--1352--2348-green.svg)](https://orcid.org/0000-0002-1352-2348)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**Author:** **Dr. Abdullah Mohammad Ghazi Al khatib**  
**Department:** Department of Banking and Financial Institutions  
**Faculty:** Faculty of Administrative Sciences  
**Affiliation:** **Al-Sham Private University**, Al-Tal, Syrian Arab Republic  
**Academic Email:** [abduall.kh.foas@aspu.edu.sy](mailto:abduall.kh.foas@aspu.edu.sy)  
**Personal Email:** [genius.275@hotmail.com](mailto:genius.275@hotmail.com)  
**ORCID iD:** [https://orcid.org/0000-0002-1352-2348](https://orcid.org/0000-0002-1352-2348)  
**GitHub:** [https://github.com/ABDULLAH-AL-KHATIB](https://github.com/ABDULLAH-AL-KHATIB)  
**Version:** 1.2.0 | **Release Date:** 04-12-2026  

---

## Overview
`deep-nonlinear-causality` is a scientific framework for discovering **multivariate, calibrated conditional, and panel nonlinear Granger causality** in time-series and longitudinal systems using Deep Learning and Machine Learning.

### Highlights & Core Capabilities
- **Calibrated Conditional Causality (X → Y | Z):** Defaults to **Residualized Conditional Block Permutation** (`conditional_null='residual'`) via 5-fold cross-fitting to preserve X–Z confounding structure under H0, reducing false positives from **93% → 8%** on kernel estimators (see `docs/CALIBRATION.md`). Also supports **Local k-NN Conditional Permutation** (`conditional_null='knn'`).
- **Panel Data Nonlinear Causality:** `PanelCausalityTest` and `ConditionalPanelCausalityTest` support balanced/unbalanced panels, boundary-preserving lags, chronological per-entity splits, train-only entity fixed effects (`demean`, `dummies`, `none`), `pooled` or `entity_equal` weighting, and entity-level improvement ratios.
- **Bidirectional & Network Discovery:** `bidirectional_test()` and `causality_network()` with Benjamini–Hochberg FDR correction.
- **Leak-Free Auto-Lag & Scaling:** `lag='auto'` selects lag order on the restricted training validation tail; features (and neural/kernel targets) are scaled strictly on training splits.
- **Autocorrelation-Preserving Inference:** Supports **Circular Block Bootstrap** and Politis–Romano **Stationary Bootstrap**.
- **Memory & Reproducibility Engine:** Deterministic seeding across ML/DL backends, batched Keras forward inference, and automatic per-permutation TensorFlow session clearing.

---

## Supported Estimators (13)
- **Deep Learning:** `mlp`, `res_mlp`, `lstm`, `gru`, `cnn`, `cnn_lstm`
- **Machine Learning:** `random_forest`, `extra_trees`, `gradient_boosting`, `hist_gradient_boosting`, `kernel_ridge`, `xgboost`, `lightgbm`

---

## Installation
```bash
pip install deep-nonlinear-causality[all]
```

---

## Quick Start Examples

### 1. Calibrated Conditional Nonlinear Causality (X → Y | Z)
```python
import numpy as np
from deepcausality import ConditionalCausalityTest

rng = np.random.default_rng(42)
n = 400
Z = rng.normal(size=(n, 1))
X = 1.4 * np.tanh(np.roll(Z, 1)) + rng.normal(0, 0.25, size=(n, 1))
Y = np.zeros(n)
for t in range(2, n):
    Y[t] = 0.35 * Y[t - 1] + 0.85 * np.tanh(Z[t - 1, 0] ** 2) + 0.5 * (X[t - 1, 0] ** 2) + rng.normal(0, 0.1)

res = ConditionalCausalityTest(random_state=42).run_test(
    y=Y, x=X, z=Z, lag="auto", model_type="res_mlp", conditional_null="residual", n_permutations=99
)
print(res)
```

### 2. Panel Data Conditional Nonlinear Causality
```python
import numpy as np
import pandas as pd
from deepcausality import ConditionalPanelCausalityTest

rng = np.random.default_rng(42)
rows = []
for i in range(12):
    T_i = int(rng.integers(55, 85))
    alpha_i = rng.normal(0, 1.5)
    z_i = rng.normal(size=T_i)
    x_i = 0.8 * np.tanh(z_i) + rng.normal(0, 0.35, size=T_i)
    y_i = np.full(T_i, alpha_i)
    for t in range(2, T_i):
        y_i[t] = alpha_i + 0.35 * (y_i[t - 1] - alpha_i) + 0.6 * (x_i[t - 1] ** 2) + 0.4 * z_i[t - 1] + rng.normal(0, 0.08)
    rows.append(pd.DataFrame({"entity": f"Firm_{i:02d}", "time": np.arange(T_i), "y": y_i, "x": x_i, "z": z_i}))

df = pd.concat(rows, ignore_index=True)
res_panel = ConditionalPanelCausalityTest(random_state=42).run_test(
    y=df["y"], x=df["x"], z=df["z"], entity_id=df["entity"], time=df["time"],
    lag=2, model_type="cnn_lstm", entity_effects="demean", weighting="entity_equal",
    conditional_null="residual", n_permutations=49
)
print(res_panel)
```

---

## Citation
```bibtex
@software{Alkhatib_deep_nonlinear_causality_2026,
  author       = {Al khatib, Abdullah Mohammad Ghazi},
  title        = {{deep-nonlinear-causality: Calibrated Multivariate and Panel Nonlinear Granger Causality Detection with Deep Learning and Machine Learning}},
  year         = {2026},
  publisher    = {PyPI},
  organization = {Department of Banking and Financial Institutions, Faculty of Administrative Sciences, Al-Sham Private University},
  address      = {Al-Tal, Syrian Arab Republic},
  url          = {https://github.com/ABDULLAH-AL-KHATIB/deep-nonlinear-causality},
  orcid        = {https://orcid.org/0000-0002-1352-2348},
  version      = {1.2.0}
}
```

## License
MIT License. Copyright (c) 2026 Dr. Abdullah Mohammad Ghazi Al khatib.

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
**Version:** 1.1.0 | **Release Date:** 03-12-2026

---

## Overview
`deep-nonlinear-causality` is a scientific framework for discovering **multivariate, conditional, and panel nonlinear Granger causality** in complex time-series and longitudinal systems using Deep Learning and Machine Learning.

### Key Capabilities
- **Time Series & Conditional Causality:** `CausalityTest` and `ConditionalCausalityTest` (X → Y | Z).
- **Panel Data Causality:** `PanelCausalityTest` and `ConditionalPanelCausalityTest` for balanced/unbalanced panels with chronological per-entity splits, train-only entity fixed effects (`demean`, `dummies`, `none`), `pooled` or `entity_equal` weighting, and within-entity block permutations.
- **Bidirectional & Network Discovery:** `bidirectional_test()` and `causality_network()` with Benjamini-Hochberg FDR control.
- **Leak-Free Auto-Lag & Scaling:** `lag='auto'` selects lag order on the restricted training validation tail; features and DL/kernel targets are scaled strictly on training splits.
- **Autocorrelation-Preserving Inference:** Supports both **Circular Block Bootstrap** and **Stationary Bootstrap**.

## Supported Estimators
- **Deep Learning:** `mlp`, `res_mlp`, `lstm`, `gru`, `cnn`, `cnn_lstm`
- **Machine Learning:** `random_forest`, `extra_trees`, `gradient_boosting`, `hist_gradient_boosting`, `kernel_ridge`, `xgboost`, `lightgbm`

## Installation
```bash
pip install deep-nonlinear-causality[all]
```

## Quick Start
```python
import numpy as np
from deepcausality import CausalityTest, PanelCausalityTest

rng = np.random.default_rng(42)
n = 400
X = rng.normal(size=(n, 1))
Y = np.zeros(n)
for t in range(2, n):
    Y[t] = 0.4 * Y[t - 1] + 0.4 * (X[t - 1, 0] ** 2) + rng.normal(0, 0.05)

engine = CausalityTest(random_state=42)
res = engine.run_test(y=Y, x=X, lag='auto', model_type='res_mlp', n_permutations=99)
print(res)
```

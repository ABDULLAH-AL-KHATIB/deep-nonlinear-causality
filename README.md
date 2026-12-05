# Deep Nonlinear Causality (`deep-nonlinear-causality`)

[![PyPI version](https://badge.fury.io/py/deep-nonlinear-causality.svg)](https://pypi.org/project/deep-nonlinear-causality/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ABDULLAH-AL-KHATIB/deep-nonlinear-causality/blob/main/notebooks/quickstart_colab.ipynb)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--1352--2348-green.svg)](https://orcid.org/0000-0002-1352-2348)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Author:** **Dr. Abdullah Mohammad Ghazi Al khatib**  
**Department:** Department of Banking and Financial Institutions  
**Faculty:** Faculty of Administrative Sciences  
**Affiliation:** **Al-Sham Private University**, Al-Tal, Syrian Arab Republic  
**Academic Email:** [abduall.kh.foas@aspu.edu.sy](mailto:abduall.kh.foas@aspu.edu.sy) | **Personal Email:** [genius.275@hotmail.com](mailto:genius.275@hotmail.com)  
**ORCID:** [https://orcid.org/0000-0002-1352-2348](https://orcid.org/0000-0002-1352-2348)  
**Version:** 1.3.0 | **Release Date:** 05-12-2026

---

## Highlights in `v1.3.0`
- **Standardized Effect Sizes:** Every test returns `partial_r2` ($R^2_{\text{partial}}$), `cohens_f2`, `transfer_entropy_nats`, and `transfer_entropy_bits` (Gaussian-equivalent Conditional Transfer Entropy $\frac{1}{2}\ln(\text{MSE}_r/\text{MSE}_f)$), alongside `observed_statistic` and `z_score`.
- **Parallel ML & Warm-Start DL Acceleration:** Supports `n_jobs_perm=-1` (`joblib` parallel permutations for ML models) and `warm_start=True` (weight transfer for DL models).
- **Publication-Grade Built-In Figures (`deepcausality.plotting`):** `plot_causality_result`, `plot_causality_network`, `plot_bidirectional_comparison`, and `plot_panel_comparison`.
- **Calibrated Conditional & Panel Causality:** `conditional_null="residual"` (default) and `"knn"`, balanced/unbalanced panels, leak-free entity fixed effects, `lag="auto"`, and `kr_alpha` for Kernel Ridge.

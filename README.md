# Deep Nonlinear Causality

[![PyPI version](https://badge.fury.io/py/deep-nonlinear-causality.svg)](https://pypi.org/project/deep-nonlinear-causality/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ABDULLAH-AL-KHATIB/deep-nonlinear-causality/blob/main/notebooks/quickstart_colab.ipynb)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--1352--2348-green.svg)](https://orcid.org/0000-0002-1352-2348)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A Python framework for nonlinear, predictive Granger-causality testing in time-series and panel data. It compares restricted and full forecasting models, evaluates the incremental predictive contribution of lagged `X`, and obtains a one-sided permutation *p*-value.

## Scientific scope and intended use

The framework accepts numeric time-ordered observations and long-format panel data. It is designed to be adaptable across quantitative research areas, including economics, finance, public health, neuroscience, ecology, climate science, engineering, energy systems, and other fields where temporal or longitudinal measurements are meaningful. The software does not supply domain-specific causal identification: users remain responsible for measurement validity, temporal ordering, sampling design, confounder selection, missing-data treatment, and the scientific assumptions behind each null model.

The core target is univariate; candidate source X and conditioning variables Z may be multivariate. Ordinary unordered cross-sectional data, spatial dependence, survival outcomes, irregular event processes, and causal effects under interventions require additional methods and should not be treated as automatically supported.

**Author:** Dr. Abdullah Mohammad Ghazi Al khatib  
**Department:** Department of Banking and Financial Institutions, Faculty of Administrative Sciences  
**Affiliation:** Al-Sham Private University, Al-Tal, Syrian Arab Republic  
**Academic email:** abduall.kh.foas@aspu.edu.sy  
**ORCID:** 0000-0002-1352-2348  
**Version:** 1.4.0

## What the package does
- **Restricted/full model comparison:** the restricted model uses lags of `Y` (and lags of `Z`, when supplied); the full model additionally uses lags of `X`.
- **Nonlinear learners:** random forest, extra trees, gradient boosting, histogram gradient boosting, kernel ridge, optional XGBoost and LightGBM, and optional neural models (MLP, residual MLP, LSTM, GRU, CNN and CNN-LSTM).
- **Permutation inference:** circular or stationary block resampling for the unconditional null; optional residual-based or nearest-neighbour conditional resampling when `Z` is supplied. The conditional schemes are approximate resampling procedures, not exact conditional randomization tests.
- **Panel support:** entity-specific chronological splits, optional entity effects, pooled or entity-equal test-error weighting.
- **Diagnostics and plots:** effect-size fields, null distribution, bidirectional tests, network tests with Benjamini–Hochberg adjusted *p*-values, and plotting helpers. Network searches support a `max_pairs` guard to prevent accidental quadratic workloads.

The method is a predictive Granger-causality procedure. It does not by itself establish structural, intervention-based, or domain-specific causality.

## Installation
Core dependencies:

```bash
pip install --upgrade deep-nonlinear-causality
```

Optional learners and testing dependencies:

```bash
pip install --upgrade "deep-nonlinear-causality[all]"
```

The `all` extra installs TensorFlow, XGBoost, LightGBM and pytest. XGBoost, LightGBM and TensorFlow are optional; use a model whose dependencies are installed.

## Quick start: conditional time-series test
The following example generates reproducible synthetic data and tests whether past values of `X` improve prediction of `Y`, conditional on `Z`.

```python
import numpy as np
from deepcausality import ConditionalCausalityTest

rng = np.random.default_rng(42)
n = 500

z = rng.normal(size=n)
x = np.zeros(n)
y = np.zeros(n)

for t in range(1, n):
    x[t] = 0.6 * z[t - 1] + rng.normal(scale=0.5)
    y[t] = (
        0.45 * y[t - 1]
        + 0.70 * np.tanh(x[t - 1])
        + 0.35 * z[t - 1]
        + rng.normal(scale=0.5)
    )

result = ConditionalCausalityTest(random_state=42).run_test(
    y=y,
    x=x,
    z=z,
    lag=2,
    model_type="random_forest",
    test_size=0.20,
    n_permutations=199,
    block_size=None,
    bootstrap_type="circular",
    conditional_null="residual",
    alpha=0.05,
)

for key in (
    "p_value",
    "is_causal",
    "mse_restricted",
    "mse_full",
    "observed_statistic",
    "partial_r2",
    "cohens_f2",
    "transfer_entropy_nats",
    "transfer_entropy_bits",
):
    print(f"{key}: {result[key]}")
```

Use a larger number of permutations for finer *p*-value resolution. With `B` permutations, the smallest attainable *p*-value under the plus-one calculation is `1 / (B + 1)`. For example, 199 permutations cannot produce a *p*-value below `0.005`.

## Unconditional test
Use `CausalityTest` when no conditioning variables are required:

```python
from deepcausality import CausalityTest

result = CausalityTest(random_state=42).run_test(
    y=y,
    x=x,
    lag=2,
    model_type="extra_trees",
    n_permutations=499,
    bootstrap_type="stationary",
)
```

If `z` is omitted, the implementation uses the unconditional block-permutation null. When `z` is supplied, `conditional_null` can be `"residual"`, `"knn"`, or `"unconditional"`.

## Bidirectional and network analysis
```python
from deepcausality import CausalityTest

tester = CausalityTest(random_state=42)

# Test X -> Y and Y -> X separately
bi = tester.bidirectional_test(
    y=y, x=x, z=z, lag=2,
    model_type="random_forest",
    n_permutations=199,
)
print(bi["relationship"])

# Test every ordered pair in a DataFrame
# The remaining columns are used as conditioning variables by default.
# import pandas as pd
# data = pd.DataFrame({"X": x, "Y": y, "Z": z})
# network = tester.causality_network(
#     data, conditional=True, fdr=True,
#     lag=2, model_type="random_forest", n_permutations=199
# )
# print(network)
```

Network *p*-values are adjusted using the Benjamini–Hochberg procedure when `fdr=True`. The package reports both raw and adjusted *p*-values; interpret the adjusted column for the specified family of tests.

## Panel data
`PanelCausalityTest` accepts stacked observations and an entity identifier. Supply a `time` variable to order observations within entities.

```python
from deepcausality import PanelCausalityTest

# df must contain one row per entity-time observation.
panel_result = PanelCausalityTest(random_state=42).run_test(
    y=df["y"],
    x=df["x"],
    z=df[["z"]],
    entity_id=df["entity"],
    time=df["time"],
    lag=2,
    model_type="random_forest",
    entity_effects="demean",
    weighting="entity_equal",
    n_permutations=199,
    conditional_null="residual",
)
print(panel_result)
```

Available entity-effect settings and weighting options are implementation-specific; consult the function signature and the theory note before interpreting panel estimates. The panel routine requires enough usable observations per entity and enough pooled training and test observations.

## Models and useful options
Common `model_type` values:

| Family | Values |
| :--- | :--- |
| Scikit-learn tree models | `random_forest`, `extra_trees`, `gradient_boosting`, `hist_gradient_boosting` |
| Kernel | `kernel_ridge` |
| Optional boosting libraries | `xgboost`, `lightgbm` |
| TensorFlow neural models | `mlp`, `res_mlp`, `lstm`, `gru`, `cnn`, `cnn_lstm` |

Important arguments include:
- `lag`: positive integer or `"auto"`. Automatic lag selection is based on a validation segment within the training portion.
- `test_size`: final chronological holdout fraction.
- `n_permutations`: number of null replicates; larger values improve *p*-value resolution at greater computational cost. The call fails early when the minimum attainable plus-one p-value, 1 / (B + 1), cannot be below the requested `alpha`.
- `block_size`: block length; if omitted, a data-length- and lag-dependent default is used.
- `bootstrap_type`: `"circular"` or `"stationary"`.
- `conditional_null`: `"residual"`, `"knn"`, or `"unconditional"` when `Z` is present.
- `n_jobs_perm`: parallel permutation workers for non-neural models; `-1` requests all available workers. Per-permutation random streams are derived from `random_state`, and estimator inner threading is fixed during permutation refits so serial and parallel paths use the same resampling streams.
- `warm_start`: optional neural-model weight initialization for permutation fits. This is a computational approximation and should be disclosed and sensitivity-checked in research applications.
- `kr_alpha`: regularization parameter for kernel ridge (distinct from the test significance level `alpha`).

## Results and interpretation
The returned dictionary includes:
- `mse_restricted`, `mse_full`: test-set mean squared errors.
- `observed_statistic`: relative reduction in test MSE, `(MSE_r - MSE_f) / (MSE_r + 1e-12)`. It may be negative if the full model predicts worse.
- `partial_r2` and `cohens_f2`: non-negative transformations of the relative MSE reduction, clipped as implemented.
- `transfer_entropy_nats` and `transfer_entropy_bits`: Gaussian-equivalent scores calculated from one-half the log restricted/full MSE ratio. These are not general nonparametric transfer-entropy estimators; see Mathematical foundations.
- `p_value`, `null_distribution`, `null_mean`, `null_std`, `z_score`: permutation-inference outputs. The *z*-score is a descriptive standardized distance from the permutation-statistic mean, not a separately calibrated normal-theory test.
- `n_train`, `n_test`, `lag`, `model_type`, `conditional_null`: run metadata.

A statistically significant result means that the observed predictive gain is unusually large relative to the chosen permutation reference distribution. It does not prove a causal mechanism. Report the model, lag, split, null construction, block length, permutation count, random seed, and any multiple-testing correction.

## Plotting
```python
from deepcausality.plotting import plot_causality_result

plot_causality_result(result, title="Conditional nonlinear Granger test")
```

Other plotting helpers are `plot_causality_network`, `plot_bidirectional_comparison`, and `plot_panel_comparison`. Each accepts `save_path` and `show` arguments.

## Methodological notes and limitations
- **Chronological evaluation:** the primary time-series test trains on the earlier segment and evaluates on the later holdout. Preprocessing scalers are fitted on training data only.
- **Conditional residual null:** the current implementation predicts `X_t` from `Z_t`, lagged `Z`, and lagged `Y`, then block-resamples residuals separately within the training and test segments. Its training residual predictions use non-shuffled K-fold splits; this is not strictly forward-chained cross-fitting. The procedure is an approximate conditional randomization scheme, not an exact finite-sample conditional test.
- **KNN null:** nearest-neighbour matching is constructed from restricted-model predictors separately in the training and test segments. It is an approximate conditional permutation method; results can depend on `k`, scaling and neighbourhood geometry.
- **Permutation assumptions:** block resampling is intended to retain some local serial dependence. Validity depends on the data-generating process, block length, stationarity/mixing conditions and null construction. Check sensitivity to block size and null type.
- **Model selection:** automatic lag selection and all modelling choices should be specified transparently. For confirmatory work, select tuning parameters without using the final test outcomes.
- **Panel inference:** panel observations are processed within entities, but the resampling and pooled model structure do not automatically solve every form of cross-sectional dependence or unobserved heterogeneity.
- **Neural warm starts:** weight transfer and reduced permutation epochs change the permutation fitting procedure. Treat `warm_start=True` as an acceleration option requiring sensitivity analysis against `warm_start=False`.
- **No structural interpretation:** predictive Granger causality is not equivalent to intervention-based causality and does not rule out omitted variables, measurement error, structural breaks or common shocks.

## Mathematical details
See [`docs/THEORY.md`](docs/THEORY.md) for the implemented statistics, permutation construction, conditional-null algorithms, and interpretation boundaries.

## Reproducibility and numerical safeguards

Set `random_state` on the test class and record the package version, Python and dependency versions, model arguments, split settings, permutation count, block size, and hardware/software environment. `random_state=None` intentionally creates a fresh seed and is not repeatable. For fixed integer seeds, permutation RNG streams are generated independently by permutation index, so changing `n_jobs_perm` does not change the resampling draws. Exact reproducibility of neural-network runs can still depend on TensorFlow, hardware and deterministic-kernel settings.

Input arrays are converted to float64 by default; the low-level `to_2d_array` utility accepts an explicit floating dtype where memory/performance trade-offs are required. Constant target series and constant candidate-source columns are rejected because the predictive comparison is degenerate. Unknown estimator keyword arguments are rejected before model fitting.



## Development and verification

Install development tools with:

```bash
pip install -e ".[dev]"
python -m compileall -q deepcausality tests
ruff check deepcausality tests --select E9,F63,F7,F82
pytest --cov=deepcausality --cov-report=term-missing
python -m build
twine check dist/*
```

Continuous integration runs the core tests on Python 3.10–3.13 and separately exercises optional XGBoost, LightGBM, and TensorFlow CPU backends. Passing software tests verifies implementation behavior on the tested environments; it does not prove that a chosen causal design is valid for a particular scientific application.

## License
MIT. See [`LICENSE`](LICENSE).


## Reproducible software-paper validation

A controlled synthetic validation driver is available at [research/run_validation_study.py](research/run_validation_study.py), with the design documented in [docs/VALIDATION_STUDY.md](docs/VALIDATION_STUDY.md). It evaluates null, linear-effect and nonlinear-effect data-generating processes and writes replicate-level results plus environment metadata. The residual conditional resampling scheme is approximate; empirical rejection rates must be estimated from executed runs and must not be assumed from software tests. A Colab notebook is provided at [notebooks/validation_study_colab.ipynb](notebooks/validation_study_colab.ipynb).

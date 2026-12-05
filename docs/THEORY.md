# Mathematical Foundations of `deep-nonlinear-causality` (version 1.3.0)

**Author:** Dr. Abdullah Mohammad Ghazi Al khatib  
**Affiliation:** Al-Sham Private University, Al-Tal, Syrian Arab Republic  

This note documents the statistics and resampling procedures implemented in version 1.3.0. The package implements predictive Granger-causality tests. The formulas below describe the software's reported quantities; they should not be read as establishing structural or intervention-based causality.

---

## 1. Restricted and full predictive models

Let $Y$ be a univariate target, $X$ the candidate source, and $Z$ a vector of conditioning variables. For a selected lag order $p$, the restricted predictor uses past target and conditioning information:

$$
\widehat{Y}_t^{(r)} = g_r\left(Y_{t-1:t-p},\; Z_{t-1:t-p}\right),
$$

and the full predictor additionally uses the candidate source's lags:

$$
\widehat{Y}_t^{(f)} = g_f\left(Y_{t-1:t-p},\; X_{t-1:t-p},\; Z_{t-1:t-p}\right).
$$

When no $Z$ is supplied, the restricted predictor uses only lags of $Y$. The functions $g_r$ and $g_f$ are fitted using the selected machine-learning or neural-network learner. The observations are ordered in time and split into an earlier training segment and a later test segment. Reported MSEs are calculated on the same held-out target observations:

$$
\text{MSE}_r = \frac{1}{N_{\text{te}}}\sum_{t\in\mathcal{T}_{\text{te}}}\left(Y_t - \widehat{Y}_t^{(r)}\right)^2, \qquad
\text{MSE}_f = \frac{1}{N_{\text{te}}}\sum_{t\in\mathcal{T}_{\text{te}}}\left(Y_t - \widehat{Y}_t^{(f)}\right)^2.
$$

For panel tests, the software can instead average entity-specific test MSEs with equal entity weights.

---

## 2. Observed statistic and effect-size transformations

The observed statistic is the relative reduction in test MSE:

$$
S_{\text{obs}} = \frac{\text{MSE}_r - \text{MSE}_f}{\text{MSE}_r + \varepsilon}, \qquad \varepsilon = 10^{-12}.
$$

A positive value means the full model has lower test MSE; a negative value means adding lagged $X$ worsens the test prediction. The reported partial-$R^2$-style quantity is

$$
R^2_{\text{partial}} = \operatorname{clip}\left(S_{\text{obs}},\; 0,\; 1 - 10^{-12}\right),
$$

and the reported Cohen-style transformation is

$$
f^2 = \frac{R^2_{\text{partial}}}{1 - R^2_{\text{partial}} + 10^{-12}}.
$$

These are predictive-error effect-size transformations. They are not the conventional in-sample partial $R^2$ from a linear regression unless the relevant model assumptions and definitions coincide. Because negative $S_{\text{obs}}$ is clipped to zero for these two effect-size fields, retain and report $S_{\text{obs}}$ as well.

---

## 3. Gaussian-equivalent transfer-entropy scores

The implementation calculates

$$
\text{TE}^{(G)}_{\text{nats}} = \max\!\left(0,\; \frac{1}{2}\ln\frac{\max(\text{MSE}_r,\; 10^{-12})}{\max(\text{MSE}_f,\; 10^{-12})}\right), \qquad
\text{TE}^{(G)}_{\text{bits}} = \frac{\text{TE}^{(G)}_{\text{nats}}}{\ln 2}.
$$

The superscript $(G)$ emphasizes the Gaussian-equivalent interpretation. For correctly specified Gaussian prediction models with comparable conditioning information, a log ratio of prediction-error variances is related to conditional information/transfer entropy. In this package, the inputs are held-out MSEs from fitted predictive learners. For arbitrary nonlinear, non-Gaussian or misspecified settings, these fields are not a general estimator of conditional transfer entropy and should not be described as exact transfer entropy in the information-theoretic sense. The non-negative truncation is part of the implementation.

---

## 4. Permutation statistic and *p*-value

For each permutation replicate $b = 1, \dots, B$, the candidate source is resampled under the selected null construction, a full model is refitted, and its test MSE is compared with the original restricted-model test MSE:

$$
S_b^* = \frac{\text{MSE}_r - \text{MSE}_{f,b}^*}{\text{MSE}_r + \varepsilon}.
$$

The reported one-sided Monte Carlo *p*-value is

$$
\widehat{p} = \frac{1 + \sum_{b=1}^{B}\mathbb{1}\left(S_b^* \ge S_{\text{obs}}\right)}{B + 1}.
$$

The plus-one correction prevents a zero Monte Carlo *p*-value. Its minimum possible value is $1 / (B + 1)$. Consequently, the permutation count must be chosen to provide adequate *p*-value resolution for the desired significance threshold. The test is one-sided: it assesses whether the observed predictive improvement is unusually large relative to the chosen null distribution.

The reported standardized score is

$$
z_{\text{perm}} = \frac{S_{\text{obs}} - \overline{S^*}}{s_{S^*} + 10^{-12}},
$$

where the implementation uses the permutation distribution's mean and population standard deviation. This is descriptive; the *p*-value is obtained from the empirical permutation distribution, not from a standard-normal reference distribution.

---

## 5. Unconditional block-permutation null

When no conditioning variable is supplied, or when `conditional_null="unconditional"` is selected, the source series is block-resampled. The implementation supports:

- **Circular blocks:** blocks of a specified or automatically selected length are drawn from random starting points with wrap-around, concatenated and truncated to the original sample length.
- **Stationary bootstrap:** indices continue sequentially with probability $1 - 1/L$ and restart at a random location with probability $1/L$, where $L$ is the requested/default mean block length.

Block resampling aims to retain short-range serial structure better than independent shuffling. It does not guarantee validity for every time series. Inference depends on assumptions about dependence, stationarity or suitable local stability, and the block-length choice.

---

## 6. Conditional residual null

For $X \to Y \mid Z$, the residual option constructs a conditioning design for each time point:

$$
C_t = \left(Z_t,\; Z_{t-1:t-p},\; Y_{t-1:t-p}\right).
$$

A nonlinear regression model $\widehat{h}$ predicts each component of $X_t$ from $C_t$:

$$
\widehat{X}_t = \widehat{h}(C_t), \qquad u_t = X_t - \widehat{X}_t.
$$

The implementation fits a histogram gradient-boosting residualizer separately for each $X$ component. Training predictions are generated with non-shuffled K-fold splits (up to five folds, subject to sample size); a model fitted on the full training segment predicts the test segment. The residuals are block-resampled separately within the training and test segments and recombined with the corresponding fitted values:

$$
X_t^* = \widehat{X}_t + u_t^*.
$$

This construction attempts to retain the component of $X$ predictable from the observed conditioning design while perturbing its residual component. It is an approximate conditional resampling procedure, not an exact conditional randomization test. In particular, the current K-fold implementation is not strictly forward-chained: a training fold used to predict an earlier validation fold can contain later observations from the training segment. Researchers requiring strict real-time/no-future cross-fitting should not characterize this implementation as forward-only or leakage-free. The residual model, block length, sample size and temporal dependence can all affect calibration.

For panel data, residualization is performed within the panel preparation workflow, with entity information handled according to the selected entity-effect specification. The same caveats about approximate conditional resampling apply.

---

## 7. Conditional nearest-neighbour null

With `conditional_null="knn"`, the package constructs a restricted-predictor representation from lagged $Y$ and, when present, lagged $Z$. Predictors are standardized within the relevant training or test segment. For each observation, candidate neighbours are selected subject to a Theiler-style temporal exclusion window; a one-to-one neighbour assignment is then sampled and used to swap the lagged $X$ blocks.

This procedure seeks to exchange source histories among observations with similar restricted histories. It is an approximate local permutation, not an exact conditional sampler. Results can be sensitive to $k$, the exclusion window, scaling and the geometry/density of the conditioning space. Training and test neighbour plans are constructed separately.

---

## 8. Panel estimands and entity effects

The panel procedure orders observations within entities, forms lagged predictors within each entity, and applies a chronological training/test split to each entity. The `weighting="pooled"` option computes MSE over all held-out observations; `weighting="entity_equal"` averages entity-specific MSEs so each included entity contributes equally:

$$
\text{MSE}_{\text{entity-equal}} = \frac{1}{J}\sum_{j=1}^{J}\text{MSE}_j.
$$

The `entity_effects` option controls the supported entity adjustment (for example, within-entity demeaning or entity indicators). These adjustments do not automatically eliminate time-varying confounding, cross-sectional dependence, common shocks or all forms of unobserved heterogeneity. The analyst must assess whether the panel design and resampling scheme are appropriate for the application.

---

## 9. Automatic lag selection, scaling and computation

When `lag="auto"` is requested, candidate lags up to `max_lag` are compared using a validation segment within the training portion; the final holdout is not used for this lag comparison. Feature scaling is fitted on training predictors and then applied to test predictors. For neural models and kernel ridge, the target may also be standardized using training data only and predictions are transformed back before MSE calculation.

For non-neural learners, `n_jobs_perm` can parallelize permutation fits. Neural `warm_start=True` initializes permutation fits from weights of the observed full model and can use a reduced epoch count. This changes the permutation fitting algorithm and is an acceleration approximation; compare with `warm_start=False` in sensitivity analyses before relying on confirmatory inference.

---

## 10. Multiple testing and interpretation

The network routine can apply the Benjamini–Hochberg procedure to the family of ordered-pair *p*-values it computes. The family of hypotheses should be defined before interpreting adjusted *p*-values. Adjustment does not remedy misspecified models or invalid individual permutation tests.

A small permutation *p*-value supports the statement that the observed incremental predictive performance of lagged $X$ is unusual under the selected resampling null and modelling procedure. It does not, by itself, establish a structural causal effect. Omitted variables, measurement error, common drivers, structural breaks, nonstationarity, model misspecification and data-dependent researcher choices remain possible explanations.

For empirical reporting, disclose at least: sample period and transformations; target, source and conditioning variables; lag order and its selection rule; model class and hyperparameters; chronological split; scaling; null type; block length or $k$; number of permutations and random seed; panel weighting/effects if applicable; multiple-testing correction; and sensitivity analyses.

---

## 11. Recommended sensitivity checks

- Compare several plausible block lengths and both supported block-bootstrap schemes.
- Compare the residual and KNN conditional nulls where substantively appropriate.
- Compare multiple learner families and report the full model-selection procedure.
- Test alternative lag orders and evaluate stability across chronological holdout windows.
- For neural models, compare warm-start and ordinary permutation refits.
- For panels, compare pooled and entity-equal weighting and assess sensitivity to entity composition.
- Where strict time-respecting conditional inference is required, use a validated forward-chained residualization implementation rather than assuming the current K-fold residualizer provides it.

## References and further reading

The package implements predictive model comparison and resampling procedures. Users should cite the relevant methodological literature for Granger predictability, block bootstrap, conditional randomization and transfer entropy according to the specific design used in their study. This file intentionally does not assign a universal theoretical guarantee to the package's approximate conditional nulls.

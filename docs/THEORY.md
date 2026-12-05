# Mathematical Foundations of `deep-nonlinear-causality` (version 1.3.0)

**Author:** Dr. Abdullah Mohammad Ghazi Al khatib  
**Affiliation:** Al-Sham Private University, Al-Tal, Syrian Arab Republic

This note documents the statistical and resampling procedures implemented in version 1.3.0. The package performs predictive Granger-causality tests: it compares out-of-sample prediction accuracy between a restricted model that excludes a candidate source and a full model that includes it. The formulas below describe the quantities reported by the software and do not, by themselves, establish causal identification.

---

## 1. Restricted and full predictive models

Let $Y$ be a univariate target, $X$ the candidate source, and $Z$ a vector of conditioning variables. For a selected lag order $p$, the restricted predictor uses past target and conditioning information:

$$
\hat{Y}_t^{(r)} = g_r(Y_{t-1:t-p}, Z_{t-1:t-p}),
$$

and the full predictor additionally uses the candidate source's lags:

$$
\hat{Y}_t^{(f)} = g_f(Y_{t-1:t-p}, X_{t-1:t-p}, Z_{t-1:t-p}).
$$

When no $Z$ is supplied, the restricted predictor uses only lags of $Y$. The functions $g_r$ and $g_f$ are fitted using the selected machine-learning or neural-network learner. For time-series data, observations should be partitioned into contiguous training and test segments, and the test segment must remain outside model fitting and lag selection.

$$
\mathrm{MSE}_r = \frac{1}{N_{\mathrm{te}}}\sum_{t\in T_{\mathrm{te}}}(Y_t - \hat{Y}_t^{(r)})^2,
\qquad
\mathrm{MSE}_f = \frac{1}{N_{\mathrm{te}}}\sum_{t\in T_{\mathrm{te}}}(Y_t - \hat{Y}_t^{(f)})^2.
$$

For panel data, the implementation can instead aggregate entity-specific test MSE values.

---

## 2. Observed statistic and effect-size transformations

The observed statistic is the relative reduction in test MSE:

$$
S_{\mathrm{obs}} = \frac{\mathrm{MSE}_r - \mathrm{MSE}_f}{\mathrm{MSE}_r + \varepsilon},
\qquad \varepsilon = 10^{-12}.
$$

A positive value means that the full model has lower test MSE; a negative value means that including lagged $X$ worsens test prediction. The reported partial-$R^2$-style quantity is

$$
R^2_{\mathrm{partial}} = \max\left(0, \min\left(S_{\mathrm{obs}}, 1 - 10^{-12}\right)\right).
$$

The reported Cohen-style transformation is

$$
f^2 = \frac{R^2_{\mathrm{partial}}}{1 - R^2_{\mathrm{partial}} + 10^{-12}}.
$$

These are predictive-error effect-size transformations. They are not the conventional in-sample partial $R^2$ from a linear regression unless the relevant model assumptions and definitions coincide. They should be interpreted descriptively and alongside uncertainty estimates.

---

## 3. Gaussian-equivalent transfer-entropy scores

The implementation calculates

$$
\mathrm{TE}^{(G)}_{\mathrm{nats}} = \max\left(0, \frac{1}{2}\ln\left(\frac{\max(\mathrm{MSE}_r, 10^{-12})}{\max(\mathrm{MSE}_f, 10^{-12})}\right)\right),
$$

$$
\mathrm{TE}^{(G)}_{\mathrm{bits}} = \frac{\mathrm{TE}^{(G)}_{\mathrm{nats}}}{\ln 2}.
$$

The superscript $(G)$ emphasizes that this is a Gaussian-equivalent interpretation, not a direct estimate of differential Shannon entropy. Under correctly specified Gaussian prediction models with comparable conditioning information, a log ratio of prediction-error variances can be connected to a transfer-entropy quantity. In nonlinear or misspecified settings, the score is most safely described as a variance-reduction measure converted to nats or bits.

---

## 4. Permutation statistic and $p$-value

For each permutation replicate $b = 1, \ldots, B$, the candidate source is resampled under the selected null construction, a full model is refitted, and its test MSE is compared with the original restricted model:

$$
S_b^* = \frac{\mathrm{MSE}_r - \mathrm{MSE}_{f,b}^*}{\mathrm{MSE}_r + \varepsilon},
\qquad \varepsilon = 10^{-12}.
$$

The reported one-sided Monte Carlo $p$-value is

$$
\hat{p} = \frac{1 + \sum_{b=1}^{B} I(S_b^* \geq S_{\mathrm{obs}})}{B + 1}.
$$

Here, $I(A)$ is 1 when statement $A$ is true and 0 otherwise. The plus-one correction prevents a zero Monte Carlo $p$-value. Its minimum possible value is $1/(B+1)$. Consequently, the permutation count should be chosen to provide adequate $p$-value resolution for the intended reporting and decision thresholds. For example, 999 permutations provide a minimum $p$-value of 0.001.

The reported standardized score is

$$
z_{\mathrm{perm}} = \frac{S_{\mathrm{obs}} - \bar{S}^*}{s_{S^*} + 10^{-12}},
$$

where $\bar{S}^*$ is the permutation mean and $s_{S^*}$ is the population standard deviation of the permutation distribution. This score is descriptive; the reported $p$-value is obtained empirically from the permutation distribution, not from a normal approximation.

---

## 5. Unconditional block-permutation null

When no conditioning variable is supplied, or when `conditional_null="unconditional"` is selected, the source series is block-resampled. The implementation supports:

- **Circular blocks:** blocks of a specified or automatically selected length are drawn from random starting points with wrap-around, concatenated, and truncated to the original sample length.
- **Stationary bootstrap:** indices continue sequentially with probability $1 - 1/L$ and restart at a random location with probability $1/L$, where $L$ is the requested or default mean block length.

Block resampling aims to retain short-range serial structure better than independent shuffling. It does not guarantee validity for every time series. Inference depends on weak dependence, stationarity, suitable block choice, and the absence of structural breaks or other forms of non-exchangeability not represented by the null.

---

## 6. Conditional residual null

For the conditional test of $X$ predicting $Y$ given $Z$, the residual option constructs a conditioning design for each time point:

$$
C_t = (Z_t, Z_{t-1:t-p}, Y_{t-1:t-p}).
$$

A nonlinear regression model $\hat{h}$ predicts each component of $X_t$ from $C_t$:

$$
\hat{X}_t = \hat{h}(C_t),
\qquad
u_t = X_t - \hat{X}_t.
$$

The implementation fits a histogram gradient-boosting residualizer separately for each $X$ component. Training predictions are generated with non-shuffled K-fold splits, up to five folds where the sample permits, so each row is excluded from the particular fold model used to predict it. This is cross-fitting, but it is not strictly forward-chained: a model predicting an earlier validation block may be trained on later observations from the training segment. Researchers requiring strict real-time/no-future validation should use a forward-chained residualizer rather than describing the current folds as fully time-respecting. A model fitted on the full training segment predicts the final test segment. Residuals are then resampled and recombined:

$$
X_t^* = \hat{X}_t + u_t^*.
$$

This construction seeks to preserve the component of $X$ predictable from the observed conditioning design while perturbing its residual component. It is an approximate conditional resampling procedure, not an exact conditional randomization. The result can depend on the residualizer and the temporal validity of the cross-validation splits. For strict forward-chained inference, use a time-respecting implementation rather than assuming that standard K-fold residualization is fully out-of-sample.

For panel data, residualization is performed within the panel preparation workflow, with entity information handled according to the selected entity-effect specification.

---

## 7. Conditional nearest-neighbour null

With `conditional_null="knn"`, the package constructs a restricted-predictor representation from lagged $Y$ and, when present, lagged $Z$. Predictors are standardized within the relevant training or test workflow, and a nearest-neighbour matching step identifies observations with similar restricted histories. Source histories are then exchanged between suitably matched observations to construct the null sample.

This procedure seeks to exchange source histories among observations with similar restricted histories. It is an approximate local permutation rather than an exact conditional sampler. Results can be sensitive to scaling, neighbour count, lag order, and the density and overlap of the conditioning histories.

---

## 8. Panel estimands and entity effects

The panel procedure orders observations within entities, forms lagged predictors within each entity, and applies a chronological training/test split to each entity. The `weighting="pooled"` option combines squared errors across all entity-test observations:

$$
\mathrm{MSE}_{\mathrm{pooled}} =
\frac{\sum_j \sum_{t\in T_{j,\mathrm{te}}}(Y_{jt} - \hat{Y}_{jt})^2}
{\sum_j N_{j,\mathrm{te}}}.
$$

The `weighting="entity_equal"` option instead gives each entity equal weight:

$$
\mathrm{MSE}_{\mathrm{entity\text{-}equal}} = \frac{1}{J}\sum_{j=1}^{J}\mathrm{MSE}_j.
$$

The `entity_effects` option controls the supported entity adjustment, such as within-entity demeaning or entity indicators. These adjustments do not automatically eliminate time-varying confounding, simultaneous feedback, measurement error, or other sources of omitted-variable bias.

---

## 9. Automatic lag selection, scaling, and computation

When `lag="auto"` is requested, candidate lags up to `max_lag` are compared using a validation segment inside the training portion. The final holdout remains unused for this lag comparison. Feature scaling is fitted on training data only and applied to validation or test data, preventing direct leakage from those samples into the fitted scaling transformation.

For non-neural learners, `n_jobs_perm` can parallelize permutation fits. Neural `warm_start=True` initializes permutation fits from the observed full-model weights and can use a reduced epoch count for the permutation replicates. Warm starts should be reported consistently with the fitted-model and regularization settings.

---

## 10. Multiple testing and interpretation

The network routine can apply the Benjamini-Hochberg procedure to the family of ordered-pair $p$-values it computes. The family of hypotheses should be defined before interpreting adjusted $p$-values. Benjamini-Hochberg control is with respect to the false discovery proportion under its stated dependence assumptions, not a claim of proof for any individual edge.

A small permutation $p$-value supports the statement that the observed incremental predictive performance of lagged $X$ is unusual under the selected resampling null and modelling procedure. It does not by itself establish that $X$ causes $Y$, nor does it guarantee invariance to all plausible confounders or regime changes. Negative or null findings may reflect insufficient power, unsuitable lags, poor model specification, weak signal, or invalid resampling assumptions.

For empirical reporting, disclose at least: the sample period and transformations; target, source, and conditioning variables; lag order and its selection rule; model class and hyperparameters; chronological training/test split; sample lengths; null type and block or neighbour settings; permutation count and seed; panel weighting and entity effects; multiple-testing procedure; and effect-size quantities.

---

## 11. Reproducibility, input validation, and computational controls

For a fixed non-negative integer random seed, one independent NumPy random stream is derived for each permutation index. Serial and joblib-parallel execution use the same permutation-indexed streams. During permutation refits, estimator-level threading is fixed to one worker to avoid nested parallel oversubscription and to keep the algorithm consistent across execution modes. With random_state=None, a fresh seed is generated and repeated calls are not expected to match.

The input conversion helper uses float64 by default to avoid silent precision loss; callers can explicitly request another floating dtype when appropriate. The main test entry points reject constant target series and constant candidate-source columns. They also validate model-specific keyword arguments before fitting. The requested alpha is checked against the smallest plus-one Monte Carlo p-value, 1/(B+1); a test call is rejected when that p-value cannot fall below alpha.

Network discovery evaluates ordered variable pairs and therefore grows quadratically with the number of variables. The optional max_pairs argument provides a guardrail: requests exceeding it are rejected before pairwise model fitting. Choose a scientifically justified variable set before increasing this limit.

These checks reduce avoidable errors but do not validate the scientific assumptions of a particular dataset. Users should still inspect missingness, measurement scales, sampling frequency, common shocks, temporal aggregation, structural breaks, cross-sectional dependence, and the plausibility of the conditioning set.

## 12. Recommended sensitivity checks

- Compare several plausible block lengths and both supported block-bootstrap schemes.
- Compare residual and KNN conditional nulls where substantively appropriate.
- Compare multiple learner families and report the complete model-selection procedure.
- Test alternative lag orders and evaluate stability across chronological holdout windows.
- For neural models, compare warm-start and ordinary permutation refits.
- For panels, compare pooled and entity-equal weighting and assess sensitivity to entity composition.
- Where strict time-respecting conditional inference is required, use a validated forward-chained residualization implementation rather than assuming that the current K-fold residualizer provides it.

## References and further reading

The package implements predictive model comparison and resampling procedures. Users should cite the relevant methodological literature for Granger predictability, block bootstrap, conditional randomization, transfer entropy, and Benjamini-Hochberg false-discovery control when reporting substantive conclusions.

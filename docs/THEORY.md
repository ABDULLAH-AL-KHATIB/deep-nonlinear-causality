# Mathematical Foundations of `deep-nonlinear-causality` (version 1.3.0)

**Author:** Dr. Abdullah Mohammad Ghazi Al khatib  
**Affiliation:** Al-Sham Private University, Al-Tal, Syrian Arab Republic

This note documents the statistical and resampling procedures implemented in version 1.3.0. The package performs predictive Granger-causality tests: it compares out-of-sample prediction accuracy between a restricted model that excludes a candidate source and a full model that includes it. The formulas below describe the quantities reported by the software and do not, by themselves, establish causal identification.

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

When no $Z$ is supplied, the restricted predictor uses only lags of $Y$. The functions $g_r$ and $g_f$ are fitted using the selected machine-learning or neural-network learner. For time-series data, observations should be partitioned into contiguous training and test segments, and the test segment must remain outside model fitting and lag selection.

$$
\text{MSE}_r = \frac{1}{N_{\text{te}}}\sum_{t\in\mathcal{T}_{\text{te}}}\left(Y_t - \widehat{Y}_t^{(r)}\right)^2,
\qquad
\text{MSE}_f = \frac{1}{N_{\text{te}}}\sum_{t\in\mathcal{T}_{\text{te}}}\left(Y_t - \widehat{Y}_t^{(f)}\right)^2.
$$

For panel data, the implementation can instead aggregate entity-specific test MSE values.

---

## 2. Observed statistic and effect-size transformations

The observed statistic is the relative reduction in test MSE:

$$
S_{\text{obs}} = \frac{\text{MSE}_r-\text{MSE}_f}{\text{MSE}_r+\varepsilon},
\qquad \varepsilon=10^{-12}.
$$

A positive value means that the full model has lower test MSE; a negative value means that including lagged $X$ worsens test prediction. The reported partial-$R^2$-style quantity is

$$
R^2_{\text{partial}} = \operatorname{clip}\left(S_{\text{obs}},0,1-10^{-12}\right),
$$

and the reported Cohen-style transformation is

$$
f^2 = \frac{R^2_{\text{partial}}}{1-R^2_{\text{partial}}+10^{-12}}.
$$

These are predictive-error effect-size transformations. They are not the conventional in-sample partial $R^2$ from a linear regression unless the relevant model assumptions and definitions coincide. They should be interpreted descriptively and alongside uncertainty estimates.

---

## 3. Gaussian-equivalent transfer-entropy scores

The implementation calculates

$$
\text{TE}^{(G)}_{\text{nats}}
=
\max\left(0,
\frac{1}{2}\ln\frac{\max(\text{MSE}_r,10^{-12})}
{\max(\text{MSE}_f,10^{-12})}\right),
$$

$$
\text{TE}^{(G)}_{\text{bits}} = \frac{\text{TE}^{(G)}_{\text{nats}}}{\ln 2}.
$$

The superscript $(G)$ emphasizes that this is a Gaussian-equivalent interpretation, not a direct estimate of differential Shannon entropy. Under correctly specified Gaussian prediction models with comparable conditioning information, a log ratio of prediction-error variances can be connected to a transfer-entropy quantity. In nonlinear or misspecified settings, the score is most safely described as a variance-reduction measure converted to nats or bits.

---

## 4. Permutation statistic and $p$-value

For each permutation replicate $b=1,\ldots,B$, the candidate source is resampled under the selected null construction, a full model is refitted, and its test MSE is compared with the original restricted model:

$$
S_b^*=\frac{\text{MSE}_r-\text{MSE}_{f,b}^{*}}{\text{MSE}_r+\varepsilon},
\qquad \varepsilon=10^{-12}.
$$

The reported one-sided Monte Carlo $p$-value is

$$
\widehat{p}=\frac{1+\sum_{b=1}^{B}\mathbb{1}(S_b^*\geq S_{\text{obs}})}{B+1}.
$$

The plus-one correction prevents a zero Monte Carlo $p$-value. Its minimum possible value is $1/(B+1)$. Consequently, the permutation count should be chosen to provide adequate $p$-value resolution for the intended reporting and decision thresholds. For example, 999 permutations provide a minimum $p$-value of $0.001$.

The reported standardized score is

$$
z_{\text{perm}}=\frac{S_{\text{obs}}-\overline{S^*}}{s_{S^*}+10^{-12}},
$$

where $\overline{S^*}$ is the permutation mean and $s_{S^*}$ is the population standard deviation of the permutation distribution. This score is descriptive; the reported $p$-value is obtained empirically from the permutation distribution, not from a normal approximation.

---

## 5. Unconditional block-permutation null

When no conditioning variable is supplied, or when `conditional_null="unconditional"` is selected, the source series is block-resampled. The implementation supports:

- **Circular blocks:** blocks of a specified or automatically selected length are drawn from random starting points with wrap-around, concatenated, and truncated to the original sample length.
- **Stationary bootstrap:** indices continue sequentially with probability $1-1/L$ and restart at a random location with probability $1/L$, where $L$ is the requested or default mean block length.

Block resampling aims to retain short-range serial structure better than independent shuffling. It does not guarantee validity for every time series. Inference depends on weak dependence, stationarity, suitable block choice, and the absence of structural breaks or other forms of non-exchangeability not represented by the null.

---

## 6. Conditional residual null

For $X\rightarrow Y\mid Z$, the residual option constructs a conditioning design for each time point:

$$
C_t=(Z_t,Z_{t-1:t-p},Y_{t-1:t-p}).
$$

A nonlinear regression model $\widehat h$ predicts each component of $X_t$ from $C_t$:

$$
\widehat X_t=\widehat h(C_t),
\qquad
u_t=X_t-\widehat X_t.
$$

The implementation fits a histogram gradient-boosting residualizer separately for each $X$ component. Training predictions are generated with non-shuffled K-fold splits, up to five folds where the sample permits, so that each row is held out of its own fit. Residuals are then resampled and recombined:

$$
X_t^*=\widehat X_t+u_t^*.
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
\text{MSE}_{\text{pooled}}=
\frac{\sum_j\sum_{t\in\mathcal T_{j,\text{te}}}(Y_{jt}-\widehat Y_{jt})^2}
{\sum_j N_{j,\text{te}}}.
$$

The `weighting="entity_equal"` option instead gives each entity equal weight:

$$
\text{MSE}_{\text{entity-equal}}=
\frac{1}{J}\sum_{j=1}^{J}\text{MSE}_j.
$$

The `entity_effects` option controls the supported entity adjustment, such as within-entity demeaning or entity indicators. These adjustments do not automatically eliminate time-varying confounding, simultaneous feedback, measurement error, or other sources of omitted-variable bias.

---

## 9. Automatic lag selection, scaling, and computation

When `lag="auto"` is requested, candidate lags up to `max_lag` are compared using a validation segment inside the training portion. The final holdout remains unused for this lag comparison. Feature scaling is fitted on training data only and applied to validation or test data, preventing direct leakage from those samples into the fitted scaling transformation.

For non-neural learners, `n_jobs_perm` can parallelize permutation fits. Neural `warm_start=True` initializes permutation fits from the observed full-model weights and can use a reduced epoch count for the permutation replicates. Warm starts should be reported consistently with the fitted-model and regularization settings.

---

## 10. Multiple testing and interpretation

The network routine can apply the Benjamini-Hochberg procedure to the family of ordered-pair $p$-values it computes. The family of hypotheses should be defined before interpreting adjusted $p$-values. Benjamini-Hochberg control is with respect to false discovery proportion under its stated dependence assumptions, not a claim of proof for any individual edge.

A small permutation $p$-value supports the statement that the observed incremental predictive performance of lagged $X$ is unusual under the selected resampling null and modelling procedure. It does not by itself establish that $X$ causes $Y$, nor does it guarantee invariance to all plausible confounders or regime changes. Negative or null findings may reflect insufficient power, unsuitable lags, poor model specification, weak signal, or invalid resampling assumptions.

For empirical reporting, disclose at least: the sample period and transformations; target, source, and conditioning variables; lag order and its selection rule; model class and hyperparameters; chronological training/test split; sample lengths; null type and block or neighbour settings; permutation count and seed; panel weighting and entity effects; multiple-testing procedure; and effect-size quantities.

---

## 11. Recommended sensitivity checks

- Compare several plausible block lengths and both supported block-bootstrap schemes.
- Compare residual and KNN conditional nulls where substantively appropriate.
- Compare multiple learner families and report the complete model-selection procedure.
- Test alternative lag orders and evaluate stability across chronological holdout windows.
- For neural models, compare warm-start and ordinary permutation refits.
- For panels, compare pooled and entity-equal weighting and assess sensitivity to entity composition.
- Where strict time-respecting conditional inference is required, use a validated forward-chained residualization implementation rather than assuming that the current K-fold residualizer provides it.

## References and further reading

The package implements predictive model comparison and resampling procedures. Users should cite the relevant methodological literature for Granger predictability, block bootstrap, conditional randomization, transfer entropy, and Benjamini-Hochberg false-discovery control when reporting substantive conclusions.

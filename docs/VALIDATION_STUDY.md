# Synthetic validation study

A reproducible synthetic validation driver is provided at `research/run_validation_study.py` with a companion Colab notebook. It defines a null process, a linear lagged-X effect, and a nonlinear lagged-X effect. In all scenarios Z is an observed common driver of X and Y.

Run:

```bash
python research/run_validation_study.py --replicates 30 --permutations 199 --n 400 --output validation_results
```

The script writes replicate-level CSV results, a scenario summary, and environment metadata. It uses fixed, recorded seeds and the conditional residual resampling option. That option is an approximate conditional resampling scheme, not an exact conditional randomization test.

Rejection fractions are conditional on the stated DGP, sample size, effect sizes, learner, lag, holdout, block length, permutation count, and seed schedule. They are not universal size or power guarantees. Report binomial uncertainty, vary design parameters, and archive all outputs. Execute the full Monte Carlo study against the exact tagged release before quoting empirical size or power.

## Archived execution (12 December 2026)

An executed 30-replicate-per-scenario run using release 1.4.0 is archived in [`research/results/2026-12-12/`](../research/results/2026-12-12/README.md). The observed rejection fractions were 1/30 (3.3%) under the null DGP, 27/30 (90.0%) under the linear alternative, and 29/30 (96.7%) under the nonlinear alternative. The respective 95% Wilson intervals were 0.6%–16.7%, 74.4%–96.5%, and 83.3%–99.4%.

The null interval is wide; this run is not sufficient to establish nominal 5% size control. Alternative rejection fractions are design-specific empirical detection rates. The residual conditional null remains approximate. See the run README, raw replicate CSV, summary CSV, environment metadata, and figure for all details. Broader claims require additional DGPs and sensitivity analyses.

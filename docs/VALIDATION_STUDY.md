# Synthetic validation study

A reproducible synthetic validation driver is provided at `research/run_validation_study.py` with a companion Colab notebook. It defines a null process, a linear lagged-X effect, and a nonlinear lagged-X effect. In all scenarios Z is an observed common driver of X and Y.

Run:

```bash
python research/run_validation_study.py --replicates 30 --permutations 199 --n 400 --output validation_results
```

The script writes replicate-level CSV results, a scenario summary, and environment metadata. It uses fixed, recorded seeds and the conditional residual resampling option. That option is an approximate conditional resampling scheme, not an exact conditional randomization test.

Rejection fractions are conditional on the stated DGP, sample size, effect sizes, learner, lag, holdout, block length, permutation count, and seed schedule. They are not universal size or power guarantees. Report binomial uncertainty, vary design parameters, and archive all outputs. Execute the full Monte Carlo study against the exact tagged release before quoting empirical size or power.

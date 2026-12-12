# Archived synthetic validation run — 2026-12-12

This folder archives the supplied execution outputs for the synthetic validation driver in [`research/run_validation_study.py`](../../run_validation_study.py). The analysis was run against `deep-nonlinear-causality` 1.4.0 with 30 replicates per data-generating process, 199 permutations per replicate, sample size 400, lag 2, a 25% chronological holdout (298 training and 100 test observations after lag construction), a random-forest learner (100 trees; maximum depth 6), circular block resampling with block length 5, residual conditional resampling, and nominal alpha 0.05. The base seed was 20261212; the script increments seeds deterministically by scenario and replicate.

## Results

| Scenario | Rejections | Rejection fraction | 95% Wilson interval | Mean p-value | Mean restricted MSE | Mean full MSE |
|:--|--:|--:|--:|--:|--:|--:|
| null | 1/30 | 3.3% | 0.6%–16.7% | 0.5057 | 0.6874 | 0.6859 |
| linear | 27/30 | 90.0% | 74.4%–96.5% | 0.0160 | 0.9460 | 0.7776 |
| nonlinear | 29/30 | 96.7% | 83.3%–99.4% | 0.0073 | 0.9172 | 0.7473 |

The intervals are Wilson score intervals for the binomial rejection fractions across 30 independent-seed replicates. Under the null DGP, 1 of 30 tests rejected (3.3%); under the specified linear and nonlinear alternatives, 27/30 (90.0%) and 29/30 (96.7%) rejected, respectively.

## Interpretation limits

These are **single-design, preliminary Monte Carlo diagnostics**, not universal size or power guarantees. In particular, 30 null replicates give a wide 95% interval (0.6%–16.7%), so this run alone does not establish accurate 5% size control. Alternative rejection fractions are design-specific empirical detection rates. The conditional residual resampling scheme is approximate, not an exact conditional randomization test. Broader claims require sensitivity analyses over sample size, block length, effect strengths, null construction, and additional DGPs, with more Monte Carlo replications.

The method tests incremental predictive information in a Granger-style forecasting comparison; these results do not establish structural or intervention-based causality.

## Files

- `replicate_results.csv.gz`: all 90 replicate-level records, seeds, p-values, errors, and run settings in gzip-compressed CSV form (readable with `pandas.read_csv(..., compression="gzip")`).
- `scenario_summary.csv`: scenario-level aggregates.
- `environment.json`: recorded package and Python/dependency versions plus primary run parameters.
- `rejection_rates.svg`: vector figure generated from the archived summary.
- `SHA256SUMS.txt`: file-integrity hashes for the archived outputs and exact driver.

The Python environment metadata does not record hardware, operating system, or every transitive dependency. The attached executed Colab notebook is not used as the authoritative source of the driver; the version-controlled Python script and archived output CSVs are the reproducibility references.

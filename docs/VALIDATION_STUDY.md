# Expanded factorial Monte Carlo validation

The driver crosses sample sizes 250/500/1,000 and circular block lengths 3/5/10. It includes four null DGPs: independent X innovations, an observed common driver of X and Y, autocorrelated X without a lagged-X effect on Y, and nonlinear common-driver confounding. Alternatives are linear and tanh nonlinear lagged-X effects at strengths 0.25, 0.55, and 0.85.

Defaults are 100 independent replicates per cell and 499 resamples per replicate, chronological 25% holdout, lag 2, random forest (100 trees, depth 6), alpha .05. This is 36 null cells plus 54 alternative cells = 90 cells and 9,000 test runs. The design is computationally substantial.

Pilot:
```bash
python research/run_validation_study.py --replicates 5 --permutations 39 --n-values 250 --block-lengths 5 --effect-strengths 0.55 --output pilot_results
```
Full:
```bash
python research/run_validation_study.py --replicates 100 --permutations 499 --output full_results
```

Report each null cell separately with its Wilson interval; do not average away calibration failures. Only interpret alternative rejection rates as power after null calibration is acceptable. The residual conditional resampling method is approximate, not an exact conditional randomization test. The test assesses incremental predictive information, not structural/intervention causality. No results are claimed until the full run is executed and its raw outputs checked.

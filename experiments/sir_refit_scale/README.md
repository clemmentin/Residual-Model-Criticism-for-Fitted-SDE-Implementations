# Repeated fitting in a controlled SIR model

This experiment supplies main Figure 5 and Supplement S6. It uses synthetic
transitions and does not require the OWID data or the fitted neural model.

## Design

The state is the susceptible fraction S and infectious log-fraction Z.
Each day has two Euler substeps of length 0.5. The generating parameters
are beta = 0.2, gamma = 0.1 and sigma = 0.05, with initial S = 0.99 and
I = 0.001. The future window has 20 days. These discrete transitions have
exact covariance formulas; the experiment does not approximate that covariance.

Only beta is fitted. The first design observes 64 or 16,384 independent
one-day infectious log-increments. A separate known-parameter case is included.
The joint-training design adds the susceptible endpoint to each of the same
64 transitions and fits beta using the exact joint density.

Four scores use fixed weights, covariance whitening, reduced weighting of
the low-variance residual component, or the infectious component alone.
The reduced weight adds 4 K times the estimated training variance times
the squared centre derivative to the residual variance. The factor 4 was
chosen before the pilot run. This weighting rule has no asserted 5% guarantee.
The relevant variance is the remaining variance after linear adjustment;
it is not a general conditional variance given the infectious endpoint.

Future targets follow the null or one of two alternatives: multiply sigma
by 1.2 with its Ito drift correction, or add independent noise to S after
each day with standard deviation equal to the square root of the generating
null model's remaining linear residual variance at that state. Training
always follows the null model.

Each formal run uses seed 2026100702, 10,000 independent repetitions and
499 fresh references per repetition. Methods share random inputs within
a repetition. Each repetition includes new training, fitting, references
and targets. The rank threshold is 0.05; reported Wilson intervals are
pointwise. Joint training preserves the original infectious observations
and uses a separate random stream for the added training information.

References are generated either from the fitted parameter or, in a separate
comparison, from the true null parameter with the same fitted scoring rule.
The latter measures sensitivity at a common rank level; it is not the power
of the fitted-reference procedure. Figure 5 keeps the two comparisons separate.

## Reproduce

Run from the repository root with the packages in `requirements.txt`:

```text
.\.venv\Scripts\python.exe -B experiments/sir_refit_scale/run.py
.\.venv\Scripts\python.exe -B experiments/sir_refit_scale/summarize.py
.\.venv\Scripts\python.exe -B experiments/sir_refit_scale/joint_training.py
.\.venv\Scripts\python.exe -B experiments/sir_refit_scale/plot_manuscript.py
```

Run the base experiment before joint training, which reads the saved base
replicate arrays to check pairing. The two simulation scripts regenerate
the large arrays locally. To redraw Figure 5 from the included result
tables, run only `plot_manuscript.py`.

## Included results

- `results/comparison.csv`, `paired.csv` and `fitting.csv` contain all base
  rejection rates, paired differences and fitted-parameter summaries.
- `joint_training/comparison.csv`, `paired.csv` and `fitting.csv` contain
  the corresponding results after adding susceptible training observations.
- Both directories contain `settings.json`. Numerical checks are in
  `results/numerical_checks.csv`, `results/independent_checks.json` and
  `joint_training/likelihood_checks.json`.
- `results/controlled_sir_training_weights.csv` contains the five Figure 5 rows.
- `results/three_weight_comparison.csv` and `three_weight_settings.json`
  preserve the original three-score results. The infectious-only score was
  added later using the same random inputs; `summarize.py` checks that the
  original rejection counts are reproduced.

Use `keep_default_na=False` when reading comparison CSVs with pandas so that
the target name `null` remains a string. Keep the recorded batch size and
seeds when replaying the same random streams. Preliminary runs used seeds
2026100701 and 2026100703 with 128 repetitions and 199 references; their
results are not part of this minimal package.

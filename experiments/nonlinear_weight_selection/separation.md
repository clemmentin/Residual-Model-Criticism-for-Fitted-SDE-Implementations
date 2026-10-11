# CDF differences and rejection error at a fixed level

This check supports Supplement S5.4 and the nonlinear comparison in Figure S4.
See [README.md](README.md) for the model and scores and Supplement S3.6
and S5.4 for proofs and continuous-interval bounds.

## Fixed fit and quantities

The input is the first n = 1024 fit in `coupling/fits.csv`, held fixed before
verification. For relative parameter error d = kappa / fitted_kappa - 1,
its training interval is I = [-0.012948637968624443, 0.029633906644098706]. The realised error is
-0.002719161839392026; endpoints are candidate parameters.

For each ridge parameter ell, F(ell,d) is the target score CDF and F(ell,0)
is the fitted-reference score CDF. D(ell,I) is the largest CDF difference
over d in I and all score thresholds. R(ell,I) is the largest absolute
rejection-probability error over d in I, after averaging over a fresh,
independent bank of 499 references. The rank level is 0.05 and the
allowed error is 0.02. Thus D and R describe different requirements.

## Reproduce

Run from the repository root with the packages in `requirements.txt`:

```text
python -B experiments/nonlinear_weight_selection/verify_separation.py
python -B experiments/nonlinear_weight_selection/verify_separation.py --plot-only
```

The first command reruns the verification; the second redraws the saved
results only. Use `--out-dir output/separation_reproduced` for a separate
run. The input remains the retained `coupling/fits.csv`.

The verification uses seed 2026092141, batch size 32768, and nested samples
of 262144 and 2097152 independent paths. Ridge values are 0, .001, .003,
.01, .03, .1 and .3. All bounds share a DKW error budget of .0025 over
1162 CDFs, giving a joint simulation confidence of at least 99.75%.
The training interval is fixed in this statement; using it to cover the
unknown true parameter also requires its separate training coverage event.

## Outputs and conclusions

Files are written under `separation/` unless `--out-dir` is supplied:

- `settings.json` records the fit, seeds, sample sizes and error allocation.
- `point_bounds.csv` contains the two endpoint checks.
- `bound_refinement.csv` compares the original four-cell cover, four cells
  clipped to I, and a 32-cell partition of I.
- `mechanism.csv` and `mechanism.json` record the CDF difference and its
  rejection-threshold-weighted integral; `checks.json` records numerical checks.

With outward rounding, .02127 <= D(0,I) <= .02853 and R(0,I) <= .00453.
Whitening therefore fails the .02 CDF requirement but meets the specified
level requirement on this interval. Ridge .1 has CDF upper bound .01804;
the original choice .3 is not necessary for this fixed fit.

At the upper endpoint, the signed rejection-error estimate is .00076736
and the weighted absolute difference is .00076989, with upper bound .00460.
The large CDF difference occurs away from the relevant rejection thresholds;
substantial cancellation is not needed to explain the small level error.
This single-fit verification does not explain the entire power difference
between selection procedures averaged over 64 fits.

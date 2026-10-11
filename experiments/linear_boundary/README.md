# Score distributions at the singular boundary

This calculation supplies main Figure 4 and the numerical example in
Supplement S3.5. It evaluates the derived score distributions without
simulating training data or fitting paths.

Run from the repository root with the packages in `requirements.txt`:

```text
.\.venv\Scripts\python.exe -B experiments/linear_boundary/plot_score_gap.py
```

The script writes `results/linear_boundary_score_gap.pdf` and `.png`,
`results/score_gap.csv`, and `results/settings.json`. The CSV and JSON files
are included; the figure files are generated locally.

The true coupling and second noise loading are zero. Both path laws start
at zero, with H = sigma1 = 1, L = 10 Euler substeps and K = 2 observation
intervals. The fitted coupling takes 121 logarithmically spaced positive
values from 1 to 0.0001. The two rules use the same fitted centre and path
laws, with either the identity weighting matrix or fitted covariance
whitening. Whitening at zero is undefined and is excluded.

The first panel compares the root mean squared conditional-mean error,
averaged over true paths and observation steps, with the fitted conditional
standard deviation. Their ratio is approximately 2.9181. The second panel
shows the maximum difference between the target and reference score CDFs.
The whitening gap is 0.4575398647; the fixed-weight gap decreases from
0.0526853814 at coupling 1 to 8.293884e-10 at coupling 0.0001.

The calculation uses 128 Gauss-Legendre nodes and 2,049 points on each
linear and logarithmic search grid, followed by local refinement. The
settings file records the checks using fewer nodes and grid points, known
chi-square limits and analytic means. These numerical checks do not give
a certified supremum error bound. A CDF gap is not a rejection error or
a power comparison at a specified test level.

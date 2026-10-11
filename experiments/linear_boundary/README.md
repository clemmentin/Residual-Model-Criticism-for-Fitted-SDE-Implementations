# Score distributions at the singular boundary

This figure evaluates the distributions already derived in Supplement S3.5
of the 10.8 manuscript. It does not simulate or fit new model paths.

Run from the repository root, using the packages in `requirements.txt`:

```text
.venv\Scripts\python.exe -B experiments/linear_boundary/plot_score_gap.py
```

The script takes about 7 seconds on the machine used for this revision.
It writes the curve, numerical settings and checks, and the PDF/PNG figure
to `results/` beside the script. The CSV/JSON results are included in this
repository; rerunning the script generates the figure files.

## Fixed comparison

We fix the true coupling and second diffusion loading at zero, start both
path laws at zero, and use H = sigma1 = 1, L = 10 Euler substeps and K = 2
observation intervals. H, sigma1 and L match the existing propagation figure.
K = 2 permits simple one-dimensional CDF calculations. The fitted coupling
x ranges from 1 to 0.0001 on 121 logarithmically spaced positive values.

At every x, both weighting rules use the same true target law, the same
reference law at x, and the same fitted zero-noise centre. Only the residual
weights change. The fixed covariance matrix is the identity throughout.
The whitening rule is undefined at x = 0, which is not plotted.

The left panel shows why shrinking fitting error need not disappear after
whitening. For a fixed fitted coupling x, the error in the second-coordinate
conditional mean is x H (X1,k + a Delta X1,k). Its root mean square (RMS)
averages the squared error over the true held-out path law and the K
observation steps, then takes the square root:

    RMS(x) = |x| sigma1 H^(3/2) sqrt((K - 1)/2 + a^2).

The fitted conditional standard deviation is

    SD(x) = |x| sigma1 H^(3/2) sqrt(c).

These averages hold the fitted coupling fixed. They do not include
variability from repeatedly fitting training data. With the chosen
parameters, RMS(x)/SD(x) = sqrt(281/33), approximately 2.9181. This is
not a claim that every history has the same error-to-SD ratio. The right
panel gives the resulting comparison between score distributions. Its
vertical axis is logarithmic so that the decreasing fixed-weight gap
remains visible alongside the constant whitening gap. Labels give the
whitening gap and the two endpoints of the fixed-weight curve. The
vertical separation on this axis represents a ratio, not an absolute
probability difference.

Put a = 0.45, b = 0.285 and c = b - a^2 = 0.0825. Working with 4T instead
of T does not change the maximum CDF gap. All chi-square variables below
are independent within each sum.

- Whitening: the target 4T has weights equal to the eigenvalues of
  I + A' A / c, where A = [[a, 0], [1, a]], on two chi-square(1) variables.
  These weights are approximately 1.361440 and 17.668863. The reference
  4T is chi-square(4), independently of x.
- Fixed identity weights: the target 4T is
  (1 + x^2) chi-square(1) + chi-square(1). The reference 4T is
  lambda+ chi-square(2) + lambda- chi-square(2), where lambda+ and lambda-
  are the eigenvalues of [[1, ax], [ax, bx^2]].

## CDF calculation and maximum search

For two weighted chi-square(1) variables with weights u and v, polar
coordinates give the CDF at t as

    (2/pi) integral_0^(pi/2) [1 - exp{-t/[2(u cos(theta)^2 + v sin(theta)^2)]}] dtheta.

The script uses Gauss--Legendre quadrature. For weighted chi-square(2)
variables, it uses the explicit CDF of a sum of two exponentials. The small
eigenvalue is computed as determinant divided by the large eigenvalue to
avoid cancellation near zero.

For each coupling, the search combines a linear grid with a logarithmic
grid and refines the candidate local maxima of both signed CDF differences.
The upper endpoint makes the omitted tail probabilities at most 1e-13
under both laws. The plotted results use 128 quadrature nodes and 2,049
points on each search grid. Repeating with 64 nodes and 1,025 points changes
the reported gaps by at most 9.44e-16. This is a numerical comparison, not
a certified supremum error bound.

Checks also recover the known equal-weight chi-square CDFs, the common
fixed-weight chi-square(2) limit at zero, and the analytic means obtained
from the quadratic forms. Integrating the CDF tails agrees with those
means to within 1.11e-13. Exact values and tolerances are in `settings.json`.

The whitening gap is 0.4575398647. The fixed-weight gap is 0.0526853814
at x = 1, 0.0008246693 at x = 0.1, and 8.293884e-10 at x = 0.0001.
These are gaps between score distributions. They are not rejection errors
at a specified test level and do not compare detection power.

Suggested caption:

> Residual weights change the effect of fitting error at the singular
> boundary. We fix kappa0 = sigma2 = 0, X0 = 0, H = sigma1 = 1, L = 10,
> K = 2, and use the same fitted zero-noise centre under both weighting
> rules. For each positive fitted coupling, the target and reference path
> laws are the same for the two rules. (a) The RMS conditional-mean error
> and the fitted conditional standard deviation shrink at the same rate;
> their ratio remains approximately 2.92. RMS averages over true paths and
> observation steps at each fixed fitted value. (b) On a logarithmic
> vertical axis, the maximum CDF gap
> is approximately 0.458 under fitted covariance whitening and tends to
> zero under the fixed matrix Sigma* = I2. Curves are calculated from the distributions in
> Supplement S3.5 by one-dimensional quadrature and numerical maximisation.
> The horizontal axis decreases to the right; zero, where fitted whitening
> is undefined, is excluded.

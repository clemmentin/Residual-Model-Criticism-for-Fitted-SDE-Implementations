r"""Compute and plot the singular-boundary score gaps without simulation.

Run from the repository root:
    .venv\Scripts\python.exe -B experiments/linear_boundary/plot_score_gap.py

The model, centring, and score are those in Supplement S3.5. We fix
H = sigma_1 = 1, L = 10, K = 2, kappa_0 = sigma_2 = 0, X_0 = 0, and
Sigma_* = I_2. Only the positive fitted coupling changes. Working with
4T instead of T leaves the supremum CDF gap unchanged.

The target score is a sum of two weighted chi-square(1) variables. Its
CDF is a one-dimensional angular integral, evaluated by Gauss--Legendre
quadrature. The fixed-weight reference is a sum of two weighted
chi-square(2) variables, with an explicit CDF. No random numbers are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import chi2


HERE = Path(__file__).resolve().parent
H, SIGMA1, L, K = 1.0, 1.0, 10, 2
A_L = (L - 1) / (2 * L)
B_L = (L - 1) * (2 * L - 1) / (6 * L * L)
C_L = B_L - A_L * A_L
TAIL_TOLERANCE = 1e-13


def chi1_pair_cdf(weights, order):
    """CDF of w1 Z1^2 + w2 Z2^2, from radius and angle of N(0,I_2)."""
    nodes, quadrature_weights = leggauss(order)
    theta = (nodes + 1) * np.pi / 4
    direction_scale = weights[0] * np.cos(theta)**2 + weights[1] * np.sin(theta)**2

    def cdf(t):
        t = np.asarray(t, dtype=float)
        values = -np.expm1(-np.maximum(t, 0)[..., None] / (2 * direction_scale))
        return values @ (quadrature_weights / 2)

    return cdf


def chi2_pair_cdf(weights):
    """CDF of w1 U1 + w2 U2 for independent chi-square(2) variables."""
    low, high = np.sort(weights)
    if low == 0:
        return lambda t: chi2.cdf(np.asarray(t) / high, df=2)
    if np.isclose(low, high, rtol=1e-12, atol=0):
        return lambda t: chi2.cdf(np.asarray(t) / high, df=4)

    def cdf(t):
        t = np.maximum(np.asarray(t, dtype=float), 0)
        # expm1 avoids subtracting two quantities close to one at small t.
        return (-high * np.expm1(-t / (2 * high))
                + low * np.expm1(-t / (2 * low))) / (high - low)

    return cdf


def score_gap(held_cdf, ref_cdf, held_weights, ref_weights, grid_size):
    """Find each grid-local maximum of either CDF difference, then refine it."""
    # Q <= max(weight) * chi-square(df) bounds the omitted upper tail.
    # The target has two normal inputs; the reference has four.
    upper = max(max(held_weights) * chi2.isf(TAIL_TOLERANCE, 2),
                max(ref_weights) * chi2.isf(TAIL_TOLERANCE, 4))
    grid = np.unique(np.r_[0, np.geomspace(upper * 1e-12, upper, grid_size),
                           np.linspace(0, upper, grid_size)])
    difference = held_cdf(grid) - ref_cdf(grid)
    candidates = [(0.0, 0.0), (abs(float(difference[-1])), float(grid[-1]))]
    for sign in (-1, 1):
        values = sign * difference
        local = np.flatnonzero((values[1:-1] > values[:-2])
                               & (values[1:-1] >= values[2:])) + 1
        # Tiny tail roundoff extrema cannot beat an interior candidate.
        local = local[values[local] > max(1e-14, 0.25 * np.max(values))]
        for i in local:
            result = minimize_scalar(
                lambda t: -sign * float(held_cdf(t) - ref_cdf(t)),
                bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                options={"xatol": 1e-11})
            candidates.append((-float(result.fun), float(result.x)))
            candidates.append((float(values[i]), float(grid[i])))
    gap, argument = max(candidates)
    return gap, argument, upper


def distributions(kappa, order):
    held_weights = np.array([1, 1 + kappa * kappa])
    covariance = np.array([[1, kappa * A_L],
                           [kappa * A_L, kappa * kappa * B_L]])
    high = np.linalg.eigvalsh(covariance)[1]
    # det(C)/lambda_max avoids cancellation when kappa is close to zero.
    low = kappa * kappa * C_L / high
    ref_weights = np.array([low, high])
    return (chi1_pair_cdf(held_weights, order), chi2_pair_cdf(ref_weights),
            held_weights, ref_weights)


def calculate(kappas, order, grid_size):
    matrix_a = np.array([[A_L, 0], [1, A_L]])
    whitening_weights = np.linalg.eigvalsh(np.eye(K) + matrix_a.T @ matrix_a / C_L)
    whitening_cdf = chi1_pair_cdf(whitening_weights, order)
    whitening_gap, whitening_argument, whitening_upper = score_gap(
        whitening_cdf, lambda t: chi2.cdf(t, 4), whitening_weights, [1, 1], grid_size)
    rows = []
    for kappa in kappas:
        held, reference, held_weights, ref_weights = distributions(kappa, order)
        gap, argument, upper = score_gap(held, reference, held_weights, ref_weights, grid_size)
        # Average the squared conditional-mean error over true paths and K steps,
        # at each fixed fitted coupling; this is not variability across fits.
        error_rms = kappa * SIGMA1 * H**1.5 * np.sqrt((K - 1) / 2 + A_L**2)
        fitted_sd = kappa * SIGMA1 * H**1.5 * np.sqrt(C_L)
        rows.append({"kappa_hat": kappa, "gap_whitening": whitening_gap,
                     "conditional_mean_error_rms": error_rms,
                     "fitted_conditional_sd": fitted_sd,
                     "rms_error_over_fitted_sd": error_rms / fitted_sd,
                     "gap_fixed_identity": gap, "argmax_4T_whitening": whitening_argument,
                     "argmax_4T_fixed_identity": argument, "search_upper_4T": upper,
                     "held_mean_T_fixed_identity": sum(held_weights) / 4,
                     "reference_mean_T_fixed_identity": 2 * sum(ref_weights) / 4})
    return pd.DataFrame(rows), whitening_weights, whitening_upper


def checks(frame, refined, whitening_weights):
    x = np.r_[0, np.geomspace(1e-8, 100, 201)]
    equal_chi1_error = np.max(abs(chi1_pair_cdf([2, 2], 64)(x) - chi2.cdf(x / 2, 2)))
    equal_chi2_error = np.max(abs(chi2_pair_cdf([2, 2])(x) - chi2.cdf(x / 2, 4)))
    zero_held, zero_reference, _, _ = distributions(0, 128)
    zero_limit_error = max(np.max(abs(zero_held(x) - chi2.cdf(x, 2))),
                           np.max(abs(zero_reference(x) - chi2.cdf(x, 2))))
    mean_checks = []
    distribution_cases = [
        ("whitening_held", chi1_pair_cdf(whitening_weights, 128), sum(whitening_weights)),
        ("whitening_reference", lambda t: chi2.cdf(t, 4), 4.0)]
    for kappa in (1.0, 0.1):
        held, reference, held_weights, ref_weights = distributions(kappa, 128)
        distribution_cases += [(f"fixed_held_{kappa}", held, sum(held_weights)),
                               (f"fixed_reference_{kappa}", reference, 2 * sum(ref_weights))]
    for name, cdf, expected in distribution_cases:
        integral, error = quad(lambda t: 1 - float(cdf(t)), 0, np.inf,
                               epsabs=1e-10, epsrel=1e-10)
        mean_checks.append({"distribution": name, "analytic_mean_4T": expected,
                            "integrated_mean_4T": integral,
                            "absolute_difference": abs(integral - expected),
                            "quadrature_error_estimate": error})
    gap_difference = np.max(np.abs(frame[["gap_whitening", "gap_fixed_identity"]].to_numpy()
                                  - refined[["gap_whitening", "gap_fixed_identity"]].to_numpy()))
    expected_mean = 0.5 + (K - 1 + 2 * A_L * A_L) / (4 * C_L)
    boundary_mean_error = abs(sum(whitening_weights) / 4 - expected_mean)
    assert equal_chi1_error < 1e-12 and equal_chi2_error < 1e-12
    assert zero_limit_error < 1e-12
    assert gap_difference < 1e-10
    assert max(row["absolute_difference"] for row in mean_checks) < 1e-8
    assert boundary_mean_error < 1e-12
    return {"equal_weight_chi2_cdf_max_error": float(equal_chi1_error),
            "equal_weight_chi4_cdf_max_error": float(equal_chi2_error),
            "fixed_weight_zero_limit_cdf_max_error": float(zero_limit_error),
            "max_gap_change_order64_to128_grid1025_to2049": float(gap_difference),
            "boundary_mean_formula_error": float(boundary_mean_error),
            "mean_integrals": mean_checks}


def plot(frame, out):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "pdf.fonttype": 42, "axes.labelsize": 11,
                         "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3), layout="constrained")
        ax = axes[0]
        ax.plot(frame.kappa_hat, frame.conditional_mean_error_rms,
                color="#B34B39", lw=2.0, label="Conditional mean error (RMS)")
        ax.plot(frame.kappa_hat, frame.fitted_conditional_sd,
                color="#59636D", lw=2.0, ls="--", label="Fitted conditional SD")
        ax.set_yscale("log")
        ax.set_ylim(2e-5, 2)
        ax.set_ylabel("Error and standard deviation")
        ax.set_title("(a) Error and scale shrink together", fontsize=10.5, pad=9)
        ax.legend(loc="upper right", frameon=False, fontsize=8.5, handlelength=1.8)
        ratio = frame.rms_error_over_fitted_sd.iloc[0]
        ax.text(.04, .11, f"RMS error / fitted SD = {ratio:.2f}",
                transform=ax.transAxes, fontsize=9)

        ax = axes[1]
        ax.plot(frame.kappa_hat, frame.gap_whitening, color="#B34B39", lw=2.2,
                label="Fitted covariance whitening")
        ax.plot(frame.kappa_hat, frame.gap_fixed_identity, color="#2B8062", lw=2.2,
                ls="--", label=r"Fixed weights ($\Sigma_*=I_2$)")
        ax.set_yscale("log")
        ax.set_ylim(1e-10, 2)
        ax.set_ylabel(r"Maximum CDF gap $\Delta_{\mathcal{A}}$ (log scale)")
        ax.set_yticks([1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10])
        ax.set_title("(b) Does the score gap vanish?", fontsize=10.5, pad=9)
        ax.text(.97, .84, "Whitening: gap stays at 0.458",
                transform=ax.transAxes, ha="right", fontsize=9, color="#B34B39")
        ax.text(.08, .23, "Fixed weights:\nGap tends to zero",
                transform=ax.transAxes, fontsize=9, color="#2B8062")
        for row, label, offset, align in (
                (frame.iloc[0], "0.0527", (6, 8), "left"),
                (frame.iloc[-1], r"$8.29\times10^{-10}$", (-7, -12), "right")):
            ax.annotate(label, (row.kappa_hat, row.gap_fixed_identity),
                        xytext=offset, textcoords="offset points", ha=align,
                        fontsize=8.5, color="#2B8062")
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlim(1, 1e-4)
            ax.set_xlabel(r"Fitted coupling $\widehat\kappa$ (log scale)")
            ax.grid(axis="y", color="#DDE2E8", lw=.6)
        for extension in ("pdf", "png"):
            fig.savefig(out / f"linear_boundary_score_gap.{extension}", dpi=240)
        plt.close(fig)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    kappas = np.geomspace(1, 1e-4, 121)
    coarse, weights, upper = calculate(kappas, order=64, grid_size=1025)
    refined, _, _ = calculate(kappas, order=128, grid_size=2049)
    numerical_checks = checks(coarse, refined, weights)
    refined.to_csv(out / "score_gap.csv", index=False)
    settings = {"H": H, "sigma1": SIGMA1, "sigma2": 0, "kappa0": 0,
                "L": L, "K": K, "X0": [0, 0], "Sigma_star": [[1, 0], [0, 1]],
                "a_L": A_L, "b_L": B_L, "c_L": C_L,
                "rms_error_definition": "Square root of the mean squared conditional-mean error over true paths and K observation steps, at a fixed fitted coupling",
                "rms_error_over_fitted_sd": float(refined.rms_error_over_fitted_sd.iloc[0]),
                "kappa_hat_min": 1e-4, "kappa_hat_max": 1, "curve_points": len(kappas),
                "whitening_held_eigenvalues": weights.tolist(),
                "whitening_search_upper_4T": upper,
                "tail_probability_bound": TAIL_TOLERANCE,
                "plotted_angular_quadrature_order": 128, "plotted_grid_size_each": 2049,
                "search": "Combined linear and log grids, both CDF signs, bounded local refinement",
                "numerical_checks": numerical_checks,
                "random_simulation": False}
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    plot(refined, out)
    print(refined.iloc[[0, 30, 60, 90, 120]].to_string(index=False))
    print(json.dumps({"max_refinement_change": numerical_checks[
        "max_gap_change_order64_to128_grid1025_to2049"], "output": str(out)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    main(parser.parse_args().out_dir)

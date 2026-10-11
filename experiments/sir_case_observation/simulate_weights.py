"""Paired weight comparison after matching weekly reports and reconstruction.

Weekly negative-binomial reports have a fixed flat or SIR mean curve. The only
fitted parameter is a common amplitude, estimated from independent reports at
a known training mean. Scores on the unclipped linear (S,I) reconstruction can
be evaluated exactly through its weekly-report map.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.audit_statistics import wilson_interval
from observation import linear_map, reconstruct

METHODS = ("fixed_reconstructed_path", "unweighted_reports", "standardized_reports")
TARGETS = ("null", "variance_increase", "low_mean_shift", "high_mean_shift")
PHI = .04
DATES = pd.date_range("2021-01-02", periods=60)
K = int(np.sum(DATES.dayofweek == 6))


def mean_profiles():
    population, reporting = 1_000_000., .25
    beta, gamma, susceptible, infected = .22, .10, .99, .0002
    def rhs(_, x):
        infections = beta*x[0]*x[1]
        return (-infections, infections-gamma*x[1])
    times = np.arange(K+1)*7.
    solution = solve_ivp(rhs, (0., float(times[-1])), [susceptible, infected],
                         t_eval=times, rtol=1e-10, atol=1e-12)
    if not solution.success:
        raise RuntimeError(solution.message)
    sir = population*reporting*(-np.diff(solution.y[0]))
    return {"flat": np.full(K, float(np.mean(sir))), "sir_curve": sir}


def scores(counts, fitted_mean, gram, *, profile_mean=None, training_n=0):
    # This is the archived two-decimal daily equivalent of a weekly report.
    equivalent = np.round(counts/7., 2)
    center = fitted_mean/7.
    variance = (fitted_mean+PHI*fitted_mean**2)/49.
    while center.ndim < equivalent.ndim:
        center = np.expand_dims(center, axis=-2)
        variance = np.expand_dims(variance, axis=-2)
    residual = equivalent-center
    output = [np.einsum("...i,ij,...j->...", residual, gram, residual)/K,
              np.mean(residual**2, axis=-1),
              np.mean(residual**2/variance, axis=-1)]
    if profile_mean is not None:
        direction = (profile_mean/7.)/np.sqrt(variance)
        norm2 = np.sum(direction**2, axis=-1)
        component = np.sum(residual/np.sqrt(variance)*direction, axis=-1)**2/norm2
        amplitude = fitted_mean[..., 0]/profile_mean[0]
        training_mean = float(np.mean(profile_mean))
        fit_variance = ((amplitude*training_mean+PHI*(amplitude*training_mean)**2)/
                        (training_n*training_mean**2)) if training_n else np.zeros_like(amplitude)
        while fit_variance.ndim < norm2.ndim:
            fit_variance = fit_variance[..., None]
        amount = fit_variance*norm2
        shrinkage = amount/(1+amount)
        output.extend([np.maximum(output[2]-shrinkage*component/K, 0.),
                       np.maximum(output[2]-component/K, 0.)])
    return np.stack(output, axis=-1)


def draw(rng, mean, shape):
    size = 1/PHI
    return rng.negative_binomial(size, size/(size+mean), size=shape)


def compare(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    profiles = mean_profiles()
    matrix = linear_map(DATES, 1_000_000.)
    gram = matrix.T@matrix
    gram *= K/np.trace(gram)  # A common score multiplier does not change ranks.
    methods = METHODS+(("fit_variance_weight", "remove_fitted_mean_direction") if args.fit_direction else ())
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references,
                    batch=args.batch, training_sizes=args.training_sizes, phi=PHI,
                    weekly_mean_profiles={name: value.tolist() for name, value in profiles.items()},
                    methods=methods, targets=TARGETS,
                    mean_curve="Known deterministic SIR beta=.22, gamma=.10, S0=.99, I0=.0002; N=1e6, reporting multiplier=.25. Flat uses its average weekly mean.",
                    training="n independent NB reports at the profile's average mean, known phi; fit amplitude by sample mean / training mean. The sum is drawn from its exact NB law.",
                    observation="Sunday reports, other days zero, seven-day mean rounded to two decimals, 28-day exponential I reconstruction and cumulative S reconstruction.",
                    covariance="Propagate D_j=(mu_j+phi*mu_j^2)/49 through the unclipped (S,I) map. Standardized-report energy equals whitening with this matrix. D neglects the at-most .005-case rounding change in each daily equivalent; Monte Carlo rank calibration does not require D to be the exact covariance.",
                    fitted_reference="New independent reference reports at the fitted amplitude in each repetition.",
                    true_null_reference="Separate true-amplitude null reports, scored using the same fitted center and weights, for common-level sensitivity comparison. Reuse fitted references when parameters are known.",
                    targets_detail="Variance: NB phi multiplied by 1.5625, mean fixed. Mean shifts: add 1.5 null SD in the three smallest/largest mean weeks; phi fixed. Only future targets are modified.",
                    scope="Controlled report-and-reconstruction experiment; no neural refit, latent diffusion estimation, or real-data calibration guarantee.")
    if args.fit_direction:
        settings["additional_weights"] = "D + Var_hat(a_hat)*(mu/7)(mu/7)' for partial downweighting; its infinite-variance limit removes that mean direction. Reference laws stay unchanged. No tuning search or claimed finite-sample guarantee."
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    rows, pairs, reconstruction_checks = [], [], []
    for profile_id, (name, mu) in enumerate(profiles.items()):
        for training_n in args.training_sizes:
            started = time.monotonic()
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, profile_id, training_n]))
            decisions = np.zeros((args.repetitions, 2, len(TARGETS), len(methods)), dtype=bool)
            all_fits = np.ones(args.repetitions)
            saved_scores = np.empty((args.repetitions, len(TARGETS), len(methods)))
            raw_sums = np.empty((args.repetitions, len(TARGETS)))
            max_report_total = 0.
            variance = mu+PHI*mu**2
            low = np.argsort(mu, kind="stable")[:3]
            high = np.argsort(mu, kind="stable")[-3:]
            target_means = np.broadcast_to(mu, (len(TARGETS), K)).copy()
            target_means[2, low] += 1.5*np.sqrt(variance[low])
            target_means[3, high] += 1.5*np.sqrt(variance[high])
            score_options = dict(profile_mean=mu, training_n=training_n) if args.fit_direction else {}
            for begin in range(0, args.repetitions, args.batch):
                b = min(args.batch, args.repetitions-begin)
                if training_n:
                    training_mean = float(mu.mean())
                    training_sum = rng.negative_binomial(training_n/PHI,
                                                         (1/PHI)/(1/PHI+training_mean), size=b)
                    amplitude = training_sum/(training_n*training_mean)
                else:
                    amplitude = np.ones(b)
                if np.any(amplitude <= 0):
                    raise ValueError("A zero fitted amplitude needs its own declared procedure.")
                all_fits[begin:begin+b] = amplitude
                fitted_mean = amplitude[:, None]*mu
                reference = draw(rng, fitted_mean[:, None, :], (b, args.references, K))
                reference_scores = scores(reference, fitted_mean, gram, **score_options)
                max_report_total = max(max_report_total, float(reference.sum(axis=-1).max()))
                if training_n:
                    true_reference = draw(rng, mu, (b, args.references, K))
                    true_scores = scores(true_reference, fitted_mean, gram, **score_options)
                    max_report_total = max(max_report_total, float(true_reference.sum(axis=-1).max()))
                else:
                    true_scores = reference_scores
                target = draw(rng, target_means[None, :, :], (b, len(TARGETS), K))
                size_alt = 1/(PHI*1.5625)
                target[:, 1, :] = rng.negative_binomial(size_alt, size_alt/(size_alt+mu), size=(b, K))
                target_scores = scores(target, fitted_mean, gram, **score_options)
                saved_scores[begin:begin+b] = target_scores
                raw_sums[begin:begin+b] = target.sum(axis=-1)
                max_report_total = max(max_report_total, float(target.sum(axis=-1).max()))
                for calibration, refs in enumerate((reference_scores, true_scores)):
                    ranks = (1+np.sum(refs[:, :, None, :] >= target_scores[:, None, :, :], axis=1))/(args.references+1.)
                    decisions[begin:begin+b, calibration] = ranks <= .05
                if begin == 0:
                    # Confirm that rounding, the affine map and state bounds
                    # agree for representative actual count draws.
                    reports = target.reshape(-1, K)
                    initial = np.array([.95, .002])
                    previous = np.zeros(6)
                    unclipped, _ = reconstruct(DATES, reports, previous, initial, 1_000_000., clip=False)
                    clipped, _ = reconstruct(DATES, reports, previous, initial, 1_000_000.)
                    baseline, _ = reconstruct(DATES, np.zeros(K), previous, initial, 1_000_000., clip=False)
                    delta = (unclipped-baseline).reshape(len(reports), -1)
                    algebra_delta = np.round(reports/7., 2)@matrix.T
                    reconstruction_checks.append(dict(profile=name, training_n=training_n,
                                                       max_affine_error=float(abs(delta-algebra_delta).max()),
                                                       example_clipped_fraction=float(np.mean(unclipped != clipped))))
                    if args.fit_direction:
                        r = np.round(target[0]/7., 2)-fitted_mean[0]/7.
                        diagonal = (fitted_mean[0]+PHI*fitted_mean[0]**2)/49.
                        variance_a = ((amplitude[0]*mu.mean()+PHI*(amplitude[0]*mu.mean())**2)/
                                      (training_n*mu.mean()**2)) if training_n else 0.
                        covariance = np.diag(diagonal)+variance_a*np.outer(mu/7., mu/7.)
                        direct = np.einsum("ki,ik->k", r, np.linalg.solve(covariance, r.T))/K
                        error = float(np.max(abs(direct-target_scores[0, :, 3]))/max(np.max(abs(direct)), 1.))
                        if error > 1e-10:
                            raise AssertionError("Fit-variance weighting disagrees with the direct matrix inverse.")
                        reconstruction_checks[-1]["fit_variance_inverse_relative_error"] = error
            # A report contributes on at most seven days. Total smoothed
            # incidence is at most the report sum plus 60 rounding errors.
            fraction_bound = (max_report_total+60*.005)/1_000_000.
            if .95-fraction_bound <= 1e-6 or .002+fraction_bound >= 1-1e-8:
                raise AssertionError("The linear shortcut needs explicit handling of state clipping.")
            reconstruction_checks[-1].update(max_all_reference_and_target_report_total=max_report_total,
                                              lower_bound_all_S=.95-fraction_bound,
                                              upper_bound_all_I=.002+fraction_bound)
            if name == "flat" and not np.array_equal(decisions[..., 1], decisions[..., 2]):
                raise AssertionError("A common positive scaling must preserve the ranks.")
            if args.fit_direction:
                if training_n == 0 and not np.array_equal(decisions[..., 2], decisions[..., 3]):
                    raise AssertionError("Zero training variance must leave standardization unchanged.")
                original_file = HERE/f"results/weight_comparison/{name}_n{training_n}.npz"
                if args.seed == 2026100803 and args.repetitions == 5000 and args.references == 499:
                    with np.load(original_file) as original:
                        if not np.array_equal(decisions[..., :3], original["decisions"]):
                            raise AssertionError("The original paired comparison was not reproduced.")
                        np.testing.assert_allclose(saved_scores[..., :3], original["target_scores"], rtol=0, atol=0)
                    reconstruction_checks[-1]["original_three_methods_reproduced"] = True
            for c, calibration in enumerate(("fitted_reference", "true_null_reference")):
                for t, target in enumerate(TARGETS):
                    for m, method in enumerate(methods):
                        count = int(decisions[:, c, t, m].sum())
                        interval = wilson_interval(count, args.repetitions)
                        rows.append(dict(profile=name, training_n=training_n, calibration=calibration,
                                         target=target, method=method, repetitions=args.repetitions,
                                         rejections=count, rate=count/args.repetitions,
                                         ci_low=interval[0], ci_high=interval[1]))
                    contrasts = [(2, 0), (2, 1)]+([(3, 2), (4, 2)] if args.fit_direction else [])
                    for new, old in contrasts:
                        difference = decisions[:, c, t, new].astype(float)-decisions[:, c, t, old]
                        se = np.std(difference, ddof=1)/np.sqrt(args.repetitions)
                        pairs.append(dict(profile=name, training_n=training_n, calibration=calibration,
                                          target=target, method=methods[new], comparator=methods[old],
                                          method_minus_comparator=float(difference.mean()),
                                          ci_low=float(difference.mean()-1.96*se),
                                          ci_high=float(difference.mean()+1.96*se)))
            np.savez_compressed(out/f"{name}_n{training_n}.npz", decisions=decisions,
                                fitted_amplitudes=all_fits, target_scores=saved_scores,
                                target_total_reports=raw_sums)
            pd.DataFrame(rows).to_csv(out/"comparison.csv", index=False)
            pd.DataFrame(pairs).to_csv(out/"paired.csv", index=False)
            pd.DataFrame(reconstruction_checks).to_csv(out/"reconstruction_checks.csv", index=False)
            print(json.dumps(dict(profile=name, training_n=training_n,
                                  seconds=round(time.monotonic()-started, 1),
                                  fitted_reference_rates=decisions[:, 0].mean(axis=0).tolist(),
                                  true_null_reference_rates=decisions[:, 1].mean(axis=0).tolist())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--training-sizes", nargs="+", type=int, default=[0, 16, 256])
    parser.add_argument("--seed", type=int, default=2026100803)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/weight_comparison")
    parser.add_argument("--fit-direction", action="store_true")
    args = parser.parse_args()
    if args.fit_direction and args.out_dir == HERE/"results/weight_comparison":
        args.out_dir = HERE/"results/fit_direction"
    compare(args)

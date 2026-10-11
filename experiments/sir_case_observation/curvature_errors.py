"""Compare equally small reference-center errors on and off a report curve.

Keep the target report law fixed. An aligned reference changes the NB report
mean and uses the same reconstruction; an off-curve reference translates only
the log-state coordinate. The latter changes the state law, so its rejection
proportion must not be called type-I error under a matched null.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import nbinom

from curvature import MEAN, PHI, RATIOS, null_moments, wilson_interval

HERE = Path(__file__).resolve().parent
METHODS = ("report_energy", "full_covariance_energy", "regularized_weak_direction")
ERRORS = ("matched_reference", "changed_report_mean", "positive_log_translation", "negative_log_translation")
TARGETS = ("unchanged_reports", "same_variance_mixture")
ERROR_FACTOR = .01
RIDGE_FACTOR = .01


def moments(mean_count, B, cutoff_multiplier=1.):
    r = 1/PHI
    cutoff = int(nbinom.ppf(1-1e-14, r, r/(r+mean_count))*cutoff_multiplier)
    counts = np.arange(cutoff+1)
    probability = nbinom.pmf(counts, r, r/(r+mean_count))
    probability /= probability.sum()
    q = np.round(counts/7., 2)
    mean = float(probability@q)
    variance = float(probability@((q-mean)**2))
    z = (q-mean)/np.sqrt(variance)
    log_increment = np.log1p((q-mean)/(B+mean))
    slope = float(probability@(z*log_increment))
    remaining = log_increment-slope*z
    remaining_mean = float(probability@remaining)
    remaining_variance = float(probability@((remaining-remaining_mean)**2))
    return dict(B=B, mean_q=mean, variance_q=variance, slope=slope,
                remaining_mean=remaining_mean, remaining_variance=remaining_variance,
                mean_count=mean_count, log_noise_scale=np.sqrt(variance)/(B+mean))


def energy(counts, constants, log_center_error=0.):
    c = constants
    q = np.round(np.asarray(counts)/7., 2)
    z = (q-c["mean_q"])/np.sqrt(c["variance_q"])
    log_increment = np.log1p((q-c["mean_q"])/(c["B"]+c["mean_q"]))
    remaining = log_increment-c["slope"]*z-log_center_error
    ridge = RIDGE_FACTOR*c["log_noise_scale"]**2
    return np.stack([z*z, .5*(z*z+remaining**2/c["remaining_variance"]),
                     .5*(z*z+remaining**2/(c["remaining_variance"]+ridge))], axis=-1)


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    base_constants, _ = null_moments()
    configurations, rows = [], []
    for ratio, saved_base in zip(RATIOS, base_constants):
        base = moments(MEAN, saved_base["B"])
        for key in ("mean_q", "variance_q", "slope", "remaining_variance"):
            if not np.isclose(base[key], saved_base[key], rtol=1e-11, atol=0.):
                raise AssertionError("The base moments do not reproduce the earlier curvature calculation.")
        t = base["log_noise_scale"]
        epsilon = ERROR_FACTOR*t
        dz = brentq(lambda x: x*x+np.log1p(t*x)**2-epsilon**2, 0., epsilon, xtol=1e-15)
        changed_mean = 7*(base["mean_q"]+dz*np.sqrt(base["variance_q"]))
        aligned = moments(changed_mean, base["B"])
        extended = moments(changed_mean, base["B"], 1.3)
        change = abs(extended["remaining_variance"]-aligned["remaining_variance"])/aligned["remaining_variance"]
        if change > 1e-7:
            raise AssertionError("The truncated probability sum materially affects the weak variance.")
        observed_dz = (aligned["mean_q"]-base["mean_q"])/np.sqrt(base["variance_q"])
        observed_log_shift = np.log1p((aligned["mean_q"]-base["mean_q"])/(base["B"]+base["mean_q"]))
        aligned_norm = np.hypot(observed_dz, observed_log_shift)
        if not np.isclose(aligned_norm, epsilon, rtol=1e-7, atol=1e-13):
            raise AssertionError("The two reference-center perturbations have different sizes.")
        r = 1/PHI
        cutoff = int(max(nbinom.ppf(1-1e-14, r, r/(r+mean)) for mean in (MEAN, changed_mean)))
        support = np.arange(cutoff+1)
        p = nbinom.pmf(support, r, r/(r+MEAN))
        q = nbinom.pmf(support, r, r/(r+changed_mean))
        tail_bound = .5*(nbinom.sf(cutoff, r, r/(r+MEAN))+nbinom.sf(cutoff, r, r/(r+changed_mean)))
        tv_upper = .5*np.sum(abs(p-q))+tail_bound
        path_bound = -np.expm1(args.weeks*np.log1p(-tv_upper))
        rows.append(dict(previous_I_to_mean_daily_cases=ratio, log_noise_scale=t,
                         error_norm=epsilon, aligned_error_norm=float(aligned_norm),
                         changed_report_mean=changed_mean, true_report_mean=MEAN,
                         weak_standard_deviation=np.sqrt(base["remaining_variance"]),
                         log_error_over_weak_sd=epsilon/np.sqrt(base["remaining_variance"]),
                         ridge_over_weak_variance=RIDGE_FACTOR*t*t/base["remaining_variance"],
                         aligned_single_report_tv_upper=float(tv_upper), aligned_path_tv_upper=float(path_bound),
                         probability_tail_bound=float(tail_bound), weak_variance_truncation_change=float(change)))
        configurations.append((base, aligned, epsilon))
    pd.DataFrame(rows).to_csv(out/"error_geometry.csv", index=False)
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references, weeks=args.weeks, batch=args.batch,
                    ratios=RATIOS, methods=METHODS, reference_errors=ERRORS, targets=TARGETS,
                    mean_count=MEAN, phi=PHI, error_factor=ERROR_FACTOR, ridge_factor=RIDGE_FACTOR,
                    error_norm="Measured in fixed coordinates ((q-E_true q)/sd_true(q), log(B+q)). Set epsilon=.01*sd_true(q)/(B+E_true q); aligned and vertical center errors have the same Euclidean norm for each B.",
                    aligned_reference="Change the NB mean just enough to move the mapped mean by epsilon along the same reconstruction curve; recompute its exact discrete covariance.",
                    translated_reference="Generate the same NB reports but add +/-epsilon to log(B+q) only. Translate the reference center by the same amount; the reference residual law and covariance stay fixed, while target residuals acquire the opposite shift.",
                    regularization="In report-regression coordinates retain the source variance and add .01*t^2 to the remaining log-state variance; no coefficient grid is selected from results.",
                    mixture="As in curvature.py: 95% NB(phi=.02), 5% NB(phi=.42), both mean 7000. Source mean and variance match the unchanged law.",
                    scope="Deterministic reference-perturbation mechanism, not simulated parameter estimation or a new biological noise source. Off-curve reference and target state laws are distinct; do not call rejection against that reference type-I error under a matched null.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    ranks = np.empty((args.repetitions, len(RATIOS), len(ERRORS), len(TARGETS), len(METHODS)), dtype=np.float32)
    for start in range(0, args.repetitions, args.batch):
        n = min(args.batch, args.repetitions-start)
        r = 1/PHI
        reference = rng.negative_binomial(r, r/(r+MEAN), size=(n, args.references, args.weeks))
        target = rng.negative_binomial(r, r/(r+MEAN), size=(n, len(TARGETS), args.weeks))
        mixture_phi = np.where(rng.random((n, args.weeks)) < .05, .42, .02)
        target[:, 1] = rng.negative_binomial(1/mixture_phi, 1/(1+mixture_phi*MEAN))
        for j, (base, aligned, epsilon) in enumerate(configurations):
            base_reference = energy(reference, base).mean(axis=-2)
            for e, name in enumerate(ERRORS):
                if name == "changed_report_mean":
                    new_reference = rng.negative_binomial(r, r/(r+aligned["mean_count"]),
                                                          size=(n, args.references, args.weeks))
                    reference_score = energy(new_reference, aligned).mean(axis=-2)
                    target_score = energy(target, aligned).mean(axis=-2)
                else:
                    shift = epsilon if name == "positive_log_translation" else -epsilon if name == "negative_log_translation" else 0.
                    reference_score = base_reference
                    target_score = energy(target, base, log_center_error=shift).mean(axis=-2)
                ranks[start:start+n, j, e] = (
                    1+np.sum(reference_score[:, :, None] >= target_score[:, None], axis=1))/(args.references+1.)
    decisions = ranks <= .05
    if not np.array_equal(decisions[:, :, 0, :, 0], decisions[:, :, 2, :, 0]) or not np.array_equal(
            decisions[:, :, 0, :, 0], decisions[:, :, 3, :, 0]):
        raise AssertionError("Changing only the log state should not change report-energy decisions.")
    if not all(np.array_equal(decisions[:, 0, 0, :, 0], decisions[:, j, 0, :, 0]) for j in range(len(RATIOS))):
        raise AssertionError("Report-only decisions should not depend on B.")
    comparison, paired = [], []
    for j, ratio in enumerate(RATIOS):
        for e, error in enumerate(ERRORS):
            for a, target_name in enumerate(TARGETS):
                for m, method in enumerate(METHODS):
                    count = int(decisions[:, j, e, a, m].sum())
                    low, high = wilson_interval(count, args.repetitions)
                    comparison.append(dict(previous_I_to_mean_daily_cases=ratio, reference_error=error,
                                           target=target_name, method=method, repetitions=args.repetitions,
                                           rejections=count, rate=count/args.repetitions, ci_low=low, ci_high=high))
                for m in (1, 2):
                    difference = decisions[:, j, e, a, m].astype(float)-decisions[:, j, e, a, 0]
                    se = np.std(difference, ddof=1)/np.sqrt(args.repetitions)
                    paired.append(dict(previous_I_to_mean_daily_cases=ratio, reference_error=error,
                                       target=target_name, method=METHODS[m], difference_from_report=float(difference.mean()),
                                       ci_low=float(difference.mean()-1.96*se), ci_high=float(difference.mean()+1.96*se)))
    pd.DataFrame(comparison).to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv", index=False)
    np.savez_compressed(out/"replicates.npz", ranks=ranks)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(comparison).query("target == 'unchanged_reports'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--weeks", type=int, default=9)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100813)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/curvature_errors")
    main(parser.parse_args())

"""Check what full covariance whitening adds on a one-report reconstruction curve.

One NB weekly report gives q=round(C/7,2), S_next=S0-q/N and
log I_next=log((B+q)/N). The two state coordinates contain one report value.
Compute null moments by summing the discrete NB law, then compare energies
on exactly the same report draws. No fitting is involved in this mechanism check.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import nbinom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.audit_statistics import wilson_interval

MEAN = 7000.
PHI = .04
RATIOS = (1., 28., 280.)
METHODS = ("report_energy", "full_zero_noise_center", "full_expected_state_center", "quadratic_feature_limit")
TARGETS = ("null", "variance_increase", "same_variance_mixture")


def null_moments(multiplier=1.):
    r = 1/PHI
    cutoff = int(nbinom.ppf(1-1e-14, r, r/(r+MEAN))*multiplier)
    counts = np.arange(cutoff+1)
    probabilities = nbinom.pmf(counts, r, r/(r+MEAN))
    mass = float(probabilities.sum())
    probabilities /= mass
    q = np.round(counts/7., 2)
    mean = float(probabilities@q)
    variance = float(probabilities@((q-mean)**2))
    x = (q-mean)/np.sqrt(variance)
    skew = float(probabilities@(x**3))
    fourth = float(probabilities@(x**4))
    constants, rows = [], []
    for ratio in RATIOS:
        B = ratio*mean
        logarithm = np.log1p((q-mean)/(B+mean))
        slope = float(probabilities@(x*logarithm))
        remaining = logarithm-slope*x
        remaining_mean = float(probabilities@remaining)
        remaining_variance = float(probabilities@((remaining-remaining_mean)**2))
        specification = dict(B=B, mean_q=mean, variance_q=variance, slope=slope,
                             remaining_mean=remaining_mean, remaining_variance=remaining_variance,
                             skew=skew, fourth=fourth)
        constants.append(specification)
        values = score_counts(counts, specification)
        limits = values[:, 3]
        covariance = np.array([[1., slope], [slope, float(probabilities@((logarithm-probabilities@logarithm)**2))]])
        eigenvalues = np.linalg.eigvalsh(covariance)
        rows.append(dict(previous_I_to_mean_daily_cases=ratio, cutoff=cutoff, retained_probability=mass,
                         normalized_log_noise_scale=np.sqrt(variance)/(B+mean),
                         covariance_eigenvalue_ratio=float(eigenvalues[0]/eigenvalues[1]),
                         remaining_variance=remaining_variance,
                         zero_noise_remaining_mean_in_sd=remaining_mean/np.sqrt(remaining_variance),
                         mean_report_energy=float(probabilities@values[:, 0]),
                         mean_full_zero_noise_energy=float(probabilities@values[:, 1]),
                         mean_full_expected_center_energy=float(probabilities@values[:, 2]),
                         mean_quadratic_limit_energy=float(probabilities@limits),
                         full_to_polynomial_relative_rms=float(np.sqrt(probabilities@((values[:, 1]-limits)**2)) /
                                                               np.sqrt(probabilities@(values[:, 1]**2)))))
    return constants, rows


def score_counts(counts, constants):
    c = constants
    q = np.round(np.asarray(counts)/7., 2)
    x = (q-c["mean_q"])/np.sqrt(c["variance_q"])
    logarithm = np.log1p((q-c["mean_q"])/(c["B"]+c["mean_q"]))
    remaining = logarithm-c["slope"]*x
    v2 = c["fourth"]-c["skew"]**2-1
    return np.stack([x*x,
                     .5*(x*x+remaining**2/c["remaining_variance"]),
                     .5*(x*x+(remaining-c["remaining_mean"])**2/c["remaining_variance"]),
                     .5*(x*x+(x*x-c["skew"]*x)**2/v2)], axis=-1)


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    constants, moments = null_moments()
    extended, _ = null_moments(1.3)
    max_constant_change = max(abs(c[key]-e[key])/max(abs(e[key]), 1e-30)
                              for c, e in zip(constants, extended)
                              for key in ("remaining_variance", "slope", "variance_q", "fourth"))
    if max_constant_change > 1e-7:
        raise AssertionError("Truncation of the NB moment sum is material.")
    pd.DataFrame(moments).to_csv(out/"null_moments.csv", index=False)
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references,
                    independent_weekly_reports=args.weeks, mean_weekly_count=MEAN, phi=PHI,
                    ratios=RATIOS, methods=METHODS, targets=TARGETS,
                    null_moment_relative_truncation_change=max_constant_change,
                    centering="Mapped mean q (zero-noise counterpart), or expected mapped state. These are distinct centering choices, not two names for one method.",
                    alternative_variance="Mean fixed, phi multiplied by 1.5625.",
                    alternative_mixture="Independently per report mix NB(phi=.02) with probability .95 and NB(phi=.42) with probability .05. The mean and variance match NB(phi=.04).",
                    scope="A curvature mechanism comparison on one-report observation maps. It does not compare independent biological noise directions or establish a real-data advantage.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    decisions = np.zeros((args.repetitions, len(RATIOS), len(TARGETS), len(METHODS)), dtype=bool)
    score_means = np.empty((args.repetitions, len(RATIOS), len(TARGETS), len(METHODS)))
    for start in range(0, args.repetitions, args.batch):
        b = min(args.batch, args.repetitions-start)
        r = 1/PHI
        reference = rng.negative_binomial(r, r/(r+MEAN), size=(b, args.references, args.weeks))
        target = rng.negative_binomial(r, r/(r+MEAN), size=(b, len(TARGETS), args.weeks))
        alt_r = 1/(PHI*1.5625)
        target[:, 1] = rng.negative_binomial(alt_r, alt_r/(alt_r+MEAN), size=(b, args.weeks))
        mixture_phi = np.where(rng.random((b, args.weeks)) < .05, .42, .02)
        mixture_r = 1/mixture_phi
        target[:, 2] = rng.negative_binomial(mixture_r, mixture_r/(mixture_r+MEAN))
        for j, c in enumerate(constants):
            reference_scores = score_counts(reference, c).mean(axis=-2)
            target_scores = score_counts(target, c).mean(axis=-2)
            ranks = (1+np.sum(reference_scores[:, :, None] >= target_scores[:, None], axis=1))/(args.references+1.)
            decisions[start:start+b, j] = ranks <= .05
            score_means[start:start+b, j] = target_scores
    rows, paired = [], []
    for j, ratio in enumerate(RATIOS):
        for t, target in enumerate(TARGETS):
            for m, method in enumerate(METHODS):
                count = int(decisions[:, j, t, m].sum())
                low, high = wilson_interval(count, args.repetitions)
                rows.append(dict(previous_I_to_mean_daily_cases=ratio, target=target, method=method,
                                 repetitions=args.repetitions, rejections=count, rate=count/args.repetitions,
                                 ci_low=low, ci_high=high))
            for m in (1, 2, 3):
                d = decisions[:, j, t, m].astype(float)-decisions[:, j, t, 0]
                se = np.std(d, ddof=1)/np.sqrt(args.repetitions)
                paired.append(dict(previous_I_to_mean_daily_cases=ratio, target=target, method=METHODS[m],
                                   difference_from_report_energy=float(d.mean()),
                                   ci_low=float(d.mean()-1.96*se), ci_high=float(d.mean()+1.96*se)))
    np.savez_compressed(out/"replicates.npz", decisions=decisions, target_scores=score_means)
    pd.DataFrame(rows).to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv", index=False)
    disagreements = []
    for j, ratio in enumerate(RATIOS):
        disagreements.append(dict(previous_I_to_mean_daily_cases=ratio,
                                  full_vs_polynomial_decision_disagreements=int(np.sum(decisions[:, j, :, 1] != decisions[:, j, :, 3])),
                                  decisions_compared=args.repetitions*len(TARGETS)))
    pd.DataFrame(disagreements).to_csv(out/"polynomial_agreement.csv", index=False)
    print(pd.DataFrame(moments).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--weeks", type=int, default=9)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100807)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/curvature")
    main(parser.parse_args())

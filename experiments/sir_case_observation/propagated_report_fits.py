"""Fit SIR report-forecast coefficients from independent training reports.

Reuse the observation/reset law in propagated_reports.py. Estimate beta and
sigma by the first two report moments at its known initial state. The training
moment inversion neglects the extremely small latent clipping tail there;
record its size and the resulting exact-moment discrepancy for every run.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

import propagated_reports as model

HERE = Path(__file__).resolve().parent
TRAINING_SIZES = (64, 512)
LAWS = ("fitted_reference", "true_parameter_reference")
BETA_BOUNDS = (.01, .25)


def untruncated_mean(beta):
    first, _, second = model.flow_terms(np.array(model.INITIAL), beta)
    return model.POPULATION*(first+second)


def fit_moments(sample_mean, sample_variance):
    sample_mean, sample_variance = np.asarray(sample_mean), np.asarray(sample_variance)
    low, high = np.full_like(sample_mean, BETA_BOUNDS[0]), np.full_like(sample_mean, BETA_BOUNDS[1])
    boundary = (sample_mean <= untruncated_mean(low)) | (sample_mean >= untruncated_mean(high))
    for _ in range(55):
        middle = (low+high)/2
        above = untruncated_mean(middle) > sample_mean
        high = np.where(above, middle, high)
        low = np.where(above, low, middle)
    beta = (low+high)/2
    _, _, second = model.flow_terms(np.array(model.INITIAL), beta)
    excess = np.maximum(sample_variance-sample_mean, 0.)
    sigma = np.sqrt(np.log1p(excess/(model.POPULATION*second)**2)/model.HALF_WEEK)
    return beta, sigma, boundary


def main(args):
    suffix = ("_zero_noise" if args.center == "zero_noise" else "")+("_tangent" if args.propagation == "tangent_at_zero" else "")
    out = args.out_dir or HERE/("results/propagated_report_fits"+suffix)
    out.mkdir(parents=True, exist_ok=True)
    known_mean, known_variance, _ = model.report_moments(np.array(model.INITIAL))
    check_beta, check_sigma, _ = fit_moments(known_mean, known_variance)
    if not np.allclose([check_beta, check_sigma], [model.BETA, model.SIGMA], rtol=1e-10, atol=0.):
        raise AssertionError("Population report moments do not recover their generating coefficients.")
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references, weeks=args.weeks, batch=args.batch,
                    training_sizes=TRAINING_SIZES, reference_laws=LAWS, methods=model.METHODS, targets=model.TARGETS,
                    score_center=args.center, scoring_propagation=args.propagation,
                    center_scope="The zero_noise variant sets the latent Gaussian input to zero and uses the Poisson reporting mean at that forecast, keeping all variance weights and moment fitting unchanged. This is not a canonical zero innovation for the Poisson observation itself.",
                    population=model.POPULATION, true_beta=model.BETA, gamma=model.GAMMA, true_sigma=model.SIGMA,
                    initial_state=model.INITIAL, initial_report=model.INITIAL_REPORT, half_week=model.HALF_WEEK,
                    report_model="The same two-half-week SIR, Poisson-report and reconstructed-Sunday reset implementation in propagated_reports.py.",
                    fitting="Independent one-week forecasts at the same known initial state; invert the empirical report mean for beta, then invert the excess report variance for sigma. Sample variance uses n-1. Keep beta at a stated bound or sigma=0 when moments fall outside the parameter range; discard no fits.",
                    beta_bounds=BETA_BOUNDS,
                    moment_equations="Without latent clipping, E C=N*(d1+m2); Var C=E C+(N*m2)^2*expm1(sigma^2*h), with d1=h*beta*S*I and m2=h*beta*(S-d1)*I*exp(h*(beta*S-gamma)). Record exact clipped-moment differences.",
                    oracle="True-parameter references still use each estimated beta and sigma for centering and weighting; this supplies a common-level sensitivity comparison using known simulation truth.",
                    scope="Repeated moment fitting of the specified SIR report-forecast implementation. It is not a likelihood fit, a neural-network refit, or a calibration result for the actual six-country data.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    ranks = np.empty((args.repetitions, len(TRAINING_SIZES), len(model.TARGETS), len(LAWS), len(model.METHODS)), dtype=np.float32)
    fits = np.empty((args.repetitions, len(TRAINING_SIZES), 2))
    clipping_probabilities = np.empty((args.repetitions, len(TRAINING_SIZES)))
    moment_errors = np.empty((args.repetitions, len(TRAINING_SIZES), 2))
    boundaries = np.zeros((len(TRAINING_SIZES), 2), dtype=int)
    clip_counts = np.zeros((len(TRAINING_SIZES), len(LAWS)+len(model.TARGETS), 3), dtype=np.int64)
    for start in range(0, args.repetitions, args.batch):
        n = min(args.batch, args.repetitions-start)
        for t, training_n in enumerate(TRAINING_SIZES):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, start, training_n]))
            initial = np.broadcast_to(model.INITIAL, (n, training_n, 2))
            training, _ = model.draw_report(rng, initial, model.BETA, model.SIGMA)
            mean, variance = training.mean(axis=1), training.var(axis=1, ddof=1)
            beta, sigma, beta_boundary = fit_moments(mean, variance)
            fits[start:start+n, t] = np.column_stack([beta, sigma])
            boundaries[t] += [np.sum(beta_boundary), np.sum(sigma == 0)]
            exact_mean, exact_variance, clipping = model.report_moments(np.array(model.INITIAL), beta, sigma)
            clipping_probabilities[start:start+n, t] = clipping
            moment_errors[start:start+n, t] = np.column_stack([(exact_mean-mean)/np.maximum(mean, 1.),
                                                                (exact_variance-variance)/np.maximum(variance, 1.)])
            reference_scores = []
            for l, law in enumerate(LAWS):
                generating_beta = beta[:, None] if law == "fitted_reference" else model.BETA
                generating_sigma = sigma[:, None] if law == "fitted_reference" else model.SIGMA
                reference = model.simulate(rng, (n, args.references), args.weeks, generating_beta, generating_sigma,
                                            score_beta=beta[:, None], score_sigma=sigma[:, None], score_center=args.center,
                                            score_propagation=args.propagation)
                reference_scores.append(reference["energy"])
                clip_counts[t, l] += [n*args.references, np.sum(reference["latent_clips"] > 0),
                                     np.sum(reference["observed_clips"] > 0)]
            for a, target in enumerate(model.TARGETS):
                generating_beta = model.BETA*(1.15 if target == "infection_rate_increase" else 1.)
                generating_sigma = model.SIGMA*(1.25 if target == "volatility_increase" else 1.)
                simulated = model.simulate(rng, (n,), args.weeks, generating_beta, generating_sigma,
                                            score_beta=beta, score_sigma=sigma, score_center=args.center,
                                            score_propagation=args.propagation)
                for l, reference in enumerate(reference_scores):
                    ranks[start:start+n, t, a, l] = (
                        1+np.sum(reference >= simulated["energy"][:, None], axis=1))/(args.references+1.)
                clip_counts[t, len(LAWS)+a] += [n, np.sum(simulated["latent_clips"] > 0),
                                               np.sum(simulated["observed_clips"] > 0)]
    decisions = ranks <= .05
    rows, paired, fitting, clipping_rows = [], [], [], []
    for t, training_n in enumerate(TRAINING_SIZES):
        fitting.append(dict(training_reports=training_n, beta_mean=float(fits[:, t, 0].mean()),
                            beta_rmse=float(np.sqrt(np.mean((fits[:, t, 0]-model.BETA)**2))),
                            sigma_mean=float(fits[:, t, 1].mean()), sigma_rmse=float(np.sqrt(np.mean((fits[:, t, 1]-model.SIGMA)**2))),
                            beta_boundary_fits=int(boundaries[t, 0]), zero_sigma_fits=int(boundaries[t, 1]),
                            largest_fitted_training_clip_probability=float(clipping_probabilities[:, t].max()),
                            largest_exact_mean_relative_error=float(np.max(abs(moment_errors[:, t, 0]))),
                            largest_exact_variance_relative_error=float(np.max(abs(moment_errors[:, t, 1])))))
        for l, law in enumerate([*LAWS, *model.TARGETS]):
            clipping_rows.append(dict(training_reports=training_n, law=law, paths=int(clip_counts[t, l, 0]),
                                      latent_clip_paths=int(clip_counts[t, l, 1]), reconstructed_sunday_clip_paths=int(clip_counts[t, l, 2])))
        for a, target in enumerate(model.TARGETS):
            for l, law in enumerate(LAWS):
                for m, method in enumerate(model.METHODS):
                    count = int(decisions[:, t, a, l, m].sum())
                    low, high = model.wilson_interval(count, args.repetitions)
                    rows.append(dict(training_reports=training_n, target=target, reference_law=law,
                                     method=method, repetitions=args.repetitions, rejections=count,
                                     rate=count/args.repetitions, ci_low=low, ci_high=high))
                for m in (0, 1):
                    difference = decisions[:, t, a, l, 2].astype(float)-decisions[:, t, a, l, m]
                    se = np.std(difference, ddof=1)/np.sqrt(args.repetitions)
                    paired.append(dict(training_reports=training_n, target=target, reference_law=law,
                                       comparator=model.METHODS[m], propagated_minus_comparator=float(difference.mean()),
                                       ci_low=float(difference.mean()-1.96*se), ci_high=float(difference.mean()+1.96*se)))
    for name, data in [("comparison", rows), ("paired", paired), ("fitting", fitting), ("clipping", clipping_rows)]:
        pd.DataFrame(data).to_csv(out/f"{name}.csv", index=False)
    np.savez_compressed(out/"replicates.npz", ranks=ranks, fitted_parameters=fits,
                        training_clip_probabilities=clipping_probabilities, training_moment_relative_errors=moment_errors)
    print(pd.DataFrame(fitting).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--weeks", type=int, default=9)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100817)
    parser.add_argument("--center", choices=model.CENTERS, default="conditional_mean")
    parser.add_argument("--propagation", choices=model.PROPAGATIONS, default="exact")
    parser.add_argument("--out-dir", type=Path)
    main(parser.parse_args())

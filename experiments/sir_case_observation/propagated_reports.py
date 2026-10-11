"""Known-parameter SIR forecast segments followed by case reporting.

From each reconstructed Sunday state run a two-substep, seven-day SIR
forecast. Report a Poisson count with mean population times its susceptible
loss on the next Sunday. The reported count enters the archived seven-day
smoothing and state reconstruction. That reconstructed Sunday state starts
the next forecast segment. This reset is part of the specified forecast
implementation; it is not an uninterrupted latent epidemic trajectory.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import beta as beta_distribution

from observation import DECAY, reconstruct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.audit_statistics import wilson_interval

POPULATION = 1_000_000.
BETA = .15
GAMMA = .10
SIGMA = .20
HALF_WEEK = 3.5
INITIAL = (.99, .0002)
INITIAL_REPORT = 49
METHODS = ("fixed_report_scale", "reporting_variance_only", "propagated_and_reporting_variance")
TARGETS = ("null", "volatility_increase", "infection_rate_increase")
CENTERS = ("conditional_mean", "zero_noise")
PROPAGATIONS = ("exact", "tangent_at_zero")


def paired_rejection_interval(first, second):
    """Conservative 95% bounds, retaining uncertainty for rare discordances."""
    first, second = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    n = len(first)
    only_first, only_second = int(np.sum(first & ~second)), int(np.sum(second & ~first))
    bounds = []
    for count in (only_first, only_second):
        low = 0. if count == 0 else float(beta_distribution.ppf(.0125, count, n-count+1))
        high = 1. if count == n else float(beta_distribution.ppf(.9875, count+1, n-count))
        bounds.append((low, high))
    return dict(difference=(only_first-only_second)/n, ci_low=bounds[0][0]-bounds[1][1],
                ci_high=bounds[0][1]-bounds[1][0], only_first=only_first, only_second=only_second)


def visible_state(raw_state):
    return np.clip(raw_state, [1e-6, 1e-8], [1-1e-6, 1-1e-8])


def flow_terms(state, beta):
    susceptible, infected = state[..., 0], state[..., 1]
    first_loss = HALF_WEEK*beta*susceptible*infected
    middle_susceptible = susceptible-first_loss
    if np.any(middle_susceptible <= 0):
        raise ValueError("First Euler susceptible state must be positive for this parameter range.")
    second_mean_unclipped = (HALF_WEEK*beta*middle_susceptible*infected*
                             np.exp(HALF_WEEK*(beta*susceptible-GAMMA)))
    return first_loss, middle_susceptible, second_mean_unclipped


def report_moments(state, beta=BETA, sigma=SIGMA, *, report_phi=0.):
    first, bound, second_mean = flow_terms(state, beta)
    t = sigma*np.sqrt(HALF_WEEK)
    if np.all(t == 0):
        mean = POPULATION*(first+np.minimum(second_mean, bound))
        return mean, mean+report_phi*mean**2, (second_mean > bound).astype(float)
    log_a = np.log(second_mean)-.5*t*t
    cutoff = (np.log(bound)-log_a)/np.where(t == 0, 1., t)
    first_moment = second_mean*ndtr(cutoff-t)+bound*ndtr(-cutoff)
    second_moment = second_mean**2*np.exp(t*t)*ndtr(cutoff-2*t)+bound**2*ndtr(-cutoff)
    first_moment = np.where(t == 0, np.minimum(second_mean, bound), first_moment)
    propagated_variance = POPULATION**2*np.maximum(second_moment-first_moment**2, 0.)
    propagated_variance = np.where(t == 0, 0., propagated_variance)
    mean = POPULATION*(first+first_moment)
    variance = mean+propagated_variance
    if report_phi:
        variance += report_phi*(mean**2+propagated_variance)
    return mean, variance, np.where(t == 0, second_mean > bound, ndtr(-cutoff))


def draw_report(rng, state, beta, sigma, *, report_phi=0.):
    first, bound, second_mean = flow_terms(state, beta)
    t = sigma*np.sqrt(HALF_WEEK)
    random_loss = second_mean*np.exp(t*rng.normal(size=first.shape)-.5*t*t)
    latent_clipped = random_loss > bound
    rate = POPULATION*(first+np.minimum(random_loss, bound))
    count = (rng.negative_binomial(1/report_phi, 1/(1+report_phi*rate)) if report_phi else rng.poisson(rate))
    return count, latent_clipped


def report_center(state, beta=BETA, sigma=SIGMA, convention="conditional_mean"):
    if convention == "conditional_mean":
        return report_moments(state, beta, sigma)[0]
    if convention != "zero_noise":
        raise ValueError(f"Unknown report center: {convention}")
    first, bound, second_mean = flow_terms(state, beta)
    # Set the latent Gaussian input to zero, retaining the Ito drift. For
    # the observation step use its Poisson mean at that latent forecast.
    return POPULATION*(first+np.minimum(second_mean*np.exp(-.5*sigma**2*HALF_WEEK), bound))


def tangent_latent_variance(state, beta=BETA, sigma=SIGMA):
    _, bound, second_mean = flow_terms(state, beta)
    zero_loss = second_mean*np.exp(-.5*sigma**2*HALF_WEEK)
    derivative = np.where(zero_loss < bound, POPULATION*zero_loss*sigma*np.sqrt(HALF_WEEK), 0.)
    return derivative**2


def advance_week(raw_state, old_report, new_report):
    state = np.array(raw_state, dtype=float, copy=True)
    old_rate = np.round(old_report/7., 2)/POPULATION
    new_rate = np.round(new_report/7., 2)/POPULATION
    for _ in range(6):
        state[..., 0] -= old_rate
        state[..., 1] = DECAY*state[..., 1]+old_rate
    state[..., 0] -= new_rate
    state[..., 1] = DECAY*state[..., 1]+new_rate
    return state


def simulate(rng, shape, weeks, beta, sigma, *, score_beta=BETA, score_sigma=SIGMA,
             score_center="conditional_mean", score_propagation="exact", report_phi=0., keep=False):
    raw_state = np.broadcast_to(INITIAL, (*shape, 2)).copy()
    old_report = np.full(shape, INITIAL_REPORT, dtype=float)
    energies = np.zeros((*shape, len(METHODS)))
    latent_clips, observed_clips = np.zeros(shape, dtype=int), np.zeros(shape, dtype=int)
    report_counts, starts, means, variances, centers, scoring_variances = [], [], [], [], [], []
    initial_variance = report_moments(np.array(INITIAL), score_beta, score_sigma, report_phi=report_phi)[1]
    for j in range(weeks):
        state = visible_state(raw_state)
        predicted_mean, propagated_variance, _ = report_moments(state, score_beta, score_sigma, report_phi=report_phi)
        count, clipped = draw_report(rng, state, beta, sigma, report_phi=report_phi)
        center = (predicted_mean if score_center == "conditional_mean" else
                  report_center(state, score_beta, score_sigma, score_center))
        if score_propagation == "exact":
            scoring_variance = propagated_variance
        elif score_propagation == "tangent_at_zero":
            tangent = tangent_latent_variance(state, score_beta, score_sigma)
            scoring_variance = predicted_mean+tangent+report_phi*(predicted_mean**2+tangent)
        else:
            raise ValueError(f"Unknown propagation variance: {score_propagation}")
        residual = count-center
        frozen_mean_reporting_variance = predicted_mean+report_phi*predicted_mean**2
        energies += np.stack([residual**2/initial_variance,
                              residual**2/frozen_mean_reporting_variance,
                              residual**2/scoring_variance], axis=-1)
        latent_clips += clipped
        if keep:
            report_counts.append(count)
            starts.append(state)
            means.append(predicted_mean)
            variances.append(propagated_variance)
            centers.append(center)
            scoring_variances.append(scoring_variance)
        raw_state = advance_week(raw_state, old_report, count)
        observed_clips += np.any(raw_state != visible_state(raw_state), axis=-1)
        old_report = count
    answer = dict(energy=energies/weeks, latent_clips=latent_clips, observed_clips=observed_clips)
    if keep:
        answer.update(counts=np.stack(report_counts, axis=-1), starts=np.stack(starts, axis=-2),
                      means=np.stack(means, axis=-1), variances=np.stack(variances, axis=-1),
                      centers=np.stack(centers, axis=-1), scoring_variances=np.stack(scoring_variances, axis=-1),
                      final_raw_state=raw_state)
    return answer


def numerical_checks(out, seed, center, propagation):
    rng = np.random.default_rng(seed)
    checks = []
    for susceptible, infected in [INITIAL, (.98, .002), (.85, .03), (.25, .7)]:
        state = np.array([susceptible, infected])
        mean, variance, clipping = report_moments(state)
        simulated, clips = draw_report(rng, np.broadcast_to(state, (200_000, 2)), BETA, SIGMA)
        checks.append(dict(susceptible=susceptible, infected=infected, exact_mean=float(mean),
                           monte_carlo_mean=float(simulated.mean()), mean_error_in_mc_se=float((simulated.mean()-mean)/np.sqrt(variance/len(simulated))),
                           exact_variance=float(variance), monte_carlo_variance=float(simulated.var(ddof=1)),
                           variance_ratio=float(simulated.var(ddof=1)/variance),
                           exact_latent_clip_probability=float(clipping), monte_carlo_latent_clip_fraction=float(clips.mean())))
    saved = simulate(rng, (256,), 9, BETA, SIGMA, score_center=center,
                     score_propagation=propagation, keep=True)
    dates = pd.date_range("2020-04-06", periods=63)
    direct, _ = reconstruct(dates, saved["counts"], [0, 0, 0, 0, 0, INITIAL_REPORT], INITIAL, POPULATION)
    raw = np.broadcast_to(INITIAL, (256, 2)).copy()
    states = []
    previous = np.full(256, INITIAL_REPORT, dtype=float)
    for j in range(9):
        raw = advance_week(raw, previous, saved["counts"][:, j])
        states.append(visible_state(raw))
        previous = saved["counts"][:, j]
    mismatch = float(np.max(abs(np.stack(states, axis=1)-direct[:, 6::7])))
    if mismatch > 1e-12:
        raise AssertionError("Sunday updates disagree with the archived-data reconstruction.")
    # With no latent diffusion the propagated contribution is exactly zero.
    mean, variance, _ = report_moments(saved["starts"], sigma=0.)
    if not np.array_equal(mean, variance):
        raise AssertionError("At sigma=0 only Poisson reporting variance should remain.")
    zero_sigma_center_error = float(np.max(abs(report_center(saved["starts"], sigma=0., convention="zero_noise")-mean)))
    if zero_sigma_center_error != 0:
        raise AssertionError("The two centers must coincide at sigma=0.")
    # Independently apply the zero-noise first Euler update to log I.
    s, i = saved["starts"][..., 0], saved["starts"][..., 1]
    loss_1 = HALF_WEEK*BETA*s*i
    i_mid = np.exp(np.log(i)+HALF_WEEK*(BETA*s-GAMMA-.5*SIGMA**2))
    deterministic_center = POPULATION*(loss_1+np.minimum(HALF_WEEK*BETA*(s-loss_1)*i_mid, s-loss_1))
    zero_noise_center_error = float(np.max(abs(deterministic_center-report_center(saved["starts"], convention="zero_noise")) /
                                         np.maximum(deterministic_center, 1.)))
    if zero_noise_center_error > 1e-12:
        raise AssertionError("The report center disagrees with the zero-noise latent Euler forecast.")
    first, bound, second = flow_terms(saved["starts"], BETA)
    eps, t = 1e-5, SIGMA*np.sqrt(HALF_WEEK)
    plus = POPULATION*(first+np.minimum(second*np.exp(t*eps-.5*t*t), bound))
    minus = POPULATION*(first+np.minimum(second*np.exp(-t*eps-.5*t*t), bound))
    numerical_variance = ((plus-minus)/(2*eps))**2
    tangent_variance = tangent_latent_variance(saved["starts"])
    tangent_derivative_error = float(np.max(abs(numerical_variance-tangent_variance)/np.maximum(tangent_variance, 1.)))
    if tangent_derivative_error > 1e-8:
        raise AssertionError("The tangent latent variance failed a direct derivative check.")
    pd.DataFrame(checks).to_csv(out/"conditional_moment_checks.csv", index=False)
    (out/"reconstruction_checks.json").write_text(json.dumps(dict(max_sunday_reconstruction_error=mismatch,
                           sigma_zero_has_only_reporting_variance=True, sigma_zero_center_error=zero_sigma_center_error,
                           zero_noise_center_relative_error=zero_noise_center_error,
                           tangent_derivative_relative_error=tangent_derivative_error, check_seed=seed), indent=2)+"\n")
    np.savez_compressed(out/"example_paths.npz", counts=saved["counts"], sunday_start_states=saved["starts"],
                        predicted_means=saved["means"], propagated_variances=saved["variances"],
                        score_centers=saved["centers"], scoring_variances=saved["scoring_variances"], reconstructed_states=direct)


def main(args):
    suffix = ("_zero_noise" if args.center == "zero_noise" else "")+("_tangent" if args.propagation == "tangent_at_zero" else "")
    out = args.out_dir or HERE/("results/propagated_reports"+suffix)
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references, weeks=args.weeks, batch=args.batch,
                    population=POPULATION, beta=BETA, gamma=GAMMA, sigma=SIGMA, initial_state=INITIAL,
                    initial_report=INITIAL_REPORT, half_week=HALF_WEEK, reconstruction_decay_days=28,
                    methods=METHODS, targets=TARGETS, score_center=args.center, scoring_propagation=args.propagation,
                    tangent_variant="Replace only the latent-flow variance contribution in the third score by the squared derivative of the Poisson intensity at zero latent Gaussian noise. Keep the exact expected Poisson variance, fixed common scale, centers and generated reports unchanged.",
                    center_conventions="conditional_mean: integrate latent Gaussian and Poisson reporting noise. zero_noise: set latent Gaussian input to zero, retain the Ito correction, then use the Poisson mean at that forecast. It is not a claim that Poisson reporting has a canonical zero-noise input. The three variance weights are unchanged.",
                    forecast="Two Euler half-weeks, starting from the latest reconstructed Sunday state. Project only the final latent susceptible value to be nonnegative. The second-half log-I noise integrates out of the reported susceptible loss.",
                    reporting="On the next Sunday draw Poisson(population * susceptible loss). Maintain last Sunday's report rate on Monday--Saturday, then switch to round(new_count/7,2) on Sunday.",
                    reset="The reconstructed Sunday state, not the unobserved endpoint I from the forecast segment, initializes the next segment. This reset is part of this specified forecast implementation. Reconstructed clipping counts refer to these Sunday states.",
                    propagation="Poisson reporting variance equals the mean; total conditional report variance also includes the exact variance of the susceptible loss propagated from log-I noise.",
                    alternatives="During the target's forecast segments multiply sigma by 1.25, or beta by 1.15. Apply the corresponding Ito correction when sigma changes. Reference parameters and scoring stay fixed.",
                    scope="Known-parameter mechanism experiment with a fully specified observation and reset rule, not a refit of the old neural SIR model or a continuous-time latent epidemic validation.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    numerical_checks(out, args.seed+100, args.center, args.propagation)
    rng = np.random.default_rng(args.seed)
    ranks = np.empty((args.repetitions, len(TARGETS), len(METHODS)), dtype=np.float32)
    target_scores = np.empty_like(ranks, dtype=float)
    clip_counts = np.zeros((len(TARGETS)+1, 3), dtype=np.int64)
    for start in range(0, args.repetitions, args.batch):
        n = min(args.batch, args.repetitions-start)
        reference = simulate(rng, (n, args.references), args.weeks, BETA, SIGMA,
                             score_center=args.center, score_propagation=args.propagation)
        clip_counts[0] += [n*args.references, np.sum(reference["latent_clips"] > 0), np.sum(reference["observed_clips"] > 0)]
        for a, target in enumerate(TARGETS):
            sigma = SIGMA*(1.25 if target == "volatility_increase" else 1.)
            beta = BETA*(1.15 if target == "infection_rate_increase" else 1.)
            simulated = simulate(rng, (n,), args.weeks, beta, sigma,
                                 score_center=args.center, score_propagation=args.propagation)
            score = simulated["energy"]
            target_scores[start:start+n, a] = score
            ranks[start:start+n, a] = (1+np.sum(reference["energy"] >= score[:, None], axis=1))/(args.references+1.)
            clip_counts[a+1] += [n, np.sum(simulated["latent_clips"] > 0), np.sum(simulated["observed_clips"] > 0)]
    decisions = ranks <= .05
    rows, paired = [], []
    for a, target in enumerate(TARGETS):
        for m, method in enumerate(METHODS):
            count = int(decisions[:, a, m].sum())
            low, high = wilson_interval(count, args.repetitions)
            rows.append(dict(target=target, method=method, repetitions=args.repetitions,
                             rejections=count, rate=count/args.repetitions, ci_low=low, ci_high=high))
        for m in (0, 1):
            difference = decisions[:, a, 2].astype(float)-decisions[:, a, m]
            se = np.std(difference, ddof=1)/np.sqrt(args.repetitions)
            paired.append(dict(target=target, comparator=METHODS[m], propagated_minus_comparator=float(difference.mean()),
                               ci_low=float(difference.mean()-1.96*se), ci_high=float(difference.mean()+1.96*se)))
    pd.DataFrame(rows).to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv", index=False)
    pd.DataFrame(clip_counts, columns=["paths", "latent_clip_paths", "reconstructed_clip_paths"],
                 index=["reference", *TARGETS]).to_csv(out/"clipping.csv", index_label="law")
    np.savez_compressed(out/"replicates.npz", ranks=ranks, target_scores=target_scores)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--weeks", type=int, default=9)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100815)
    parser.add_argument("--center", choices=CENTERS, default="conditional_mean")
    parser.add_argument("--propagation", choices=PROPAGATIONS, default="exact")
    parser.add_argument("--out-dir", type=Path)
    main(parser.parse_args())

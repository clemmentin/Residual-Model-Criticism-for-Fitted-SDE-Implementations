"""Does covariance whitening after log(I) retain a report-time contrast?

Four independent two-week forecast blocks share a known starting state.
An alternative transfers whole groups of seven cases from the first week to
the second, so both raw two-week totals and rounded reconstruction totals
stay exactly the same. Reverse the two weeks for the opposite direction.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from observation_intervals import COUNT_MEAN, PHI, rounded_report_moments, wilson_interval

HERE = Path(__file__).resolve().parent
TAUS = (28., 112., 448., 1792., np.inf)
BLOCKS = 4
INITIAL_I_COUNT = 1000.
SHIFT_GROUPS = 86
METHODS = ("direct_report_energy", "log_covariance_mapped_mean", "log_covariance_expected_center",
           "log_tangent_mapped_mean", "log_tangent_expected_center")
TARGETS = ("null", "later_week_transfer", "earlier_week_transfer")


def rounded_units(counts):
    # q is the archived two-decimal daily equivalent. Integer hundredths
    # preserve its arithmetic under a transfer of seven whole cases.
    return np.rint(100*np.round(np.asarray(counts)/7., 2)).astype(np.int64)


def coordinates(counts, tau, mean_q, variance_q, initial_i_count=INITIAL_I_COUNT):
    units = rounded_units(counts)
    total = units.sum(axis=-1)/100.
    first = units[..., 0]/100.
    decay = np.exp(-1/tau)
    a = decay**7
    gain = sum(decay**j for j in range(7))
    initial_part = initial_i_count*decay**14
    end_infected = initial_part+gain*(total-(1-a)*first)
    mean_infected = initial_part+gain*(1+a)*mean_q
    strong = -(total-2*mean_q)/np.sqrt(2*variance_q)
    log_increment = np.log1p((end_infected-mean_infected)/mean_infected)
    return np.stack([strong, log_increment], axis=-1)


def energy(counts, tau, mean_q, variance_q, specification, initial_i_count=INITIAL_I_COUNT):
    residual = rounded_units(counts)/100.-mean_q
    direct = np.mean(np.sum(residual**2/variance_q, axis=-1)/2., axis=-1)
    values = coordinates(counts, tau, mean_q, variance_q, initial_i_count)
    inverse = specification["inverse"]
    mapped = .5*np.mean(np.einsum("...i,ij,...j->...", values, inverse, values), axis=-1)
    centered = values-np.array([0., specification["log_mean"]])
    expected = .5*np.mean(np.einsum("...i,ij,...j->...", centered, inverse, centered), axis=-1)
    tangent = specification["tangent_inverse"]
    tangent_mapped = .5*np.mean(np.einsum("...i,ij,...j->...", values, tangent, values), axis=-1)
    tangent_expected = .5*np.mean(np.einsum("...i,ij,...j->...", centered, tangent, centered), axis=-1)
    return np.stack([direct, mapped, expected, tangent_mapped, tangent_expected], axis=-1)


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    mean_q, variance_q = rounded_report_moments()
    r, p = 1/PHI, 1/(1+PHI*COUNT_MEAN)
    pilot_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 67]))
    pilot = pilot_rng.negative_binomial(r, p, size=(args.covariance_pilot, 2))
    specifications, geometry = [], []
    for tau in TAUS:
        values = coordinates(pilot, tau, mean_q, variance_q)
        covariance = np.cov(values, rowvar=False, ddof=1)
        inverse = np.linalg.inv(covariance)
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues[0] <= 0:
            raise AssertionError("The log-coordinate pilot covariance is not positive definite.")
        log_mean = float(values[:, 1].mean())
        remaining_fraction = 1-covariance[0, 1]**2/(covariance[0, 0]*covariance[1, 1])
        a = np.exp(-7/tau)
        decay = np.exp(-1/tau)
        gain = sum(decay**day for day in range(7))
        mean_infected = INITIAL_I_COUNT*decay**14+gain*(1+decay**7)*mean_q
        jacobian = np.array([[-1/np.sqrt(2*variance_q), -1/np.sqrt(2*variance_q)],
                             [gain*decay**7/mean_infected, gain/mean_infected]])
        tangent_covariance = variance_q*jacobian@jacobian.T
        tangent_eigenvalues = np.linalg.eigvalsh(tangent_covariance)
        tangent_rank = int(np.sum(tangent_eigenvalues > 1e-12*tangent_eigenvalues[-1]))
        tangent_inverse = np.linalg.pinv(tangent_covariance, rcond=1e-12, hermitian=True)
        physical_remaining_fraction = (1-a)**2/(2*(1+a*a))
        half_remaining = []
        for part in np.array_split(values, 2):
            c = np.cov(part, rowvar=False, ddof=1)
            half_remaining.append(c[1, 1]-c[0, 1]**2/c[0, 0])
        remaining_variance = covariance[1, 1]-covariance[0, 1]**2/covariance[0, 0]
        specifications.append(dict(inverse=inverse, log_mean=log_mean, tangent_inverse=tangent_inverse))
        # A separate direct linear-matrix check for the finite-decay physical
        # endpoints. The scoring benchmark itself uses the exact report form.
        physical_error = np.nan
        if np.isfinite(tau):
            physical_map = np.array([[-1., -1.], [a, 1.]])
            physical_map /= np.sqrt(np.array([2., 1+a*a])*variance_q)[:, None]
            physical_cov = variance_q*physical_map@physical_map.T
            source_residual = rounded_units(pilot[:1000])/100.-mean_q
            physical_residual = source_residual@physical_map.T
            score_physical = np.einsum("...i,ij,...j->...", physical_residual, np.linalg.inv(physical_cov), physical_residual)
            score_report = np.sum(source_residual**2/variance_q, axis=-1)
            physical_error = float(np.max(abs(score_physical-score_report))/max(float(score_report.max()), 1.))
            if physical_error > 1e-8:
                raise AssertionError("The finite-decay physical whitening identity is numerically inaccurate.")
        geometry.append(dict(tau="no_decay" if not np.isfinite(tau) else f"{tau:g}",
                             physical_linear_rank=2 if np.isfinite(tau) else 1,
                             log_covariance_rank=int(np.linalg.matrix_rank(covariance)),
                             tangent_covariance_retained_rank=tangent_rank,
                             physical_remaining_variance_fraction=float(physical_remaining_fraction),
                             log_remaining_variance_fraction=float(remaining_fraction),
                             log_remaining_variance=float(remaining_variance), log_mean=log_mean,
                             pilot_half_1_to_full_weak_variance=float(half_remaining[0]/remaining_variance),
                             pilot_half_2_to_full_weak_variance=float(half_remaining[1]/remaining_variance),
                             physical_whitening_relative_error=physical_error))
    pd.DataFrame(geometry).to_csv(out/"covariance_geometry.csv", index=False)
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references, batch=args.batch,
                    covariance_pilot=args.covariance_pilot, independent_two_week_blocks=BLOCKS,
                    count_mean=COUNT_MEAN, phi=PHI, initial_I_times_population=INITIAL_I_COUNT,
                    tau_values=["no_decay" if not np.isfinite(t) else t for t in TAUS],
                    transfer_groups_of_seven=SHIFT_GROUPS, methods=METHODS, targets=TARGETS,
                    transfer="Move 7*min(86,floor(C_first/7)) cases from the first week to the second; reverse the resulting pair for the earlier-week alternative. Nonnegative integer reports, raw totals and summed two-decimal daily equivalents are all preserved. The two alternative direct-report energies coincide pathwise.",
                    centering="Log-covariance scores use the mapped null report mean or the expected log state estimated from the same independent covariance pilot. The first coordinate's true mean is zero.",
                    covariance="A separate pilot of independent report pairs estimates the full (standardized susceptible, log-I) covariance at each tau. Conditioning on this fixed pilot, target and reference scores use the same map, center and weights.",
                    tangent_covariance="Separately propagate the known report covariance through the observation-map Jacobian at the null report mean. Retain eigenvalues above 1e-12 of the largest; at no decay this tangent matrix has rank one.",
                    extension="The two tangent scores were added after the first full-covariance run to check the covariance convention used in the main manuscript. They use the same counts, covariance pilot for the expected center, and preserved random stream.",
                    physical_benchmark="At every finite tau, the direct report energy equals the full covariance energy in physical (S,I) coordinates. At no decay the physical endpoint map loses rank, so direct report energy must not be described as invertible endpoint whitening there.",
                    scope="A controlled coordinate and centering comparison, not a pure weighting comparison in one fixed coordinate system. Monte Carlo intervals condition on the common independent covariance pilot; no parameter fitting is performed.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    ranks = np.empty((args.repetitions, len(TAUS), len(TARGETS), len(METHODS)), dtype=np.float32)
    maximum_pair_total = int(pilot.sum(axis=-1).max())
    transferred_less_than_full = 0
    for start in range(0, args.repetitions, args.batch):
        n = min(args.batch, args.repetitions-start)
        reference = rng.negative_binomial(r, p, size=(n, args.references, BLOCKS, 2))
        original = rng.negative_binomial(r, p, size=(n, BLOCKS, 2))
        transfer = np.minimum(SHIFT_GROUPS, original[..., 0]//7)
        later = original.copy()
        later[..., 0] -= 7*transfer
        later[..., 1] += 7*transfer
        earlier = later[..., ::-1]
        target = np.stack([original, later, earlier], axis=1)
        if not np.array_equal(rounded_units(original).sum(axis=-1), rounded_units(later).sum(axis=-1)):
            raise AssertionError("The reporting transfer changed the reconstructed two-week total.")
        if np.any(target < 0):
            raise AssertionError("The transfer created a negative report.")
        transferred_less_than_full += int(np.sum(transfer < SHIFT_GROUPS))
        maximum_pair_total = max(maximum_pair_total, int(reference.sum(axis=-1).max()), int(target.sum(axis=-1).max()))
        for j, (tau, specification) in enumerate(zip(TAUS, specifications)):
            reference_score = energy(reference, tau, mean_q, variance_q, specification)
            target_score = energy(target, tau, mean_q, variance_q, specification)
            if not np.array_equal(target_score[:, 1, 0], target_score[:, 2, 0]):
                raise AssertionError("Reversing an equal-mean pair should preserve its report energy.")
            if not np.isfinite(tau) and not np.all(target_score[:, :1, 1:] == target_score[:, 1:, 1:]):
                raise AssertionError("With no decay, endpoint scores must depend only on the preserved total.")
            ranks[start:start+n, j] = (1+np.sum(reference_score[:, :, None] >= target_score[:, None], axis=1))/(args.references+1.)
    # All reported samples lie inside the original state clipping region at
    # N=1e6, S0=.99, I0=.001. The transfer preserves their total exactly.
    if maximum_pair_total >= 980_000:
        raise AssertionError("A sampled endpoint can hit a reconstruction clipping boundary.")
    decisions = ranks <= .05
    rows, paired = [], []
    for j, tau in enumerate(TAUS):
        name = "no_decay" if not np.isfinite(tau) else f"{tau:g}"
        for a, target in enumerate(TARGETS):
            for m, method in enumerate(METHODS):
                count = int(decisions[:, j, a, m].sum())
                low, high = wilson_interval(count, args.repetitions)
                rows.append(dict(tau=name, target=target, method=method, repetitions=args.repetitions,
                                 rejections=count, rate=count/args.repetitions, ci_low=low, ci_high=high))
            for m in range(1, len(METHODS)):
                difference = decisions[:, j, a, m].astype(float)-decisions[:, j, a, 0]
                se = np.std(difference, ddof=1)/np.sqrt(args.repetitions)
                paired.append(dict(tau=name, target=target, method=METHODS[m], log_minus_report=float(difference.mean()),
                                   ci_low=float(difference.mean()-1.96*se), ci_high=float(difference.mean()+1.96*se)))
    pd.DataFrame(rows).to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv", index=False)
    np.savez_compressed(out/"replicates.npz", ranks=ranks)
    (out/"checks.json").write_text(json.dumps(dict(maximum_pair_total=maximum_pair_total,
                           transfers_reduced_to_preserve_nonnegativity=transferred_less_than_full,
                           total_transfer_pairs=args.repetitions*BLOCKS,
                           report_energy_invariant_under_pair_reversal=True,
                           no_decay_log_scores_invariant_under_transfer=True), indent=2)+"\n")
    print(pd.DataFrame(geometry).to_string(index=False))
    print(pd.DataFrame(rows).query("target == 'later_week_transfer'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--covariance-pilot", type=int, default=200_000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100825)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/log_endpoint_weighting")
    main(parser.parse_args())

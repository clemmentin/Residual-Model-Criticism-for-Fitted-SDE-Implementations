"""Audit report information in daily, weekly and fortnightly proxy endpoints.

The controlled comparison uses two independent NB reports per fortnight.
It compares a diagonal joint score with full covariance weighting on the same
physical (S,I) residuals; direct report standardization is an algebraic check.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import nbinom

from observation import DECAY, reconstruct, linear_map
from audit_data import WINDOWS, ROOT

sys.path.insert(0, str(ROOT))
from experiments.audit_statistics import wilson_interval

HERE = Path(__file__).resolve().parent
TAUS = (7., 28., 112.)
COUNT_MEAN = 2000.
PHI = .04
WEEKS = 8
METHODS = ("I_endpoint_only", "joint_diagonal", "joint_full", "reports_standardized")
TARGETS = ("null", "variance_increase", "common_mean_increase", "alternating_mean_shift", "allocation_change_same_total")


def audit(out):
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv",
                      usecols=["iso_code", "date", "new_cases", "new_cases_smoothed", "population"], parse_dates=["date"])
    daily_rows, interval_rows = [], []
    for country, date in WINDOWS.items():
        source = raw[raw.iso_code.eq(country)].set_index("date").sort_index()
        population = float(source.population.dropna().iloc[0])
        beginning = pd.Timestamp(date)
        with np.load(ROOT/f"experiments/sir_joint_residuals/results/{country}.npz") as saved:
            states = saved["observed_states"]*(saved["norm_std"]+1e-8)+saved["norm_mean"]
        states[:, 1] = np.exp(states[:, 1])
        dates = pd.date_range(beginning+pd.Timedelta(days=1), periods=60)
        previous_q = source.loc[dates-pd.Timedelta(days=1), "new_cases_smoothed"].to_numpy()
        predicted = np.column_stack([states[:-1, 0]-previous_q/population,
                                     DECAY*states[:-1, 1]+previous_q/population])
        predicted = np.clip(predicted, [1e-6, 1e-8], [1-1e-6, 1-1e-8])
        for weekday_group, selected in [("new_report_date", dates.weekday == 6),
                                         ("other_dates", dates.weekday != 6)]:
            daily_rows.append(dict(country=country, date_group=weekday_group, days=int(selected.sum()),
                                   max_state_error_using_previous_report=float(np.max(abs(states[1:][selected]-predicted[selected])))))
        for horizon in (1, 7, 14):
            for start in range(0, 61-horizon, horizon):
                anchor = beginning+pd.Timedelta(days=start)
                future_dates = pd.date_range(anchor+pd.Timedelta(days=1), periods=horizon)
                reports = source.loc[future_dates[future_dates.weekday == 6], "new_cases"].to_numpy()
                q = np.round(reports/7., 2)
                preceding = source.loc[pd.date_range(anchor-pd.Timedelta(days=5), periods=6), "new_cases"].to_numpy()
                baseline, _ = reconstruct(future_dates, np.zeros_like(reports), preceding, states[start], population, clip=False)
                matrix = linear_map(future_dates, population)[-2:]
                rank = int(np.linalg.matrix_rank(matrix)) if matrix.size else 0
                endpoint_residual = states[start+horizon]-baseline[-1]
                map_error = float(np.max(abs(endpoint_residual-matrix@q)))
                if map_error > 1e-12:
                    raise AssertionError("Endpoint report map does not reproduce an observed proxy.")
                recovery_error = 0.
                recovered_exact_counts = True
                if len(reports):
                    recovered = np.linalg.lstsq(matrix, endpoint_residual, rcond=None)[0]
                    recovery_error = float(np.max(abs(recovered-q)))
                    recovered_exact_counts = bool(np.array_equal(np.rint(7*recovered), reports))
                    if not recovered_exact_counts:
                        raise AssertionError("The one- or two-report endpoint map failed to recover the observed counts.")
                interval_rows.append(dict(country=country, anchor=str(anchor.date()), days=horizon,
                                          future_reports=len(reports), endpoint_linear_rank=rank,
                                          endpoint_map_error=map_error, rounded_daily_equivalent_recovery_error=recovery_error,
                                          exact_integer_reports_recovered=recovered_exact_counts,
                                          matrix_condition=float(np.linalg.cond(matrix)) if rank == 2 else np.nan))
    pd.DataFrame(daily_rows).to_csv(out/"daily_information.csv", index=False)
    intervals = pd.DataFrame(interval_rows)
    intervals.to_csv(out/"endpoint_information.csv", index=False)
    summary = intervals.groupby(["days", "future_reports", "endpoint_linear_rank"]).agg(
        intervals=("country", "size"), max_map_error=("endpoint_map_error", "max"),
        max_report_recovery_error=("rounded_daily_equivalent_recovery_error", "max"))
    summary.to_csv(out/"endpoint_information_summary.csv")
    print(summary.to_string())


def rounded_report_moments():
    r = 1/PHI
    cutoff = int(nbinom.ppf(1-1e-14, r, r/(r+COUNT_MEAN)))
    counts = np.arange(cutoff+1)
    probability = nbinom.pmf(counts, r, r/(r+COUNT_MEAN))
    probability /= probability.sum()
    q = np.round(counts/7., 2)
    mean = float(probability@q)
    variance = float(probability@((q-mean)**2))
    return mean, variance


def endpoint_matrix(tau):
    decay = np.exp(-1/tau)
    gain = sum(decay**day for day in range(7))
    # We use population times the physical state; this common unit cancels
    # from all covariance-standardized energies.
    return np.array([[-7., -7.], [gain*decay**7, gain]])


def score(counts, mean_q, variance_q, matrix):
    report_residual = np.round(counts/7., 2)-mean_q
    report_energy = np.mean(report_residual**2/variance_q, axis=-1)
    paired = report_residual.reshape(*report_residual.shape[:-1], WEEKS//2, 2)
    endpoint = paired@matrix.T
    covariance = variance_q*matrix@matrix.T
    I_energy = np.mean(endpoint[..., 1]**2/covariance[1, 1], axis=-1)
    diagonal = .5*np.mean(np.sum(endpoint**2/np.diag(covariance), axis=-1), axis=-1)
    inverse = np.linalg.inv(covariance)
    full = .5*np.mean(np.einsum("...i,ij,...j->...", endpoint, inverse, endpoint), axis=-1)
    if not np.allclose(full, report_energy, rtol=1e-9, atol=1e-12):
        raise AssertionError("Fortnightly full weighting must equal direct report standardization.")
    return np.stack([I_energy, diagonal, full, report_energy], axis=-1)


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    audit(out)
    mean_q, variance_q = rounded_report_moments()
    mean_shift = 1.5*np.sqrt(COUNT_MEAN+PHI*COUNT_MEAN**2)
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references, batch=args.batch,
                    weeks=WEEKS, count_mean=COUNT_MEAN, phi=PHI, reconstruction_taus=TAUS,
                    methods=METHODS, targets=TARGETS, mean_rounded_daily_count=mean_q, variance_rounded_daily_count=variance_q,
                    mean_shift=mean_shift,
                    observation="Four nonoverlapping 14-day blocks starting on Saturday. Each contains two new Sunday reports; endpoints are physical (S,I), with fixed histories and inactive clipping.",
                    report_law="Eight independent NB reports with the same mean 2000 and phi=.04. Reporting and rounding are the same for every reconstruction decay.",
                    alternatives="Increase phi by 1.5625; or add 1.5 null SD to all report means; or alternate +1.5 and -1.5 null SD. Means stay positive. The latter two also change NB variances because phi is held fixed.",
                    allocation_control="Added after the first pilot to separate allocation across weeks from a change in the two-week total law: keep the same NB probability p but use shapes r*(1+delta), r*(1-delta), delta=mean_shift/mean. Independent counts then sum to the same NB(2r,p) law as under the null. Keep the original alternating-mean alternative as well.",
                    scope="Known-parameter covariance comparison on the same report vectors. Changing reconstruction tau changes the representation only; it does not refit the neural SIR. Diagonal versus full weighting isolates the matrix weights; I-only also drops a coordinate.",
                    rank_scope="Linear variation and covariance rank in unclipped physical coordinates, not the exact covariance rank after taking logarithms or a general information-dimension claim.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    ranks = np.empty((args.repetitions, len(TAUS), len(TARGETS), len(METHODS)), dtype=np.float32)
    numerical_differences = np.zeros(len(TAUS))
    largest_total_report = 0.
    for start in range(0, args.repetitions, args.batch):
        n = min(args.batch, args.repetitions-start)
        r = 1/PHI
        references = rng.negative_binomial(r, r/(r+COUNT_MEAN), size=(n, args.references, WEEKS))
        targets = np.empty((n, len(TARGETS), WEEKS), dtype=np.int64)
        # Preserve the exact original four-target random stream when adding
        # the total-preserving allocation control.
        targets[:, :4] = rng.negative_binomial(r, r/(r+COUNT_MEAN), size=(n, 4, WEEKS))
        r_alt = 1/(1.5625*PHI)
        targets[:, 1] = rng.negative_binomial(r_alt, r_alt/(r_alt+COUNT_MEAN), size=(n, WEEKS))
        targets[:, 2] = rng.negative_binomial(r, r/(r+COUNT_MEAN+mean_shift), size=(n, WEEKS))
        alternating = COUNT_MEAN+mean_shift*np.tile([1., -1.], WEEKS//2)
        targets[:, 3] = rng.negative_binomial(r, r/(r+alternating), size=(n, WEEKS))
        allocation_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 23, start]))
        allocation_shapes = r*(1+mean_shift/COUNT_MEAN*np.tile([1., -1.], WEEKS//2))
        targets[:, 4] = allocation_rng.negative_binomial(allocation_shapes, r/(r+COUNT_MEAN), size=(n, WEEKS))
        largest_total_report = max(largest_total_report, float(references.sum(axis=-1).max()), float(targets.sum(axis=-1).max()))
        for j, tau in enumerate(TAUS):
            matrix = endpoint_matrix(tau)
            reference_score = score(references, mean_q, variance_q, matrix)
            target_score = score(targets, mean_q, variance_q, matrix)
            numerical_differences[j] = max(numerical_differences[j], float(np.max(abs(reference_score[..., 2]-reference_score[..., 3]))),
                                           float(np.max(abs(target_score[..., 2]-target_score[..., 3]))))
            ranks[start:start+n, j] = (1+np.sum(reference_score[:, :, None] >= target_score[:, None], axis=1))/(args.references+1.)
    # At N=1e6, S0=.99, I0=.001, every recorded path remains strictly inside
    # the clipping bounds. No path was discarded to obtain this check.
    if largest_total_report/1e6 >= min(.99-1e-6, 1-1e-8-.001):
        raise AssertionError("A simulated path can reach a reconstruction clipping boundary.")
    decisions = ranks <= .05
    if not np.array_equal(decisions[..., 2], decisions[..., 3]):
        raise AssertionError("Roundoff changed a full-weighting versus report-energy decision.")
    if not all(np.array_equal(decisions[:, j, :, 2], decisions[:, 0, :, 2]) for j in range(len(TAUS))):
        raise AssertionError("Full-weighting decisions should not depend on reconstruction decay.")
    rows, paired, geometry = [], [], []
    for j, tau in enumerate(TAUS):
        matrix = endpoint_matrix(tau)
        covariance = variance_q*matrix@matrix.T
        eigen = np.linalg.eigvalsh(covariance)
        geometry.append(dict(tau=tau, matrix_determinant=float(np.linalg.det(matrix)),
                             covariance_eigenvalue_ratio=float(eigen[0]/eigen[1]),
                             full_vs_report_max_score_difference=float(numerical_differences[j])))
        for a, target in enumerate(TARGETS):
            for m, method in enumerate(METHODS):
                count = int(decisions[:, j, a, m].sum())
                low, high = wilson_interval(count, args.repetitions)
                rows.append(dict(tau=tau, target=target, method=method, repetitions=args.repetitions,
                                 rejections=count, rate=count/args.repetitions, ci_low=low, ci_high=high))
            for m in (0, 1):
                difference = decisions[:, j, a, 2].astype(float)-decisions[:, j, a, m]
                se = np.std(difference, ddof=1)/np.sqrt(args.repetitions)
                paired.append(dict(tau=tau, target=target, comparator=METHODS[m], full_minus_comparator=float(difference.mean()),
                                   ci_low=float(difference.mean()-1.96*se), ci_high=float(difference.mean()+1.96*se)))
    for name, values in [("comparison", rows), ("paired", paired), ("covariance_geometry", geometry)]:
        pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
    np.savez_compressed(out/"replicates.npz", ranks=ranks)
    (out/"clipping_check.json").write_text(json.dumps(dict(largest_total_report=largest_total_report,
                            checked_population=1e6, initial_S=.99, initial_I=.001, discarded_paths=0), indent=2)+"\n")
    print(pd.DataFrame(rows).query("tau == 28").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100821)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/observation_intervals")
    main(parser.parse_args())

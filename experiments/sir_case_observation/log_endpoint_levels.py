"""Check the log-coordinate illustration at observed stock/report ratios.

Only the initial reconstructed I / preceding weekly report ratio is taken
from each actual window. Keep the same independent NB reports, null mean,
dispersion and transfers as the original controlled example. These are
sensitivity checks of that example, not power estimates for the six data sets.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

import log_endpoint_weighting as example
from audit_data import WINDOWS, ROOT

HERE = Path(__file__).resolve().parent


def observed_levels():
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv",
                      usecols=["iso_code", "date", "new_cases", "population"], parse_dates=["date"])
    rows = []
    for country, start in WINDOWS.items():
        start = pd.Timestamp(start)
        dates = pd.date_range(start+pd.Timedelta(days=1), periods=7)
        sunday = dates[dates.weekday == 6][0]
        saturday = sunday-pd.Timedelta(days=1)
        source = raw[raw.iso_code.eq(country)].set_index("date")
        population = float(source.population.dropna().iloc[0])
        with np.load(ROOT/f"experiments/sir_joint_residuals/results/{country}.npz") as saved:
            states = saved["observed_states"]*(saved["norm_std"]+1e-8)+saved["norm_mean"]
        infected = float(np.exp(states[(saturday-start).days, 1])*population)
        previous = float(source.loc[sunday-pd.Timedelta(days=7), "new_cases"])
        if previous <= 0:
            raise ValueError("A positive previous report is needed for this ratio.")
        rows.append(dict(country=country, saturday=str(saturday.date()),
                         initial_I_count=infected, previous_weekly_report=previous,
                         I_to_previous_report=infected/previous))
    return pd.DataFrame(rows)


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    anchors = observed_levels()
    anchors.to_csv(out/"observed_levels.csv", index=False)
    labels = ["original_example", *anchors.country]
    ratios = np.r_[example.INITIAL_I_COUNT/example.COUNT_MEAN, anchors.I_to_previous_report]
    levels = ratios*example.COUNT_MEAN
    mean_q, variance_q = example.rounded_report_moments()
    tau = 28.
    decay, a = np.exp(-1/tau), np.exp(-7/tau)
    gain = sum(decay**j for j in range(7))
    r, p = 1/example.PHI, 1/(1+example.PHI*example.COUNT_MEAN)
    pilot_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 67]))
    pilot = pilot_rng.negative_binomial(r, p, size=(args.covariance_pilot, 2))
    specifications, geometry = [], []
    for label, ratio, initial in zip(labels, ratios, levels):
        values = example.coordinates(pilot, tau, mean_q, variance_q, initial)
        covariance = np.cov(values, rowvar=False, ddof=1)
        mean_infected = initial*decay**14+gain*(1+a)*mean_q
        jacobian = np.array([[-1/np.sqrt(2*variance_q), -1/np.sqrt(2*variance_q)],
                             [gain*a/mean_infected, gain/mean_infected]])
        tangent = variance_q*jacobian@jacobian.T
        eigen = np.linalg.eigvalsh(tangent)
        if eigen[0] <= 1e-12*eigen[-1]:
            raise AssertionError("A finite-decay tangent direction was dropped in this level comparison.")
        specifications.append(dict(inverse=np.linalg.inv(covariance), log_mean=float(values[:, 1].mean()),
                                   tangent_inverse=np.linalg.pinv(tangent, rcond=1e-12, hermitian=True)))
        remaining = covariance[1, 1]-covariance[0, 1]**2/covariance[0, 0]
        tangent_remaining = tangent[1, 1]-tangent[0, 1]**2/tangent[0, 0]
        geometry.append(dict(level=label, I_to_weekly_mean=float(ratio), initial_I_count=float(initial),
                             log_mean=float(values[:, 1].mean()),
                             full_to_tangent_remaining_variance=float(remaining/tangent_remaining),
                             log_remaining_fraction=float(remaining/covariance[1, 1])))
    pd.DataFrame(geometry).to_csv(out/"geometry.csv", index=False)
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references,
                    covariance_pilot=args.covariance_pilot, batch=args.batch, tau=tau,
                    levels=labels, initial_I_to_report_mean=ratios.tolist(), methods=example.METHODS,
                    targets=example.TARGETS, count_mean=example.COUNT_MEAN, phi=example.PHI,
                    independent_two_week_blocks=example.BLOCKS, transfer_groups_of_seven=example.SHIFT_GROUPS,
                    anchor="Use reconstructed I on the Saturday immediately before the first new Sunday report, divided by the last report already in that history. No future count is used to set a ratio.",
                    design="Change only initial I / report mean in the previous independent-report illustration. All count laws, transfer alternatives, pilot counts and target/reference counts are identical across levels. These are not fitted country-specific report models.",
                    scope="Controlled sensitivity at observed ratios, not real-data power or calibration. The original-example control should exactly reproduce tau=28 of log_endpoint_weighting.py.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    ranks = np.empty((args.repetitions, len(labels), len(example.TARGETS), len(example.METHODS)), dtype=np.float32)
    for start in range(0, args.repetitions, args.batch):
        n = min(args.batch, args.repetitions-start)
        reference = rng.negative_binomial(r, p, size=(n, args.references, example.BLOCKS, 2))
        original = rng.negative_binomial(r, p, size=(n, example.BLOCKS, 2))
        transfer = np.minimum(example.SHIFT_GROUPS, original[..., 0]//7)
        later = original.copy()
        later[..., 0] -= 7*transfer
        later[..., 1] += 7*transfer
        target = np.stack([original, later, later[..., ::-1]], axis=1)
        for j, (initial, specification) in enumerate(zip(levels, specifications)):
            reference_score = example.energy(reference, tau, mean_q, variance_q, specification, initial)
            target_score = example.energy(target, tau, mean_q, variance_q, specification, initial)
            ranks[start:start+n, j] = (1+np.sum(reference_score[:, :, None] >= target_score[:, None], axis=1))/(args.references+1.)
    preserved = None
    old_dir = HERE/"results/log_endpoint_weighting"
    old_settings = json.loads((old_dir/"settings.json").read_text())
    same_settings = all(old_settings[k] == settings[k] for k in ("seed", "repetitions", "references", "covariance_pilot", "batch"))
    if same_settings:
        with np.load(old_dir/"replicates.npz") as old:
            preserved = bool(np.array_equal(ranks[:, 0], old["ranks"][:, 0]))
        if not preserved:
            raise AssertionError("The original level failed to reproduce its earlier paired experiment.")
    decisions = ranks <= .05
    rows, paired = [], []
    for j, label in enumerate(labels):
        for a, target in enumerate(example.TARGETS):
            for m, method in enumerate(example.METHODS):
                count = int(decisions[:, j, a, m].sum())
                low, high = example.wilson_interval(count, args.repetitions)
                rows.append(dict(level=label, I_to_weekly_mean=float(ratios[j]), target=target, method=method,
                                 rejections=count, repetitions=args.repetitions, rate=count/args.repetitions,
                                 ci_low=low, ci_high=high))
            for m in range(1, len(example.METHODS)):
                delta = decisions[:, j, a, m].astype(float)-decisions[:, j, a, 0]
                se = np.std(delta, ddof=1)/np.sqrt(args.repetitions)
                paired.append(dict(level=label, target=target, method=example.METHODS[m],
                                   log_minus_report=float(delta.mean()), ci_low=float(delta.mean()-1.96*se),
                                   ci_high=float(delta.mean()+1.96*se)))
    pd.DataFrame(rows).to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv", index=False)
    np.savez_compressed(out/"replicates.npz", ranks=ranks)
    (out/"checks.json").write_text(json.dumps(dict(original_example_reproduced=preserved,
                                    same_original_settings=same_settings), indent=2)+"\n")
    print(anchors.to_string(index=False))
    print(pd.DataFrame(rows).query("target == 'later_week_transfer'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--covariance-pilot", type=int, default=200_000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100825)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/log_endpoint_levels")
    main(parser.parse_args())

"""Repeat training, fitting and report diagnostics under a specified report law.

The true law is the recent-growth NB model fitted before the earliest existing
window. It supplies a controlled simulation, not a claim that real reports
follow this law. Nine independent training series retain their initial counts
and lengths. Six target histories are fixed at the existing window anchors.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

from weekly_growth import conditional_mean, fit_model, CUTOFF, ROOT, TRAIN, WINDOWS
from weekly_reference import report_features
from tail_comparison import tail_score

sys.path.insert(0, str(ROOT))
from experiments.audit_statistics import wilson_interval

HERE = Path(__file__).resolve().parent
METHODS = ("common_report_scale", "conditional_report_variance")
SCORES = ("absolute_median_distance", "equal_tail")
LAWS = ("fitted_reference", "true_parameter_reference")
TARGETS = ("null", "mean_increase", "variance_increase")
TRAINING = ("known_parameters", "short_training", "original_training_lengths")


def generate_counts(rng, shape, weeks, previous, earlier, fit, *, mean_factor=1., phi_factor=1.):
    last, before_last = np.full(shape, previous, dtype=float), np.full(shape, earlier, dtype=float)
    counts = np.empty((*shape, weeks))
    for j in range(weeks):
        mean = conditional_mean(last, before_last, fit)*mean_factor
        phi = fit["phi"]*phi_factor
        generated = rng.negative_binomial(1/phi, 1/(1+phi*mean))
        counts[..., j] = generated
        before_last, last = last, generated
    return counts


def generate_training(rng, specifications, fit, short):
    counts, previous, earlier = [], [], []
    for specification in specifications:
        length = int(np.ceil(specification["weeks"]/4)) if short else specification["weeks"]
        sampled = generate_counts(rng, (), length, specification["previous"], specification["earlier"], fit)
        counts.extend(sampled)
        previous.extend(np.r_[specification["previous"], sampled[:-1]])
        earlier.extend(np.r_[specification["earlier"], specification["previous"], sampled[:-2]])
    frame = pd.DataFrame(dict(cases=counts, previous_cases=previous, two_weeks_ago=earlier))
    frame["previous_growth"] = np.log((frame.previous_cases+1)/(frame.two_weeks_ago+1))
    return frame


def feature_matrices(counts, previous, earlier, fit, quantile_uniforms=None):
    preceding = np.concatenate([np.full((len(counts), 1), previous), counts[:, :-1]], axis=1)
    twice_preceding = np.concatenate([np.full((len(counts), 1), earlier),
                                     np.full((len(counts), 1), previous), counts[:, :-2]], axis=1)
    mean = conditional_mean(preceding, twice_preceding, fit)
    variance = mean+fit["phi"]*mean**2
    residual = counts-mean
    # A common positive unit for all weeks does not change reference ranks.
    common_unit = np.sqrt(variance[0, 0])
    common = residual/common_unit
    standardized = residual/np.sqrt(variance)
    residuals = [common, standardized]
    if quantile_uniforms is not None:
        from quantile_residuals import randomized_quantiles
        residuals.append(randomized_quantiles(counts, mean, fit["phi"], quantile_uniforms))
    return [np.column_stack(list(report_features(z).values())) for z in residuals]


def score_values(pilot, values, score):
    if score == "equal_tail":
        return np.column_stack([tail_score(values[:, j], pilot[:, j]) for j in range(pilot.shape[1])]).max(axis=1)
    scale = np.std(pilot, axis=0, ddof=1)
    if np.any(scale <= 1e-12):
        raise ValueError("Degenerate pilot feature: the diagnostic is undefined for this simulation.")
    return (abs(values-np.median(pilot, axis=0))/scale).max(axis=1)


def main(args):
    include_quantiles = getattr(args, "include_quantiles", False)
    methods = METHODS+(("randomized_quantile",) if include_quantiles else ())
    out = args.out_dir or HERE/("results/repeated_fit_quantiles" if include_quantiles else "results/repeated_fit")
    out.mkdir(parents=True, exist_ok=True)
    saved = HERE/"results/weekly_growth"
    true_fit = json.loads((saved/"fits.json").read_text())["before_first_window"]["recent_growth"]
    table = pd.read_csv(saved/"training_predictors.csv", parse_dates=["date"])
    table = table[table.date < CUTOFF]
    specifications = []
    for country in TRAIN:
        rows = table[table.country.eq(country)].sort_values("date")
        first = rows.iloc[0]
        specifications.append(dict(country=country, weeks=len(rows), previous=float(first.previous_cases),
                                   earlier=float(first.two_weeks_ago)))
    target_specs = []
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=["iso_code", "date", "new_cases"], parse_dates=["date"])
    for country, start in WINDOWS.items():
        dates = pd.date_range(pd.Timestamp(start)+pd.Timedelta(days=1), periods=60)
        dates = dates[dates.weekday == 6]
        source = raw[raw.iso_code.eq(country)].set_index("date").new_cases
        target_specs.append(dict(country=country, weeks=len(dates),
                                 previous=float(source.at[dates[0]-pd.Timedelta(days=7)]),
                                 earlier=float(source.at[dates[0]-pd.Timedelta(days=14)])))
    settings = dict(seed=args.seed, repetitions=args.repetitions, pilot=args.pilot, references=args.references,
                    true_coefficients={key: true_fit[key] for key in ("amplitude", "growth_coefficient", "phi")},
                    training_specs=specifications, target_specs=target_specs, training_settings=TRAINING,
                    original_training_reports=sum(x["weeks"] for x in specifications),
                    short_training_reports=sum(int(np.ceil(x["weeks"]/4)) for x in specifications),
                    methods=methods, scores=SCORES, reference_laws=LAWS, targets=TARGETS,
                    include_quantiles=include_quantiles,
                    quantile_randomization="When included, use a separate SeedSequence [seed, repetition, training_index, country_index, 203] for all auxiliary uniforms; the original case-generation stream is unchanged.",
                    alternatives="Mean multiplied by 1.2 throughout the target window, or dispersion phi multiplied by 1.5625 with conditional means unchanged.",
                    fitting="Fit amplitude, previous-growth coefficient and dispersion afresh on nine independently simulated training series in every repetition. No training observations are discarded.",
                    fixed_histories="Initial pairs of report counts and trajectory lengths are retained; all future training and target reports are resimulated recursively.",
                    oracle_comparison="True-parameter references use the same fitted scoring rule and the same fitted-law pilot. This establishes a common-level sensitivity comparison, not a feasible calibration method.",
                    scope="A controlled repeated-fit experiment under one specified report law; no empirical null truth, neural-SIR refit, or conditional fitted calibration theorem is claimed.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    shape = (args.repetitions, len(TRAINING), len(target_specs), len(TARGETS), len(LAWS), len(methods), len(SCORES))
    ranks = np.empty(shape, dtype=np.float32)
    fitted_parameters = np.empty((args.repetitions, len(TRAINING), 3))
    fit_gradients = np.empty((args.repetitions, len(TRAINING)))
    began = time.monotonic()
    for repeat in range(args.repetitions):
        for t, training in enumerate(TRAINING):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, repeat, t]))
            if training == "known_parameters":
                fitted = true_fit
            else:
                generated = generate_training(rng, specifications, true_fit, training == "short_training")
                try:
                    fitted = fit_model(generated, "recent_growth")
                except Exception:
                    print(f"Fit failed at repeat={repeat}, training={training}; reproduce with the saved seed.", flush=True)
                    raise
            fitted_parameters[repeat, t] = [fitted[key] for key in ("amplitude", "growth_coefficient", "phi")]
            fit_gradients[repeat, t] = fitted["gradient_max_abs"]/fitted["training_reports"]
            for c, specification in enumerate(target_specs):
                previous, earlier, weeks = specification["previous"], specification["earlier"], specification["weeks"]
                pilot_counts = generate_counts(rng, (args.pilot,), weeks, previous, earlier, fitted)
                target_counts = np.concatenate([generate_counts(rng, (1,), weeks, previous, earlier, true_fit,
                                                                mean_factor=1.2 if target == "mean_increase" else 1.,
                                                                phi_factor=1.5625 if target == "variance_increase" else 1.)
                                                for target in TARGETS], axis=0)
                auxiliary = np.random.default_rng(np.random.SeedSequence([args.seed, repeat, t, c, 203])) if include_quantiles else None
                pilot_uniforms = auxiliary.random(pilot_counts.shape) if include_quantiles else None
                pilot_features = feature_matrices(pilot_counts, previous, earlier, fitted, pilot_uniforms)
                reference_counts = [generate_counts(rng, (args.references,), weeks, previous, earlier, generating_fit)
                                    for generating_fit in (fitted, true_fit)]
                all_counts = np.concatenate([target_counts, *reference_counts])
                all_uniforms = auxiliary.random(all_counts.shape) if include_quantiles else None
                all_features = feature_matrices(all_counts, previous, earlier, fitted, all_uniforms)
                for method in range(len(methods)):
                    for s, score in enumerate(SCORES):
                        all_scores = score_values(pilot_features[method], all_features[method], score)
                        target_scores = all_scores[:len(TARGETS)]
                        for law_index in range(len(LAWS)):
                            start = len(TARGETS)+law_index*args.references
                            reference_scores = all_scores[start:start+args.references]
                            ranks[repeat, t, c, :, law_index, method, s] = (
                                1+np.sum(reference_scores[:, None] >= target_scores, axis=0))/(args.references+1.)
        if (repeat+1) % args.progress_every == 0 or repeat+1 == args.repetitions:
            print(json.dumps(dict(repetitions=repeat+1, total=args.repetitions,
                                  elapsed_seconds=round(time.monotonic()-began, 1))), flush=True)
    decisions = ranks <= .05
    rows, differences = [], []
    for t, training in enumerate(TRAINING):
        for c, specification in enumerate(target_specs):
            for a, target in enumerate(TARGETS):
                for l, law in enumerate(LAWS):
                    for m, method in enumerate(methods):
                        for s, score in enumerate(SCORES):
                            selected = decisions[:, t, c, a, l, m, s]
                            low, high = wilson_interval(int(selected.sum()), args.repetitions)
                            rows.append(dict(training=training, country=specification["country"], target=target,
                                             reference_law=law, method=method, score=score,
                                             repetitions=args.repetitions, rejections=int(selected.sum()),
                                             rate=float(selected.mean()), ci_low=low, ci_high=high))
                    for s, score in enumerate(SCORES):
                        difference = decisions[:, t, c, a, l, 1, s].astype(float)-decisions[:, t, c, a, l, 0, s]
                        se = np.std(difference, ddof=1)/np.sqrt(args.repetitions)
                        differences.append(dict(training=training, country=specification["country"], target=target,
                                                reference_law=law, score=score, standardized_minus_common=float(difference.mean()),
                                                ci_low=float(difference.mean()-1.96*se), ci_high=float(difference.mean()+1.96*se)))
                        if include_quantiles:
                            difference = decisions[:, t, c, a, l, 2, s].astype(float)-decisions[:, t, c, a, l, 1, s]
                            se = np.std(difference, ddof=1)/np.sqrt(args.repetitions)
                            differences.append(dict(training=training, country=specification["country"], target=target,
                                                    reference_law=law, score=score, quantile_minus_standardized=float(difference.mean()),
                                                    ci_low=float(difference.mean()-1.96*se), ci_high=float(difference.mean()+1.96*se)))
    pd.DataFrame(rows).to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(differences).to_csv(out/"paired.csv", index=False)
    np.savez_compressed(out/"replicates.npz", ranks=ranks, fitted_parameters=fitted_parameters,
                        average_fit_gradient_max=fit_gradients)
    print(pd.DataFrame(rows).query("target == 'null' and score == 'equal_tail' and method == 'conditional_report_variance'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--pilot", type=int, default=2500)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--seed", type=int, default=2026100811)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--include-quantiles", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    main(parser.parse_args())

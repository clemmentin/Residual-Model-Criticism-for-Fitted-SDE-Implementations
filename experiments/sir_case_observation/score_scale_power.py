r"""Screen four fixed feature transformations on complete report paths.

Run from the repository root with the existing environment:
    .\.venv\Scripts\python.exe -B experiments/sir_case_observation/score_scale_power.py

Defaults: all six histories, 20 independent groups, 499 references and 50
targets per group, seed 2026101001. The network, report fit, five features,
tail directions and original 2500-path feature pilots stay fixed. Mean
energy is retained as a separate upper-tail benchmark. This is a small
screen conditional on the fixed fits and pilots, not repeated-fit validation.

The new output directory contains settings.json, rates.csv, paired.csv,
group_rates.csv, checks.csv, pilot_scales.csv, and NPZ files containing all
five raw features and scores. The original experiment files are not changed.
An existing output containing settings or arrays is not overwritten; choose
a different --out-dir for another run. No new dependencies are required.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FEATURES = ("residual_mean", "residual_max_abs_cum", "energy_mean",
            "energy_max_abs_cum", "energy_lag1")
UPPER_COLUMNS = (1, 3)
STATISTICS = ("mean_energy", "CE_SD", "CE_IQR", "CE_MAD", "CE_empirical_tail")
DEFAULT_COUNTRIES = ("CZE", "GRC", "MDA", "FIN", "NOR", "SWE")


def feature_matrix(values):
    return np.column_stack([values[name] for name in FEATURES])


def pilot_scales(pilot):
    """Use one median centre and three positive, unnormalised scales."""
    center = np.median(pilot, axis=0)
    scales = np.stack((np.std(pilot, axis=0, ddof=1),
                       np.quantile(pilot, .75, axis=0)-np.quantile(pilot, .25, axis=0),
                       np.median(abs(pilot-center), axis=0)))
    if not np.all(np.isfinite(scales)) or np.any(scales <= 1e-12):
        raise ValueError("A fixed feature pilot has a nonfinite or degenerate SD, IQR or MAD.")
    return center, scales


def score_features(matrix, pilot, tail_score):
    """Only the feature transformation changes; final calibration is separate."""
    center, scales = pilot_scales(pilot)
    deviation = matrix-center
    departures = abs(deviation)
    departures[:, UPPER_COLUMNS] = np.maximum(deviation[:, UPPER_COLUMNS], 0.)
    distance_maxima = (departures[:, None, :]/scales[None, :, :]).max(axis=2)
    tails = np.column_stack([tail_score(matrix[:, j], pilot[:, j], upper=j in UPPER_COLUMNS)
                             for j in range(len(FEATURES))])
    return np.column_stack((matrix[:, 2], distance_maxima, tails.max(axis=1)))


def rank_scores(reference, target):
    """Plus-one upper ranks, with ties treated as exceedances, within groups."""
    return (1+np.sum(reference[:, :, None] >= target[:, None], axis=1))/(reference.shape[1]+1.)


def main(args):
    # Load the existing scientific implementation only when simulations run.
    # Its complete-path simulator is nested inside main, so the short generation
    # loop below follows that implementation while reusing its model and helpers.
    import neural_path_power as old

    if args.groups < 2 or min(args.references, args.targets_per_group, args.batch) < 1:
        raise ValueError("Use at least two groups and positive reference, target and batch sizes.")
    if len(set(args.countries)) != len(args.countries) or any(c not in old.joint.WINDOWS for c in args.countries):
        raise ValueError("Countries must be distinct histories from the original experiment.")
    if tuple(old.features(np.zeros((1, 9)))) != FEATURES or tuple(FEATURES[j] for j in UPPER_COLUMNS) != old.UPPER:
        raise ValueError("The original feature definitions or tail directions have changed.")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out/"settings.json").exists() or any(out.glob("*.npz")):
        raise FileExistsError(f"Existing results in {out}; choose a new --out-dir.")

    report_fit = json.loads((HERE/"results/neural_report_noise_4096/fits.json").read_text())["observation_fit_before_first_window"]
    amplitude, phi = report_fit["amplitude"], report_fit["phi"]
    methods, targets = old.METHODS, old.TARGETS
    labels = [f"{method}_floor_{floor:g}" for method, floor in methods]
    settings = dict(
        seed=args.seed, random_stream="Original country seed derivation with purpose 'path-power-'+law; the new base seed gives independent streams from the earlier experiment.",
        countries=args.countries, windows={c: old.joint.WINDOWS[c] for c in args.countries},
        reference_groups=args.groups, references_per_group=args.references,
        targets_per_group=args.targets_per_group, independent_target_paths=args.groups*args.targets_per_group,
        batch=args.batch, methods=labels, primary_method="tangent_floor_1",
        features=FEATURES, upper_tail_features=[FEATURES[j] for j in UPPER_COLUMNS],
        statistics=STATISTICS, candidate_statistics=STATISTICS[1:], targets=targets,
        report_amplitude=amplitude, report_phi=phi,
        model=str(old.joint.MODEL.relative_to(ROOT)),
        pilot="For each country and weighting rule, use only even paths from the original 5000-path neural_report_paths NB_early_observation_fit arrays. These 2500 paths fix all four transformations.",
        transformations="SD, IQR and MAD use the same pilot median centre. Scales are sample SD (ddof=1), Q(.75)-Q(.25) with NumPy linear interpolation, and median absolute deviation from the median. No consistency constants: a common positive constant across features does not change maximum-score ranks. Empirical tails reuse the original plus-one tail_score, including its two-sided rule and weak inequalities.",
        comparisons="All scores, scales and floors share the same generated reports. Each group has a separate reference bank and target paths. All six histories and the original null and four alternatives are retained; no country-specific score selection.",
        generation="Original seven-day neural SIR forecast -> NB report -> seven-day smoothing -> raw-state reconstruction -> next forecast. Every path is scored using the original fitted centre and scale at its own reconstructed history.",
        alternatives="Multiply latent sigma by 1.25 with its Ito correction; add .001 or .005 to beta in both drift equations; or multiply reporting phi by 1.5625. Removal rate and report amplitude stay fixed.",
        intervals="Pointwise approximate group-t intervals and paired group differences, conditional on the fixed pilots. Reuse the original nonzero bounded-event interval when empirical group variance is zero. Twenty groups are a screening sample; there is no simultaneous adjustment.",
        saved_arrays="Each country/law file: features[path, method, feature], scores[path, method, statistic]. Pilot files: features[pilot_path, method, feature]. Rank files: ranks[target_law, group, target_path, method, statistic]. All axis orders are recorded here.",
        scope="Exploratory comparison of four fixed feature transformations under fixed generating coefficients. No repeated neural or report fitting; no change to manuscript scores or conclusions. Mean energy is an upper-tail benchmark, not another five-feature candidate.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")

    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv",
                      usecols=list(dict.fromkeys(old.joint.holdout.RAW_COLUMNS+["new_cases"])), parse_dates=["date"])
    cfg, first_data = old.joint.make_data(raw, args.countries[0])
    old.joint.native.COMMON_MODEL_PATH = old.joint.MODEL
    old.jax.config.update("jax_enable_x64", False)
    network = old.joint.native._load_common_original9_model(cfg, first_data)
    old.jax.config.update("jax_enable_x64", True)
    original = old.joint.native._make_context(network, first_data, cfg)
    lookback, substeps = original["raw_lookback"], original["n_substeps"]
    location, scale = np.asarray(first_data.norm_mean), np.asarray(first_data.norm_std)+1e-8
    weekday = old.jnp.asarray(6, dtype=old.jnp.int32)

    def flux(context, history, noise, population):
        future, clips = context["simulate_one"](history, noise, weekday)
        return population*old.jnp.maximum((history[-1, 0]-future[-1, 0])*network.norm_std[0], 0.), clips

    @old.eqx.filter_jit
    def step(histories, noise, population, beta_increment, sigma_multiplier):
        changed = old.TargetModel(network, beta_increment, sigma_multiplier)
        generating = old.joint.native._make_context(changed, first_data, cfg)

        def one(history, inputs):
            def original_flux(innovations):
                return flux(original, history, innovations, population)
            (center, _), derivative = old.jax.value_and_grad(original_flux, has_aux=True)(old.jnp.zeros_like(inputs))
            rate, clips = flux(generating, history, inputs, population)
            return center, old.jnp.sum(derivative**2), rate, clips
        return old.jax.vmap(one)(histories, noise)

    rows, paired, checks, group_rows, scale_rows = [], [], [], [], []
    predictions = pd.read_csv(HERE/"results/neural_weekly_forecast/predictions.csv", parse_dates=["report_date", "anchor"])
    for country_index, country in enumerate(args.countries):
        began_country = time.monotonic()
        _, data = (cfg, first_data) if country_index == 0 else old.joint.make_data(raw, country)
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        population = float(source.population.dropna().iloc[0])
        forecast_rows = predictions[predictions.country.eq(country)].sort_values("report_date")
        anchor, weeks = forecast_rows.anchor.iloc[0], len(forecast_rows)
        position = data.val_features_df.index.get_loc(anchor)
        initial_history = data.val_features_df.iloc[position-lookback+1:position+1].to_numpy()
        decoded = initial_history[-1]*scale+location
        initial_raw = np.array([decoded[0], np.exp(decoded[1])])
        initial_report = float(source.at[anchor, "new_cases"])
        pilots = []
        with np.load(HERE/f"results/neural_report_paths/{country}_NB_early_observation_fit.npz") as application:
            if len(application["reference_counts"]) != 5000:
                raise ValueError(f"{country}: expected the original 5000-path application sample.")
            for m, (method, floor) in enumerate(methods):
                z, _ = old.standardized(application["reference_counts"][::2], application["reference_latent_centers"][::2],
                                        application["reference_tangent_variances"][::2], amplitude, phi, method, floor)
                pilot = feature_matrix(old.features(z))
                pilots.append(pilot)
                center, scales = pilot_scales(pilot)
                for j, name in enumerate(FEATURES):
                    scale_rows.append(dict(country=country, method=labels[m], feature=name, median=float(center[j]),
                                           SD=float(scales[0, j]), IQR=float(scales[1, j]), MAD=float(scales[2, j])))
        np.savez_compressed(out/f"{country}_pilot.npz", features=np.stack(pilots, axis=1))

        def simulate(law, paths):
            began = time.monotonic()
            beta = .001 if law == "beta_plus_0.001" else .005 if law == "beta_plus_0.005" else 0.
            sigma = 1.25 if law == "sigma_times_1.25" else 1.
            observation_phi = phi*(1.5625 if law == "report_phi_times_1.5625" else 1.)
            rng = np.random.default_rng(old.joint.native._country_seed(args.seed, country, "path-power-"+law))
            counts = np.empty((paths, weeks))
            centers, variances = np.empty_like(counts), np.empty_like(counts)
            clipped_latent, clipped_proxy = 0, 0
            for start in range(0, paths, args.batch):
                n = min(args.batch, paths-start)
                history = np.repeat(initial_history[None], args.batch, axis=0)
                raw_state = np.repeat(initial_raw[None], args.batch, axis=0)
                previous = np.full(args.batch, initial_report)
                for j in range(weeks):
                    # Keep fixed-size batches and the original Gaussian/NB draw order.
                    noise = old.jnp.asarray(rng.standard_normal((args.batch, 7, substeps)))
                    center, variance, intensity, clips = [np.asarray(x) for x in step(old.jnp.asarray(history), noise,
                        old.jnp.asarray(population), old.jnp.asarray(beta), old.jnp.asarray(sigma))]
                    generated = rng.negative_binomial(1/observation_phi, 1/(1+observation_phi*amplitude*intensity))
                    counts[start:start+n, j] = generated[:n]
                    centers[start:start+n, j] = center[:n]
                    variances[start:start+n, j] = variance[:n]
                    clipped_latent += int(np.sum(clips[:n] > 0))
                    history, raw_state, _ = old.advance(history, raw_state, previous, generated, population, location, scale)
                    clipped_proxy += int(np.sum(np.any(raw_state[:n] != np.clip(raw_state[:n], [1e-6, 1e-8], [1-1e-6, 1-1e-8]), axis=1)))
                    previous = generated
                if (start+n) % 8192 == 0 or start+n == paths:
                    print(f"{country} {law}: {start+n}/{paths} complete paths, {time.monotonic()-began:.1f}s", flush=True)
            path_features, scores = [], []
            for m, (method, floor) in enumerate(methods):
                z, active_floor = old.standardized(counts, centers, variances, amplitude, phi, method, floor)
                matrix = feature_matrix(old.features(z))
                path_features.append(matrix)
                scores.append(score_features(matrix, pilots[m], old.tail_score))
                checks.append(dict(country=country, law=law, method=labels[m], paths=paths,
                                   reports_using_floor_fraction=float(active_floor.mean()),
                                   paths_using_floor_fraction=float(np.mean(np.any(active_floor, axis=1))),
                                   latent_forecasts_with_clipping=clipped_latent,
                                   reconstructed_sundays_with_clipping=clipped_proxy,
                                   elapsed_seconds=time.monotonic()-began))
            scores = np.stack(scores, axis=1)
            np.savez_compressed(out/f"{country}_{law}.npz", features=np.stack(path_features, axis=1), scores=scores)
            return scores

        reference = simulate("reference", args.groups*args.references).reshape(args.groups, args.references, len(methods), len(STATISTICS))
        country_ranks = []
        for target in targets:
            target_scores = simulate(target, args.groups*args.targets_per_group).reshape(args.groups, args.targets_per_group, len(methods), len(STATISTICS))
            ranks = rank_scores(reference, target_scores)
            country_ranks.append(ranks)
            group_rates = (ranks <= .05).mean(axis=1)
            for m, method in enumerate(labels):
                for s, statistic in enumerate(STATISTICS):
                    rows.append(dict(country=country, target=target, method=method, statistic=statistic,
                                     reference_groups=args.groups, targets=args.groups*args.targets_per_group,
                                     rejections=int(np.sum(ranks[:, :, m, s] <= .05)),
                                     **old.group_interval(group_rates[:, m, s], probability=True)))
                    for g, rate in enumerate(group_rates[:, m, s]):
                        group_rows.append(dict(country=country, target=target, method=method, statistic=statistic, group=g, rate=float(rate)))
                # Three fixed paired comparisons: IQR, MAD and empirical tails versus SD.
                for first in (2, 3, 4):
                    second = 1
                    result = old.group_interval(group_rates[:, m, first]-group_rates[:, m, second])
                    paired.append(dict(country=country, target=target, method=method,
                                       first_statistic=STATISTICS[first], second_statistic=STATISTICS[second],
                                       difference=result.pop("rate"), **result))
            print(f"{country} {target}: scoring completed", flush=True)
        np.savez_compressed(out/f"{country}_ranks.npz", ranks=np.stack(country_ranks, axis=0))
        for name, values in (("rates", rows), ("paired", paired), ("checks", checks),
                             ("group_rates", group_rows), ("pilot_scales", scale_rows)):
            pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
        print(f"{country}: all score comparisons finished in {time.monotonic()-began_country:.1f}s", flush=True)
    print(pd.DataFrame(rows).query("method == 'tangent_floor_1'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", default=list(DEFAULT_COUNTRIES))
    parser.add_argument("--groups", type=int, default=20)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--targets-per-group", type=int, default=50)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026101001)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/score_scale_power_20261010")
    main(parser.parse_args())

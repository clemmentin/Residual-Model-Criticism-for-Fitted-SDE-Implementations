"""Known-law power of complete weekly-report residual diagnostics.

Use independent groups of reference paths so Monte Carlo intervals include
finite-reference variability. Reuse the earlier independent application pilot
only for feature transformations. The network and report coefficients are
fixed throughout; this is not an experiment over repeated model fitting.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import t as student_t, beta as beta_distribution

from neural_report_paths import (joint, jax, jnp, eqx, advance, standardized, features, UPPER)
from neural_conditional_weights import TargetModel
from tail_comparison import tail_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = (("report_only", 1.), ("tangent", 1.), ("report_only", 100.), ("tangent", 100.))
STATISTICS = ("mean_energy", "CE_median_distance", "CE_equal_tail")
TARGETS = ("null", "sigma_times_1.25", "beta_plus_0.001", "beta_plus_0.005", "report_phi_times_1.5625")


def score(values, pilot):
    names = list(values)
    matrix = np.column_stack([values[key] for key in names])
    piloted = np.column_stack([pilot[key] for key in names])
    center, scale = np.median(piloted, axis=0), np.std(piloted, axis=0, ddof=1)
    if np.any(scale <= 1e-12):
        raise ValueError("A fixed feature pilot has a degenerate scale.")
    absolute = abs(matrix-center)/scale
    tails = []
    for j, name in enumerate(names):
        if name in UPPER:
            absolute[:, j] = np.maximum((matrix[:, j]-center[j])/scale[j], 0.)
        tails.append(tail_score(matrix[:, j], piloted[:, j], upper=name in UPPER))
    return np.column_stack([values["energy_mean"], absolute.max(axis=1), np.column_stack(tails).max(axis=1)])


def group_interval(values, probability=False):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    se = float(values.std(ddof=1)/np.sqrt(len(values)))
    if se == 0.:
        # Observing identical group means does not establish zero uncertainty.
        # Condition on the first value, then bound the chance of departing
        # from that value using the other independent groups. This also
        # covers an interior constant selected by the observed sample.
        upper = float(beta_distribution.ppf(.95, 1, len(values)-1))
        width = upper if probability else (1+abs(mean))*upper
        low, high = mean-width, mean+width
        kind = "bounded_event_limit_conditional_on_first_group_value"
    else:
        width = float(student_t.ppf(.975, len(values)-1))*se
        low, high = mean-width, mean+width
        kind = "paired_group_t_approximation"
    if probability:
        low, high = max(0., low), min(1., high)
    else:
        low, high = max(-1., low), min(1., high)
    return dict(rate=mean, ci_low=low, ci_high=high, group_standard_error=se, interval=kind)


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    report_fit = json.loads((HERE/"results/neural_report_noise_4096/fits.json").read_text())["observation_fit_before_first_window"]
    amplitude, phi = report_fit["amplitude"], report_fit["phi"]
    labels = [f"{method}_floor_{floor:g}" for method, floor in METHODS]
    settings = dict(seed=args.seed, countries=args.countries, windows={c: joint.WINDOWS[c] for c in args.countries},
                    reference_groups=args.groups, references_per_group=args.references,
                    targets_per_group=args.targets_per_group, independent_target_paths=args.groups*args.targets_per_group,
                    batch=args.batch, methods=labels, statistics=STATISTICS, targets=TARGETS,
                    report_amplitude=amplitude, report_phi=phi,
                    pilot="For each country and weighting rule, use only even paths from the 5000-path independent neural_report_paths NB_early_observation_fit run to fix feature transformations. All power references and targets are fresh direct simulations.",
                    comparisons="Each group has its own independent reference bank and target paths. Methods and statistics share the same reports within each group. Targets within a group share its reference threshold, so uncertainty is calculated from independent group means, not from every target as if thresholds were independent.",
                    generation="The complete seven-day SIR forecast -> NB report -> seven-day smoothing -> raw-state reconstruction -> next forecast procedure. Score every path at its own visited reconstructed histories using the original fitted dynamics and reporting variance.",
                    alternatives="Multiply latent sigma by 1.25 with its Ito correction; add .001 or .005 to beta in both drift equations; or multiply reporting phi by 1.5625. Keep removal rate and observation amplitude fixed.",
                    beta_choices="The smaller beta increment is added before inspecting complete-path power because .005 already produced large mean changes in the preceding single-report experiment. Keep both increments in the results.",
                    intervals="Approximate 95% group-t intervals conditional on the fixed independent feature pilot. For zero empirical group variance, keep a conservative bounded-event uncertainty interval instead of a zero-width interval.",
                    scope="Power and null rejection under fixed generating coefficients. No repeated neural or observation-layer fitting; not measured power for the actual six data sets. Mean-energy and five-feature global statistics are reported separately.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv",
                      usecols=list(dict.fromkeys(joint.holdout.RAW_COLUMNS+["new_cases"])), parse_dates=["date"])
    cfg, first_data = joint.make_data(raw, args.countries[0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    network = joint.native._load_common_original9_model(cfg, first_data)
    jax.config.update("jax_enable_x64", True)
    original = joint.native._make_context(network, first_data, cfg)
    lookback, substeps = original["raw_lookback"], original["n_substeps"]
    location, scale = np.asarray(first_data.norm_mean), np.asarray(first_data.norm_std)+1e-8
    weekday = jnp.asarray(6, dtype=jnp.int32)

    def flux(context, history, noise, population):
        future, clips = context["simulate_one"](history, noise, weekday)
        return population*jnp.maximum((history[-1, 0]-future[-1, 0])*network.norm_std[0], 0.), clips

    @eqx.filter_jit
    def step(histories, noise, population, beta_increment, sigma_multiplier):
        changed = TargetModel(network, beta_increment, sigma_multiplier)
        generating = joint.native._make_context(changed, first_data, cfg)
        def one(history, inputs):
            def original_flux(innovations):
                return flux(original, history, innovations, population)
            (center, _), derivative = jax.value_and_grad(original_flux, has_aux=True)(jnp.zeros_like(inputs))
            rate, clips = flux(generating, history, inputs, population)
            return center, jnp.sum(derivative**2), rate, clips
        return jax.vmap(one)(histories, noise)

    rows, paired, checks, group_rows = [], [], [], []
    observed_predictions = pd.read_csv(HERE/"results/neural_weekly_forecast/predictions.csv", parse_dates=["report_date", "anchor"])
    for country_index, country in enumerate(args.countries):
        began_country = time.monotonic()
        _, data = (cfg, first_data) if country_index == 0 else joint.make_data(raw, country)
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        population = float(source.population.dropna().iloc[0])
        forecast_rows = observed_predictions[observed_predictions.country.eq(country)].sort_values("report_date")
        anchor, weeks = forecast_rows.anchor.iloc[0], len(forecast_rows)
        position = data.val_features_df.index.get_loc(anchor)
        initial_history = data.val_features_df.iloc[position-lookback+1:position+1].to_numpy()
        decoded = initial_history[-1]*scale+location
        initial_raw = np.array([decoded[0], np.exp(decoded[1])])
        initial_report = float(source.at[anchor, "new_cases"])
        with np.load(HERE/f"results/neural_report_paths/{country}_NB_early_observation_fit.npz") as application:
            pilots = []
            for method, floor in METHODS:
                pilot_z, _ = standardized(application["reference_counts"][::2], application["reference_latent_centers"][::2],
                                           application["reference_tangent_variances"][::2], amplitude, phi, method, floor)
                pilots.append(features(pilot_z))

        def simulate(law, paths):
            began = time.monotonic()
            beta = .001 if law == "beta_plus_0.001" else .005 if law == "beta_plus_0.005" else 0.
            sigma = 1.25 if law == "sigma_times_1.25" else 1.
            observation_phi = phi*(1.5625 if law == "report_phi_times_1.5625" else 1.)
            rng = np.random.default_rng(joint.native._country_seed(args.seed, country, "path-power-"+law))
            all_counts = np.empty((paths, weeks))
            all_centers, all_variances = np.empty_like(all_counts), np.empty_like(all_counts)
            clipped_latent, clipped_proxy = 0, 0
            for start in range(0, paths, args.batch):
                n = min(args.batch, paths-start)
                history = np.repeat(initial_history[None], args.batch, axis=0)
                raw_state = np.repeat(initial_raw[None], args.batch, axis=0)
                previous = np.full(args.batch, initial_report)
                for j in range(weeks):
                    noise = jnp.asarray(rng.standard_normal((args.batch, 7, substeps)))
                    centers, variances, intensity, clips = [np.asarray(x) for x in step(jnp.asarray(history), noise,
                        jnp.asarray(population), jnp.asarray(beta), jnp.asarray(sigma))]
                    generated = rng.negative_binomial(1/observation_phi, 1/(1+observation_phi*amplitude*intensity))
                    all_counts[start:start+n, j] = generated[:n]
                    all_centers[start:start+n, j] = centers[:n]
                    all_variances[start:start+n, j] = variances[:n]
                    clipped_latent += int(np.sum(clips[:n] > 0))
                    history, raw_state, _ = advance(history, raw_state, previous, generated, population, location, scale)
                    clipped_proxy += int(np.sum(np.any(raw_state[:n] != np.clip(raw_state[:n], [1e-6, 1e-8], [1-1e-6, 1-1e-8]), axis=1)))
                    previous = generated
                if (start+n) % 8192 == 0 or start+n == paths:
                    print(f"{country} {law}: {start+n}/{paths} complete paths, {time.monotonic()-began:.1f}s", flush=True)
            scores = []
            for m, (method, floor) in enumerate(METHODS):
                z, active_floor = standardized(all_counts, all_centers, all_variances, amplitude, phi, method, floor)
                scores.append(score(features(z), pilots[m]))
                checks.append(dict(country=country, law=law, method=labels[m], paths=paths,
                                   reports_using_floor_fraction=float(active_floor.mean()),
                                   paths_using_floor_fraction=float(np.mean(np.any(active_floor, axis=1))),
                                   latent_forecasts_with_clipping=clipped_latent,
                                   reconstructed_sundays_with_clipping=clipped_proxy))
            scores = np.stack(scores, axis=1)
            np.savez_compressed(out/f"{country}_{law}.npz", scores=scores)
            return scores

        reference = simulate("reference", args.groups*args.references).reshape(args.groups, args.references, len(METHODS), len(STATISTICS))
        country_ranks = []
        for target in TARGETS:
            target_scores = simulate(target, args.groups*args.targets_per_group).reshape(args.groups, args.targets_per_group, len(METHODS), len(STATISTICS))
            ranks = (1+np.sum(reference[:, :, None] >= target_scores[:, None], axis=1))/(args.references+1.)
            country_ranks.append(ranks)
            decisions = ranks <= .05
            group_rates = decisions.mean(axis=1)
            for m, method in enumerate(labels):
                for s, statistic in enumerate(STATISTICS):
                    rows.append(dict(country=country, target=target, method=method, statistic=statistic,
                                     reference_groups=args.groups, targets=args.groups*args.targets_per_group,
                                     **group_interval(group_rates[:, m, s], probability=True)))
                    for g, rate in enumerate(group_rates[:, m, s]):
                        group_rows.append(dict(country=country, target=target, method=method, statistic=statistic, group=g, rate=float(rate)))
            for first, second in ((1, 0), (3, 2), (3, 1)):
                for s, statistic in enumerate(STATISTICS):
                    interval = group_interval(group_rates[:, first, s]-group_rates[:, second, s])
                    paired.append(dict(country=country, target=target, first_method=labels[first], second_method=labels[second],
                                       statistic=statistic, difference=interval.pop("rate"), **interval))
            print(f"{country} {target}: scoring completed", flush=True)
        np.savez_compressed(out/f"{country}_ranks.npz", ranks=np.stack(country_ranks, axis=0))
        for name, values in (("comparison", rows), ("paired", paired), ("checks", checks), ("group_rates", group_rows)):
            pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
        print(f"{country}: all complete-path comparisons finished in {time.monotonic()-began_country:.1f}s", flush=True)
    primary = pd.DataFrame(rows)
    print(primary[primary.method.isin(labels[:2])&primary.statistic.eq("CE_equal_tail")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", default=list(joint.WINDOWS))
    parser.add_argument("--groups", type=int, default=100)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--targets-per-group", type=int, default=50)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026100841)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/neural_path_power")
    main(parser.parse_args())

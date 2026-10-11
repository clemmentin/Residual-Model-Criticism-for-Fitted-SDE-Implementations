r"""Compare two residual rules on the same complete report paths.

Run with the existing environment, from the repository root:
    .\.venv\Scripts\python.exe -B experiments/sir_case_observation/conditional_moment_power.py

The default is a ten-group mechanism comparison at the CZE and GRC histories,
with 199 references per group, all five original target laws and 256 inner draws.
Other original histories and 499 references remain available through arguments.
--inner-draws controls the fixed Gaussian bank size. The bank
is independent of outer generation and shared by all histories, countries,
pilots, references and targets. --inner-history-batch 1 uses the single-history
JIT kernel; larger values use a padded history batch. No model is refitted.

Both residual rules use floor one and the same five-feature IQR maximum, with
separately recomputed transforms on the original 2500 pilot paths. Upper-tail
mean energy is retained as a benchmark. The new rule uses moments of a finite
simulation bank, not exact conditional moments. The original files are unchanged.

Outputs include the bank, counts, original centres and tangent variances,
finite-bank report means and variances, features, scores, ranks, settings,
rates, paired group differences, floor counts and pilot scales. Observed-report
comparisons against pooled new references are marked retrospective. Use a new
--out-dir for a second run; existing settings or arrays are not overwritten.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

FEATURES = ("residual_mean", "residual_max_abs_cum", "energy_mean",
            "energy_max_abs_cum", "energy_lag1")
UPPER_COLUMNS = (1, 3)


def feature_matrix(values):
    return np.column_stack([values[name] for name in FEATURES])


def rank_scores(reference, target):
    """Plus-one upper ranks, with ties treated as exceedances, within groups."""
    return (1+np.sum(reference[:, :, None] >= target[:, None], axis=1))/(reference.shape[1]+1.)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ("zero_input_tangent_floor_1", "conditional_moments_floor_1")
STATISTICS = ("mean_energy", "CE_IQR")
COUNTRIES = ("CZE", "GRC", "MDA", "FIN", "NOR", "SWE")


def iqr_parameters(pilot, label="pilot"):
    center = np.median(pilot, axis=0)
    spread = np.quantile(pilot, .75, axis=0)-np.quantile(pilot, .25, axis=0)
    invalid = ~np.isfinite(spread) | (spread <= 0)
    if np.any(invalid):
        details = {FEATURES[j]: float(spread[j]) for j in np.flatnonzero(invalid)}
        raise ValueError(f"{label}: nonfinite or zero IQR for {details}; no replacement scale is used.")
    return center, spread


def score_iqr(matrix, pilot):
    center, spread = iqr_parameters(pilot)
    signed = (matrix-center)/spread
    departure = abs(signed)
    departure[:, UPPER_COLUMNS] = np.maximum(signed[:, UPPER_COLUMNS], 0.)
    return np.column_stack((matrix[:, 2], departure.max(axis=1)))


def main(args):
    import neural_path_power as old

    if args.groups < 2 or args.inner_draws < 2 or min(args.references, args.targets_per_group, args.batch, args.inner_history_batch) < 1:
        raise ValueError("Use at least two groups and inner draws, and positive batch/reference/target sizes.")
    if len(set(args.countries)) != len(args.countries) or any(c not in old.joint.WINDOWS for c in args.countries):
        raise ValueError("Use distinct country histories from the original experiment.")
    if tuple(old.features(np.zeros((1, 9)))) != FEATURES or tuple(FEATURES[j] for j in UPPER_COLUMNS) != old.UPPER:
        raise ValueError("The original feature definitions or tail directions have changed.")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out/"settings.json").exists() or any(out.glob("*.npz")):
        raise FileExistsError(f"Existing results in {out}; choose a new --out-dir.")

    fit = json.loads((HERE/"results/neural_report_noise_4096/fits.json").read_text())["observation_fit_before_first_window"]
    amplitude, phi = fit["amplitude"], fit["phi"]
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv",
                      usecols=list(dict.fromkeys(old.joint.holdout.RAW_COLUMNS+["new_cases"])), parse_dates=["date"])
    # The saved common network and normalisation are initialised as in the full six-country run.
    cfg, first_data = old.joint.make_data(raw, "CZE")
    old.joint.native.COMMON_MODEL_PATH = old.joint.MODEL
    old.jax.config.update("jax_enable_x64", False)
    network = old.joint.native._load_common_original9_model(cfg, first_data)
    old.jax.config.update("jax_enable_x64", True)
    original = old.joint.native._make_context(network, first_data, cfg)
    lookback, substeps = original["raw_lookback"], original["n_substeps"]
    location, scale = np.asarray(first_data.norm_mean), np.asarray(first_data.norm_std)+1e-8
    weekday = old.jnp.asarray(6, dtype=old.jnp.int32)
    bank = np.random.default_rng(args.bank_seed).standard_normal((args.inner_draws, 7, substeps))
    fixed_bank = old.jnp.asarray(bank)
    np.savez_compressed(out/"gaussian_bank.npz", gaussian_inputs=bank)

    settings = dict(
        seed=args.seed, bank_seed=args.bank_seed, inner_draws=args.inner_draws,
        inner_history_batch=args.inner_history_batch, batch=args.batch,
        countries=args.countries, windows={c: old.joint.WINDOWS[c] for c in args.countries},
        mechanism_screen_countries=["CZE", "GRC"], full6notassessed=set(args.countries) != set(COUNTRIES),
        reference_groups=args.groups, references_per_group=args.references,
        targets_per_group=args.targets_per_group, independent_target_paths=args.groups*args.targets_per_group,
        nominal_level=.05, critical_reference_order_from_largest=int(np.floor(.05*(args.references+1))),
        rank_rule="Use plus-one upper ranks with >= for ties. At the default 199 references, rejection at 5% requires a score strictly above the 10th-largest reference value in its group.",
        methods=METHODS, statistics=STATISTICS, features=FEATURES, targets=old.TARGETS,
        upper_tail_features=[FEATURES[j] for j in UPPER_COLUMNS], variance_floor=1.,
        report_amplitude=amplitude, report_phi=phi, model=str(old.joint.MODEL.relative_to(ROOT)),
        inner_rule="At each pre-report history, use the original null network and one fixed ordinary Gaussian bank. For each latent L set u=a*L and w=u+phi*u^2. Mean=mean(u), variance=mean(w)+mean((u-mean(u))^2). Residual=(B-mean)/sqrt(max(variance,1)). The original report phi is used even for histories generated under alternatives.",
        bank="default_rng(bank_seed).standard_normal((inner_draws,7,n_substeps)); this agrees with prefixes of the probe bank. It is independent of outer generation, shared by all histories and saved in gaussian_bank.npz. The initial history moments are evaluated once per country and reused; there is no general history cache.",
        generation="Original complete neural SIR -> NB report -> seven-day smoothing -> raw-state reconstruction procedure, with independent country/law streams using the original _country_seed(seed,country,'path-power-'+law). Both residual rules use the same generated counts and visited histories.",
        pilot="Reuse only even paths from each original 5000-path neural_report_paths NB_early_observation_fit sample. Reconstruct every visited history, recompute finite-bank means/variances and all five features, and estimate a separate pilot median/IQR for each residual rule from the same 2500 paths.",
        scoring="Both rules use the same IQR maximum: two cumulative absolute maxima use upper departures and the other three features use absolute departures from their own pilot median. Upper-tail mean energy is a separate benchmark.",
        alternatives="Original null; sigma multiplied by 1.25 including its Ito correction; beta increased by .001 or .005 in both state equations; report phi multiplied by 1.5625. Generation changes, but scoring always uses the fixed original null model and original report parameters.",
        intervals="Pointwise approximate group-t intervals and paired group differences, conditional on both the fixed original pilot paths and the fixed inner Gaussian bank. Reuse the original nonzero bounded-event interval when group variance is zero. The default ten groups support an initial mechanism comparison; these intervals exclude inner-bank and model-fitting variability.",
        observed="Apply both rules to the saved actual reports and compare scores with pooled fresh reference scores. The previously inspected windows give retrospective descriptive comparisons, not new validation or measured power. Do not use their ranks to choose the residual rule.",
        arrays="Country/law files contain counts[path,report], latent_centers[path,report], tangent_variances[path,report], conditional_mean[path,report], conditional_variance[path,report], features[path,method,feature], scores[path,method,statistic]. Rank arrays use [target_law,group,target_path,method,statistic]. Pilot files also retain initial_history, initial_raw_state and initial_report.",
        scope="Exploratory full-path mechanism comparison of two fixed residual rules at the specified histories. The default CZE/GRC choice targets the two already located approximation problems and does not assess all six countries. Finite-bank moments may miss rare flow and still reach the floor. No refitting, correction of fitted-law error, or claim of exact conditional moments.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")

    def flux(context, history, noise, population):
        future, clips = context["simulate_one"](history, noise, weekday)
        return population*old.jnp.maximum((history[-1, 0]-future[-1, 0])*network.norm_std[0], 0.), clips

    def moments_one(history, population):
        rates = old.jax.vmap(lambda noise: flux(original, history, noise, population)[0])(fixed_bank)
        u = amplitude*rates
        mean = old.jnp.mean(u)
        variance = old.jnp.mean(u+phi*u*u)+old.jnp.mean((u-mean)**2)
        return mean, variance

    one_moment = old.eqx.filter_jit(moments_one)
    many_moments = old.eqx.filter_jit(old.jax.vmap(moments_one, in_axes=(0, None)))

    def evaluate_moments(histories, population, label=None):
        mean, variance = np.empty(len(histories)), np.empty(len(histories))
        began = time.monotonic()
        next_progress = 1000
        for start in range(0, len(histories), args.inner_history_batch):
            stop = min(start+args.inner_history_batch, len(histories))
            block = histories[start:stop]
            if len(block) == 1:
                m, v = one_moment(old.jnp.asarray(block[0]), old.jnp.asarray(population))
                mean[start], variance[start] = float(m), float(v)
            else:
                if len(block) < args.inner_history_batch:
                    block = np.concatenate((block, np.repeat(block[-1:], args.inner_history_batch-len(block), axis=0)))
                m, v = many_moments(old.jnp.asarray(block), old.jnp.asarray(population))
                mean[start:stop], variance[start:stop] = np.asarray(m)[:stop-start], np.asarray(v)[:stop-start]
            if label is not None and (stop >= next_progress or stop == len(histories)):
                print(f"{label}: {stop}/{len(histories)} histories, {time.monotonic()-began:.1f}s", flush=True)
                next_progress += 1000
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)) or np.any(variance < 0):
            raise ValueError("The fixed-bank conditional moments are nonfinite or negative.")
        return mean, variance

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

    predictions = pd.read_csv(HERE/"results/neural_weekly_forecast/predictions.csv", parse_dates=["report_date", "anchor"])
    rows, paired, group_rows, floor_rows, scale_rows, observed_rows, checks = [], [], [], [], [], [], []
    for country in args.countries:
        began_country = time.monotonic()
        _, data = (cfg, first_data) if country == "CZE" else old.joint.make_data(raw, country)
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        population = float(source.population.dropna().iloc[0])
        forecast_rows = predictions[predictions.country.eq(country)].sort_values("report_date")
        anchor, weeks = forecast_rows.anchor.iloc[0], len(forecast_rows)
        position = data.val_features_df.index.get_loc(anchor)
        initial_history = data.val_features_df.iloc[position-lookback+1:position+1].to_numpy()
        decoded = initial_history[-1]*scale+location
        initial_raw = np.array([decoded[0], np.exp(decoded[1])])
        initial_report = float(source.at[anchor, "new_cases"])
        first_mean, first_variance = [float(x) for x in one_moment(old.jnp.asarray(initial_history), old.jnp.asarray(population))]

        def replay_moments(counts, label):
            paths = len(counts)
            history = np.repeat(initial_history[None], paths, axis=0)
            raw_state = np.repeat(initial_raw[None], paths, axis=0)
            previous = np.full(paths, initial_report)
            mean, variance = np.empty_like(counts, dtype=float), np.empty_like(counts, dtype=float)
            for j in range(weeks):
                if j == 0:
                    mean[:, j], variance[:, j] = first_mean, first_variance
                    print(f"{country} {label}: reused initial-history moments for {paths} paths", flush=True)
                else:
                    mean[:, j], variance[:, j] = evaluate_moments(history, population, f"{country} {label} report {j+1}/{weeks}" if paths > 1 else None)
                if j+1 < weeks:
                    generated = counts[:, j]
                    history, raw_state, _ = old.advance(history, raw_state, previous, generated, population, location, scale)
                    previous = generated
            return mean, variance

        def make_features(counts, centers, tangent, mean, variance, law):
            old_z, old_floor = old.standardized(counts, centers, tangent, amplitude, phi, "tangent", 1.)
            new_z = (counts-mean)/np.sqrt(np.maximum(variance, 1.))
            result = np.stack([feature_matrix(old.features(z)) for z in (old_z, new_z)], axis=1)
            if not np.all(np.isfinite(result)):
                raise ValueError(f"{country} {law}: nonfinite path features.")
            old_center = amplitude*centers
            old_variance = old_center+phi*old_center**2+(1+phi)*amplitude**2*tangent
            for method, active_floor, raw_variance in zip(METHODS, (old_floor, variance < 1.), (old_variance, variance)):
                zero_variance = raw_variance == 0
                floor_rows.append(dict(country=country, law=law, method=method, paths=len(counts), reports=counts.size,
                                       reports_using_floor=int(active_floor.sum()), reports_using_floor_fraction=float(active_floor.mean()),
                                       paths_using_floor=int(np.any(active_floor, axis=1).sum()),
                                       paths_using_floor_fraction=float(np.mean(np.any(active_floor, axis=1))),
                                       reports_with_zero_variance=int(zero_variance.sum()),
                                       reports_with_zero_variance_fraction=float(zero_variance.mean()),
                                       paths_with_zero_variance=int(np.any(zero_variance, axis=1).sum()),
                                       paths_with_zero_variance_fraction=float(np.mean(np.any(zero_variance, axis=1)))))
            return result

        with np.load(HERE/f"results/neural_report_paths/{country}_NB_early_observation_fit.npz") as saved:
            if len(saved["reference_counts"]) != 5000:
                raise ValueError(f"{country}: expected the original 5000-path application sample.")
            pilot_counts = saved["reference_counts"][::2].copy()
            pilot_centers = saved["reference_latent_centers"][::2].copy()
            pilot_tangent = saved["reference_tangent_variances"][::2].copy()
            observed_counts = saved["observed_counts"][None].copy()
            observed_centers = saved["observed_latent_centers"][None].copy()
            observed_tangent = saved["observed_tangent_variances"][None].copy()
        pilot_mean, pilot_variance = replay_moments(pilot_counts, "pilot")
        pilot = make_features(pilot_counts, pilot_centers, pilot_tangent, pilot_mean, pilot_variance, "pilot")
        for m, method in enumerate(METHODS):
            center, spread = iqr_parameters(pilot[:, m], f"{country} {method}")
            for j, feature in enumerate(FEATURES):
                scale_rows.append(dict(country=country, method=method, feature=feature, median=float(center[j]), IQR=float(spread[j])))
        np.savez_compressed(out/f"{country}_pilot.npz", counts=pilot_counts, latent_centers=pilot_centers,
                            tangent_variances=pilot_tangent, conditional_mean=pilot_mean, conditional_variance=pilot_variance,
                            features=pilot, initial_history=initial_history, initial_raw_state=initial_raw,
                            initial_report=np.asarray(initial_report))
        pd.DataFrame(scale_rows).to_csv(out/"pilot_scales.csv", index=False)
        pd.DataFrame(floor_rows).to_csv(out/"floors.csv", index=False)

        def score_all(matrix):
            return np.stack([score_iqr(matrix[:, m], pilot[:, m]) for m in range(len(METHODS))], axis=1)

        def simulate(law, paths):
            began = time.monotonic()
            beta = .001 if law == "beta_plus_0.001" else .005 if law == "beta_plus_0.005" else 0.
            sigma = 1.25 if law == "sigma_times_1.25" else 1.
            observation_phi = phi*(1.5625 if law == "report_phi_times_1.5625" else 1.)
            rng = np.random.default_rng(old.joint.native._country_seed(args.seed, country, "path-power-"+law))
            counts = np.empty((paths, weeks))
            centers, tangent, means, variances = [np.empty_like(counts) for _ in range(4)]
            clipped_latent, clipped_proxy = 0, 0
            for start in range(0, paths, args.batch):
                n = min(args.batch, paths-start)
                history = np.repeat(initial_history[None], args.batch, axis=0)
                raw_state = np.repeat(initial_raw[None], args.batch, axis=0)
                previous = np.full(args.batch, initial_report)
                for j in range(weeks):
                    # Scoring moments see only the current pre-report history.
                    if j == 0:
                        means[start:start+n, j], variances[start:start+n, j] = first_mean, first_variance
                    else:
                        means[start:start+n, j], variances[start:start+n, j] = evaluate_moments(history[:n], population)
                    noise = old.jnp.asarray(rng.standard_normal((args.batch, 7, substeps)))
                    center, variance, intensity, clips = [np.asarray(x) for x in step(old.jnp.asarray(history), noise,
                        old.jnp.asarray(population), old.jnp.asarray(beta), old.jnp.asarray(sigma))]
                    generated = rng.negative_binomial(1/observation_phi, 1/(1+observation_phi*amplitude*intensity))
                    counts[start:start+n, j], centers[start:start+n, j], tangent[start:start+n, j] = generated[:n], center[:n], variance[:n]
                    clipped_latent += int(np.sum(clips[:n] > 0))
                    history, raw_state, _ = old.advance(history, raw_state, previous, generated, population, location, scale)
                    clipped_proxy += int(np.sum(np.any(raw_state[:n] != np.clip(raw_state[:n], [1e-6, 1e-8], [1-1e-6, 1-1e-8]), axis=1)))
                    previous = generated
                print(f"{country} {law}: {start+n}/{paths} complete paths, {time.monotonic()-began:.1f}s", flush=True)
            matrix = make_features(counts, centers, tangent, means, variances, law)
            scores = score_all(matrix)
            np.savez_compressed(out/f"{country}_{law}.npz", counts=counts, latent_centers=centers, tangent_variances=tangent,
                                conditional_mean=means, conditional_variance=variances, features=matrix, scores=scores)
            checks.append(dict(country=country, law=law, paths=paths,
                               latent_forecasts_with_clipping=clipped_latent, reconstructed_sundays_with_clipping=clipped_proxy,
                               elapsed_seconds=time.monotonic()-began))
            pd.DataFrame(checks).to_csv(out/"checks.csv", index=False)
            pd.DataFrame(floor_rows).to_csv(out/"floors.csv", index=False)
            return scores

        reference_flat = simulate("reference", args.groups*args.references)
        reference = reference_flat.reshape(args.groups, args.references, len(METHODS), len(STATISTICS))
        country_ranks = []
        for target in old.TARGETS:
            target_scores = simulate(target, args.groups*args.targets_per_group).reshape(args.groups, args.targets_per_group, len(METHODS), len(STATISTICS))
            ranks = rank_scores(reference, target_scores)
            country_ranks.append(ranks)
            group_rates = (ranks <= .05).mean(axis=1)
            for m, method in enumerate(METHODS):
                for j, statistic in enumerate(STATISTICS):
                    rows.append(dict(country=country, target=target, method=method, statistic=statistic,
                                     reference_groups=args.groups, targets=args.groups*args.targets_per_group,
                                     rejections=int(np.sum(ranks[:, :, m, j] <= .05)),
                                     **old.group_interval(group_rates[:, m, j], probability=True)))
                    for group, rate in enumerate(group_rates[:, m, j]):
                        group_rows.append(dict(country=country, target=target, method=method, statistic=statistic, group=group, rate=float(rate)))
            for j, statistic in enumerate(STATISTICS):
                interval = old.group_interval(group_rates[:, 1, j]-group_rates[:, 0, j])
                paired.append(dict(country=country, target=target, statistic=statistic,
                                   first_method=METHODS[1], second_method=METHODS[0], difference=interval.pop("rate"), **interval))
            for name, values in (("rates", rows), ("paired", paired), ("group_rates", group_rows)):
                pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
        np.savez_compressed(out/f"{country}_ranks.npz", ranks=np.stack(country_ranks, axis=0))

        observed_mean, observed_variance = replay_moments(observed_counts, "observed")
        observed_features = make_features(observed_counts, observed_centers, observed_tangent, observed_mean, observed_variance, "observed")
        observed_scores = score_all(observed_features)
        np.savez_compressed(out/f"{country}_observed.npz", counts=observed_counts, latent_centers=observed_centers,
                            tangent_variances=observed_tangent, conditional_mean=observed_mean, conditional_variance=observed_variance,
                            features=observed_features, scores=observed_scores)
        for m, method in enumerate(METHODS):
            for j, statistic in enumerate(STATISTICS):
                value = float(observed_scores[0, m, j])
                observed_rows.append(dict(country=country, method=method, statistic=statistic, score=value,
                                          pooled_reference_paths=len(reference_flat),
                                          retrospective_reference_rank=float((1+np.sum(reference_flat[:, m, j] >= value))/(len(reference_flat)+1.))))
        pd.DataFrame(observed_rows).to_csv(out/"observed_comparison.csv", index=False)
        pd.DataFrame(floor_rows).to_csv(out/"floors.csv", index=False)
        print(f"{country}: all conditional-moment comparisons finished in {time.monotonic()-began_country:.1f}s", flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", default=["CZE", "GRC"])
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--references", type=int, default=199)
    parser.add_argument("--targets-per-group", type=int, default=50)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--inner-draws", type=int, default=256)
    parser.add_argument("--inner-history-batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026101004)
    parser.add_argument("--bank-seed", type=int, default=2026101003)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/conditional_moment_power_20261010")
    main(parser.parse_args())

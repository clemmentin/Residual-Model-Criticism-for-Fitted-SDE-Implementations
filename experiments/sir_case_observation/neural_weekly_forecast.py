"""Put the existing neural SIR forecast behind a weekly Poisson report law.

Each next-Sunday report is forecast from the recorded previous-Sunday proxy
and its 20-state history. Simulate the original seven-day latent implementation
with daily control updates, then draw Poisson(population * loss of S). The next
forecast starts from the proxy reconstructed from reports, not the unobserved
latent endpoint. No network, amplitude or dispersion is fitted in this script.

Conditional forecast ensembles give report moments and randomized ranks.
The latter are sequentially uniform under this specified fixed model; they do
not require freezing all actual histories in a joint path-reference experiment.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"experiments/sir_joint_residuals"))
import run as joint
import jax
import jax.numpy as jnp
import equinox as eqx
from observation import reconstruct
from weekly_reference import report_features
from tail_comparison import compare


def randomized_forecast_residuals(observed, reference, rng):
    less = np.sum(reference < observed[:, None], axis=1)
    equal = np.sum(reference == observed[:, None], axis=1)
    # Conditional on tied counts, the target's position among the ties is
    # uniform. A second independent uniform fills the rank's probability cell.
    rank_zero_based = less+rng.integers(equal+1)
    probability = (rank_zero_based+rng.random(len(observed)))/(reference.shape[1]+1.)
    probability = np.clip(probability, np.nextafter(0., 1.), np.nextafter(1., 0.))
    return ndtri(probability), rank_zero_based+1, equal


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(joint.holdout.RAW_COLUMNS+["new_cases"]))
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=columns, parse_dates=["date"])
    cfg, first_data = joint.make_data(raw, args.countries[0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    network = joint.native._load_common_original9_model(cfg, first_data)
    jax.config.update("jax_enable_x64", True)
    context = joint.native._make_context(network, first_data, cfg)
    lookback, substeps = context["raw_lookback"], context["n_substeps"]
    weekday = jnp.asarray(6, dtype=jnp.int32)

    def forecast(history, noise, population):
        future, clips = context["simulate_one"](history, noise, weekday)
        loss = (history[-1, 0]-future[-1, 0])*network.norm_std[0]
        return population*jnp.maximum(loss, 0.), clips

    @eqx.filter_jit
    def ensemble(history, noise, population):
        return jax.vmap(lambda one: forecast(history, one, population))(noise)

    @eqx.filter_jit
    def zero_noise_and_tangent(history, population):
        noise = jnp.zeros((7, substeps), dtype=history.dtype)
        rate, clips = forecast(history, noise, population)
        derivative = jax.grad(lambda x: forecast(history, x, population)[0])(noise)
        return rate, jnp.sum(derivative**2), derivative, clips

    settings = dict(seed=args.seed, countries=args.countries, windows={c: joint.WINDOWS[c] for c in args.countries},
                    conditional_references=args.paths, batch=args.batch, auxiliary_randomizations=args.randomizations,
                    feature_reference_paths=args.feature_paths, model_checkpoint=str(joint.MODEL.relative_to(ROOT)),
                    start="Previous Sunday, seven days before each recorded target report; use its reconstructed proxy and existing 20-state control history.",
                    latent_forecast="Reuse the original projected Euler implementation, ten substeps each day, updating controls from the simulated latent history each day. Forecast seven days.",
                    reporting="Draw Poisson(population * max(S_start-S_end,0)) at the next Sunday. No additional offset, amplitude or observation dispersion is fitted.",
                    reset="Between forecasts maintain the archived seven-day smoothed report and reconstruction. At the next Sunday start from the report-reconstructed proxy/history, discarding the latent forecast endpoint. This defines a new observation/reset law around the unchanged fitted network.",
                    tangent="Differentiate the full seven-day forecast intensity with respect to all 70 standard Gaussian inputs at zero; include feedback through updated controls and projections.",
                    moments="For each recorded history estimate E(rate), Var(rate), and E(rate)+Var(rate) from the conditional ensemble. These are pointwise forecast moments, not a joint reference simulation conditioned on all future observed histories.",
                    ranks="Rank each observed integer count among M conditional simulated reports, randomly order ties, and independently randomize inside its 1/(M+1) cell. Under the specified fixed model these sequential probabilities are independent uniform variables conditional on the initial information; transform by the standard normal quantile.",
                    scope="Exploratory observation-model extension of the existing fitted checkpoint. This does not refit the neural SDE, reproduce its original state-native null, establish repeated-fit calibration, or estimate real-data power.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    all_predictions, global_rows, feature_rows, check_rows = [], [], [], []
    for country_index, country in enumerate(args.countries):
        started = time.monotonic()
        _, data = (cfg, first_data) if country_index == 0 else joint.make_data(raw, country)
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        frame = data.val_features_df
        population = float(source.population.dropna().iloc[0])
        dates = pd.date_range(pd.Timestamp(joint.WINDOWS[country])+pd.Timedelta(days=1), periods=60)
        report_dates = dates[dates.weekday == 6]
        anchors = report_dates-pd.Timedelta(days=7)
        observed = source.loc[report_dates, "new_cases"].to_numpy()
        if not np.all(observed == np.rint(observed)) or np.any(observed < 0):
            raise ValueError("This forecast check requires nonnegative integer reports.")
        observed = observed.astype(np.int64)
        references = np.empty((len(report_dates), args.paths), dtype=np.int64)
        intensities = np.empty((len(report_dates), args.paths))
        reconstructed_endpoints = np.empty((len(report_dates), args.paths, 2))
        predictions = []
        maximum_gradient_error = 0.
        for j, (report_date, anchor) in enumerate(zip(report_dates, anchors)):
            position = frame.index.get_loc(anchor)
            history = jnp.asarray(frame.iloc[position-lookback+1:position+1].to_numpy())
            rate_zero, tangent_variance, gradient, zero_clips = zero_noise_and_tangent(history, population)
            rate_zero, tangent_variance = float(rate_zero), float(tangent_variance)
            gradient = np.asarray(gradient)
            # Check the complete feedback derivative at the first history in
            # every country, in its unit gradient direction.
            if j == 0 and tangent_variance > 0:
                direction = gradient/np.sqrt(tangent_variance)
                epsilon = 1e-4
                rates, _ = ensemble(history, jnp.asarray(np.stack([epsilon*direction, -epsilon*direction])), population)
                directional = float((rates[0]-rates[1])/(2*epsilon))
                maximum_gradient_error = abs(directional-np.sqrt(tangent_variance))/np.sqrt(tangent_variance)
                if maximum_gradient_error > 1e-5:
                    raise AssertionError("The full forecast tangent derivative disagrees with finite differences.")
            rng = np.random.default_rng(joint.native._country_seed(args.seed, country, f"weekly-neural-{j}"))
            clipped_paths, substep_clips = 0, 0
            for start in range(0, args.paths, args.batch):
                n = min(args.batch, args.paths-start)
                noise = rng.standard_normal((args.batch, 7, substeps))
                rates, clips = ensemble(history, jnp.asarray(noise), population)
                rates, clips = np.asarray(rates)[:n], np.asarray(clips)[:n]
                intensities[j, start:start+n] = rates
                references[j, start:start+n] = rng.poisson(rates)
                clipped_paths += int(np.sum(clips > 0))
                substep_clips += int(clips.sum())
            mean = float(intensities[j].mean())
            propagated = float(intensities[j].var(ddof=1))
            total = mean+propagated
            if min(mean, total, mean+tangent_variance) <= 0:
                raise ValueError("A degenerate predictive report requires separate treatment; no arbitrary variance floor is added.")
            lower, upper = np.quantile(references[j], [.025, .975])
            initial_logged = np.asarray(history[-1])*(np.asarray(data.norm_std)+1e-8)+np.asarray(data.norm_mean)
            initial = np.array([initial_logged[0], np.exp(initial_logged[1])])
            previous_six = source.loc[pd.date_range(anchor-pd.Timedelta(days=5), periods=6), "new_cases"].to_numpy()
            week_dates = pd.date_range(anchor+pd.Timedelta(days=1), periods=7)
            report_proxy, _ = reconstruct(week_dates, references[j, :, None], previous_six, initial, population)
            raw_proxy, _ = reconstruct(week_dates, references[j, :, None], previous_six, initial, population, clip=False)
            reconstructed_endpoints[j] = report_proxy[:, -1]
            proxy_clips = int(np.sum(np.any(report_proxy != raw_proxy, axis=(1, 2))))
            endpoint_sum = raw_proxy[:, -1].sum(axis=-1)
            endpoint_sum_error = float(np.max(abs(endpoint_sum-endpoint_sum[0])))
            if endpoint_sum_error > 1e-12:
                raise AssertionError("One newly reported count should give one linear endpoint direction before clipping.")
            predictions.append(dict(country=country, report_date=str(report_date.date()), anchor=str(anchor.date()),
                                    observed_count=int(observed[j]), zero_noise_intensity=rate_zero,
                                    reference_mean=mean, latent_variance=propagated, total_variance=total,
                                    tangent_latent_variance=tangent_variance,
                                    total_to_reporting_variance=total/mean,
                                    tangent_to_mc_latent_variance=tangent_variance/propagated,
                                    center_bias_in_total_sd=(mean-rate_zero)/np.sqrt(total),
                                    mean_mc_standard_error=np.sqrt(propagated/args.paths),
                                    lower_95=lower, upper_95=upper, inside_95=bool(lower <= observed[j] <= upper),
                                    lower_report_rank=(1+np.sum(references[j] <= observed[j]))/(args.paths+1.),
                                    upper_report_rank=(1+np.sum(references[j] >= observed[j]))/(args.paths+1.),
                                    reporting_only_energy=(observed[j]-rate_zero)**2/mean,
                                    total_variance_energy=(observed[j]-rate_zero)**2/total,
                                    tangent_total_energy=(observed[j]-rate_zero)**2/(mean+tangent_variance),
                                    zero_noise_substep_clips=int(zero_clips),
                                    clipped_reference_paths=clipped_paths, reference_substep_clips=substep_clips,
                                    reconstructed_clipped_paths=proxy_clips,
                                    untruncated_endpoint_sum_max_error=endpoint_sum_error))
            print(f"{country} {report_date.date()}: count={observed[j]}, mean={mean:.1f}, sd={np.sqrt(total):.1f}, propagated/reporting={propagated/mean:.1f}", flush=True)
        # Check that conditioning histories really follow the stated report
        # map; this is separate from the latent forecast trajectories.
        first_anchor = anchors[0]
        initial_logged = frame.loc[first_anchor].to_numpy()*(np.asarray(data.norm_std)+1e-8)+np.asarray(data.norm_mean)
        initial = np.array([initial_logged[0], np.exp(initial_logged[1])])
        future_dates = pd.date_range(first_anchor+pd.Timedelta(days=1), report_dates[-1])
        previous = source.loc[pd.date_range(first_anchor-pd.Timedelta(days=5), periods=6), "new_cases"].to_numpy()
        replay, _ = reconstruct(future_dates, observed, previous, initial, population)
        logged = frame.loc[future_dates].to_numpy()*(np.asarray(data.norm_std)+1e-8)+np.asarray(data.norm_mean)
        physical = np.column_stack([logged[:, 0], np.exp(logged[:, 1])])
        replay_error = float(np.max(abs(replay-physical)))
        if replay_error > 1e-11:
            raise AssertionError("Observed conditioning histories do not replay under the report reconstruction.")
        innovations, randomized_ranks = [], []
        for auxiliary in range(args.randomizations):
            rng = np.random.default_rng(joint.native._country_seed(args.seed+auxiliary, country, "weekly-neural-ranks"))
            z, ranks, _ = randomized_forecast_residuals(observed, references, rng)
            innovations.append(z)
            randomized_ranks.append(ranks)
            null_rng = np.random.default_rng(joint.native._country_seed(args.seed+auxiliary, country, "weekly-neural-score"))
            null_z = null_rng.standard_normal((args.feature_paths, len(observed)))
            observed_features = {key: float(value[0]) for key, value in report_features(z[None]).items()}
            summary, rows = compare(country, "neural_weekly_poisson", "sequential_forecast_ranks",
                                    observed_features, report_features(null_z))
            summary.update(auxiliary_randomization=auxiliary, **observed_features)
            global_rows.append(summary)
            for row in rows:
                row["auxiliary_randomization"] = auxiliary
            feature_rows.extend(rows)
        all_predictions.extend(predictions)
        check_rows.append(dict(country=country, reports=len(observed), max_reconstruction_error=replay_error,
                               first_history_tangent_directional_relative_error=maximum_gradient_error,
                               elapsed_seconds=time.monotonic()-started))
        np.savez_compressed(out/f"{country}.npz", observed_counts=observed, reference_counts=references,
                            reference_intensities=intensities, reconstructed_reference_endpoints=reconstructed_endpoints,
                            randomized_normal_residuals=np.asarray(innovations),
                            randomized_ranks=np.asarray(randomized_ranks),
                            report_dates=report_dates.strftime("%Y-%m-%d").to_numpy(dtype="U10"))
        # Retain completed-country results during a long conditional simulation.
        pd.DataFrame(all_predictions).to_csv(out/"predictions.csv", index=False)
        pd.DataFrame(global_rows).to_csv(out/"global_comparison.csv", index=False)
        pd.DataFrame(feature_rows).to_csv(out/"feature_comparison.csv", index=False)
        pd.DataFrame(check_rows).to_csv(out/"checks.csv", index=False)
        print(f"{country}: finished in {time.monotonic()-started:.1f}s", flush=True)
    print(pd.DataFrame(global_rows).query("auxiliary_randomization == 0").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", default=list(joint.WINDOWS))
    parser.add_argument("--paths", type=int, default=9999)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--randomizations", type=int, default=4)
    parser.add_argument("--feature-paths", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026100827)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/neural_weekly_forecast")
    main(parser.parse_args())

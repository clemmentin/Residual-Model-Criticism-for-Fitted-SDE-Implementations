"""Apply the paper's residual features to complete report/reconstruction paths.

Generate each reference one weekly report at a time with the unchanged neural
SIR forecast and the specified observation law. Feed every simulated report
through the same seven-day smoothing and raw-accumulator reconstruction before
the next forecast. Score actual and reference counts by the same zero-latent-
noise center and propagated or report-only scale.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"experiments/sir_joint_residuals"))
import run as joint
import jax
import jax.numpy as jnp
import equinox as eqx
from observation import DECAY, reconstruct
from weekly_reference import correlation_rows, summarize_features
from tail_comparison import compare

FLOORS = (1., 100.)
UPPER = ("residual_max_abs_cum", "energy_max_abs_cum")


def features(z):
    root = np.sqrt(z.shape[1])
    energy = z*z
    return dict(residual_mean=z.mean(axis=1), residual_max_abs_cum=np.max(abs(np.cumsum(z, axis=1)), axis=1)/root,
                energy_mean=energy.mean(axis=1), energy_max_abs_cum=np.max(abs(np.cumsum(energy-1., axis=1)), axis=1)/root,
                energy_lag1=correlation_rows(energy))


def advance(history, raw_state, previous_report, new_report, population, location, scale):
    history, raw_state = np.array(history, copy=True), np.array(raw_state, copy=True)
    physical = []
    for day in range(7):
        q = np.round((previous_report if day < 6 else new_report)/7., 2)/population
        raw_state[:, 0] -= q
        raw_state[:, 1] = DECAY*raw_state[:, 1]+q
        visible = np.clip(raw_state, [1e-6, 1e-8], [1-1e-6, 1-1e-8])
        physical.append(visible.copy())
        normalized = (np.column_stack([visible[:, 0], np.log(visible[:, 1])])-location)/scale
        history = np.concatenate([history[:, 1:], normalized[:, None]], axis=1)
    return history, raw_state, np.stack(physical, axis=1)


def standardized(counts, centers, tangent_variances, amplitude, phi, method, floor):
    center = amplitude*centers
    variance = center+phi*center**2
    if method == "tangent":
        variance = variance+(1+phi)*amplitude**2*tangent_variances
    return (counts-center)/np.sqrt(np.maximum(variance, floor)), variance < floor


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    fit = json.loads((HERE/"results/neural_report_noise_4096/fits.json").read_text())["observation_fit_before_first_window"]
    models = {"poisson": (1., 0.), "NB_early_observation_fit": (fit["amplitude"], fit["phi"])}
    settings = dict(seed=args.seed, paths=args.paths, batch=args.batch, countries=args.countries,
                    windows={c: joint.WINDOWS[c] for c in args.countries}, models=models,
                    variance_floors_in_squared_cases=FLOORS, primary_variance_floor=1.,
                    features=list(features(np.array([[1., 2., 3.]]))), one_sided_features=UPPER,
                    feature_grid="Five features on the 8 or 9 new weekly reports: signed mean, maximum absolute cumulative signed residual, mean energy, maximum absolute cumulative energy minus one, and lag-one energy correlation. Do not keep the old seven-day lag as seven report steps: it would become seven weeks and be degenerate with only 8 or 9 reports.",
                    center="a times the seven-day latent susceptible loss at zero Gaussian inputs, followed by the mean of the observation law. This is an explicit latent-zero/observation-mean convention, not a canonical zero input for discrete NB noise.",
                    scale="Report-only: m0+phi*m0^2. Tangent: m0+phi*m0^2+(1+phi)*a^2*v_tangent, where m0=a*L(0) and v_tangent is the squared full seven-day Gaussian-input derivative, including daily feedback. This is a location-and-variance approximation; all references use the identical score.",
                    floors="A floor is needed because the clipped infection rate can give a zero center and tangent variance while stochastic flow is possible. Fix 1 squared case as primary and 100 as a sensitivity check before these path comparisons. No floor is chosen from target ranks.",
                    generation="Each path begins at the recorded Sunday preceding its first target report. Simulate the original SDE seven days, draw the next report, reconstruct all seven daily proxy values while retaining unclipped raw accumulators, then use that reconstructed 20-state history for the next forecast. Do not retain the latent endpoint as an observed state.",
                    scoring="Use the same five features and independent even/odd pilot/reference split for report-only and tangent scores. Preserve both the original median-distance/std transformations and the exploratory equal-tail pilot transformations. Counts and paths are paired across weighting methods and floors within each report model.",
                    quantile_benchmark="Separately apply those same five features to the previously saved sequential randomized forecast-rank residuals and independent Gaussian reference paths. This is an existing diagnostic benchmark, not the paper's covariance-scaled residual.",
                    scope="Exploratory reanalysis of the six already examined windows. Complete matched reference paths under each fixed learned forecast implementation, not repeated-fit calibration or a preselected new validation sample.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    columns = list(dict.fromkeys(joint.holdout.RAW_COLUMNS+["new_cases"]))
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=columns, parse_dates=["date"])
    cfg, first_data = joint.make_data(raw, args.countries[0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    network = joint.native._load_common_original9_model(cfg, first_data)
    jax.config.update("jax_enable_x64", True)
    context = joint.native._make_context(network, first_data, cfg)
    lookback, substeps = context["raw_lookback"], context["n_substeps"]
    location, scale = np.asarray(first_data.norm_mean), np.asarray(first_data.norm_std)+1e-8
    weekday = jnp.asarray(6, dtype=jnp.int32)

    def flux(history, noise, population):
        future, clipped = context["simulate_one"](history, noise, weekday)
        intensity = population*jnp.maximum((history[-1, 0]-future[-1, 0])*network.norm_std[0], 0.)
        return intensity, clipped

    @eqx.filter_jit
    def step(histories, noise, population):
        def one(history, inputs):
            (center, zero_clips), derivative = jax.value_and_grad(flux, argnums=1, has_aux=True)(history, jnp.zeros_like(inputs), population)
            intensity, clips = flux(history, inputs, population)
            return center, jnp.sum(derivative**2), intensity, clips, zero_clips
        return jax.vmap(one)(histories, noise)

    original_predictions = pd.read_csv(HERE/"results/neural_weekly_forecast/predictions.csv", parse_dates=["report_date", "anchor"])
    globals_, components, check_rows, floors, observations = [], [], [], [], []

    def compare_family(country, model, method, observed_z, reference_z, auxiliary=None):
        target = {key: float(value[0]) for key, value in features(observed_z[None]).items()}
        arrays = features(reference_z)
        absolute, absolute_rows = summarize_features(country, model, method, target, arrays, upper=UPPER)
        tail, tail_rows = compare(country, model, method, target, arrays, upper=UPPER)
        globals_.append(dict(country=country, model=model, method=method, auxiliary_randomization=auxiliary,
                             absolute_global_rank=absolute["global_reference_rank"],
                             absolute_dominant_feature=absolute["dominant_feature"],
                             tail_global_rank=tail["tail_global_reference_rank"],
                             tail_dominant_feature=tail["dominant_feature"], **target))
        for first, second in zip(absolute_rows, tail_rows):
            components.append(dict(**first, auxiliary_randomization=auxiliary,
                                   lower_reference_rank=second["lower_reference_rank"],
                                   upper_reference_rank=second["upper_reference_rank"],
                                   tail_max_adjusted_reference_rank=second["tail_max_adjusted_reference_rank"]))

    for country_index, country in enumerate(args.countries):
        _, data = (cfg, first_data) if country_index == 0 else joint.make_data(raw, country)
        frame = data.val_features_df
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        population = float(source.population.dropna().iloc[0])
        predicted = original_predictions[original_predictions.country.eq(country)].sort_values("report_date")
        report_dates = pd.DatetimeIndex(predicted.report_date)
        anchor = predicted.anchor.iloc[0]
        position = frame.index.get_loc(anchor)
        initial_history = frame.iloc[position-lookback+1:position+1].to_numpy()
        decoded = initial_history[-1]*scale+location
        initial_raw = np.array([decoded[0], np.exp(decoded[1])])
        initial_report = float(source.at[anchor, "new_cases"])
        observed_counts = source.loc[report_dates, "new_cases"].to_numpy()
        history = initial_history[None]
        raw_state = initial_raw[None]
        previous = np.array([initial_report])
        actual_centers, actual_tangent, replay_days = [], [], []
        for count in observed_counts:
            padded = np.repeat(history, args.batch, axis=0)
            values = step(jnp.asarray(padded), jnp.zeros((args.batch, 7, substeps)), jnp.asarray(population))
            actual_centers.append(float(values[0][0])); actual_tangent.append(float(values[1][0]))
            history, raw_state, visible = advance(history, raw_state, previous, np.array([count]), population, location, scale)
            replay_days.append(visible[0]); previous = np.array([count])
        actual_centers, actual_tangent = np.asarray(actual_centers), np.asarray(actual_tangent)
        future_dates = pd.date_range(anchor+pd.Timedelta(days=1), report_dates[-1])
        observed_logged = frame.loc[future_dates].to_numpy()*scale+location
        observed_physical = np.column_stack([observed_logged[:, 0], np.exp(observed_logged[:, 1])])
        replay_error = float(np.max(abs(np.concatenate(replay_days)-observed_physical)))
        center_error = float(np.max(abs(actual_centers-predicted.zero_noise_intensity.to_numpy())/np.maximum(actual_centers, 1.)))
        tangent_error = float(np.max(abs(actual_tangent-predicted.tangent_latent_variance.to_numpy())/np.maximum(actual_tangent, 1.)))
        if max(replay_error, center_error, tangent_error) > 1e-8:
            raise AssertionError("Actual path replay changed its causal forecast histories, centers or tangent scales.")
        for model_name, (amplitude, phi) in models.items():
            began = time.monotonic()
            counts = np.empty((args.paths, len(report_dates)))
            centers = np.empty_like(counts)
            variances = np.empty_like(counts)
            latent_clips, zero_clips = np.zeros(args.paths, dtype=int), np.zeros(args.paths, dtype=int)
            reconstruction_clips = np.zeros(args.paths, dtype=int)
            first_daily = []
            rng = np.random.default_rng(joint.native._country_seed(args.seed, country, model_name+"-complete-paths"))
            for start in range(0, args.paths, args.batch):
                n = min(args.batch, args.paths-start)
                # A complete fixed-size batch also avoids repeated JIT compilation.
                history = np.repeat(initial_history[None], args.batch, axis=0)
                raw_state = np.repeat(initial_raw[None], args.batch, axis=0)
                previous = np.full(args.batch, initial_report)
                for j in range(len(report_dates)):
                    noise = jnp.asarray(rng.standard_normal((args.batch, 7, substeps)))
                    center, tangent_variance, intensity, clipped, deterministic_clipped = [np.asarray(x) for x in step(jnp.asarray(history), noise, jnp.asarray(population))]
                    rate = amplitude*intensity
                    generated = rng.poisson(rate) if phi == 0 else rng.negative_binomial(1/phi, 1/(1+phi*rate))
                    counts[start:start+n, j] = generated[:n]
                    centers[start:start+n, j] = center[:n]
                    variances[start:start+n, j] = tangent_variance[:n]
                    latent_clips[start:start+n] += clipped[:n]
                    zero_clips[start:start+n] += deterministic_clipped[:n]
                    history, raw_state, visible = advance(history, raw_state, previous, generated, population, location, scale)
                    reconstruction_clips[start:start+n] += np.any(raw_state[:n] != np.clip(raw_state[:n], [1e-6, 1e-8], [1-1e-6, 1-1e-8]), axis=1)
                    if start == 0:
                        first_daily.append(visible[:min(32, n)].copy())
                    previous = generated
                if (start+n) % 1024 == 0 or start+n == args.paths:
                    print(f"{country} {model_name}: {start+n}/{args.paths} complete report paths, {time.monotonic()-began:.1f}s", flush=True)
            previous_six = source.loc[pd.date_range(anchor-pd.Timedelta(days=5), periods=6), "new_cases"].to_numpy()
            replay, _ = reconstruct(future_dates, counts[:min(32, args.paths)], previous_six, initial_raw, population)
            reference_replay_error = float(np.max(abs(replay-np.concatenate(first_daily, axis=1))))
            if reference_replay_error > 1e-11:
                raise AssertionError("Sequential simulated histories do not match full report reconstruction.")
            for method in ("report_only", "tangent"):
                for floor in FLOORS:
                    observed_z, observed_floor = standardized(observed_counts, actual_centers, actual_tangent, amplitude, phi, method, floor)
                    reference_z, reference_floor = standardized(counts, centers, variances, amplitude, phi, method, floor)
                    label = f"{method}_floor_{floor:g}"
                    compare_family(country, model_name, label, observed_z, reference_z)
                    floors.append(dict(country=country, model=model_name, method=label,
                                       observed_floored_reports=int(observed_floor.sum()),
                                       reference_floored_report_fraction=float(reference_floor.mean()),
                                       reference_paths_with_floor=float(np.mean(np.any(reference_floor, axis=1)))))
                    for date, value in zip(report_dates, observed_z):
                        observations.append(dict(country=country, model=model_name, method=label, date=str(date.date()), standardized_residual=float(value)))
            quantile_file = (HERE/f"results/neural_weekly_forecast/{country}.npz" if model_name == "poisson" else
                             HERE/f"results/neural_report_noise_4096/{country}_observation_fit_before_first_window.npz")
            with np.load(quantile_file) as saved:
                quantiles = saved["randomized_normal_residuals"]
            for auxiliary, z in enumerate(quantiles):
                normal_rng = np.random.default_rng(joint.native._country_seed(args.seed+auxiliary, country, model_name+"-quantile-features"))
                reference_normal = normal_rng.standard_normal((args.paths, len(report_dates)))
                compare_family(country, model_name, "sequential_quantile_benchmark", z, reference_normal, auxiliary)
            check_rows.append(dict(country=country, model=model_name, reports=len(report_dates),
                                   actual_reconstruction_error=replay_error, actual_center_relative_error=center_error,
                                   actual_tangent_relative_error=tangent_error, reference_reconstruction_error=reference_replay_error,
                                   latent_paths_with_clipping=int(np.sum(latent_clips > 0)),
                                   zero_paths_with_clipping=int(np.sum(zero_clips > 0)),
                                   reconstructed_paths_with_sunday_clipping=int(np.sum(reconstruction_clips > 0)),
                                   elapsed_seconds=time.monotonic()-began))
            np.savez_compressed(out/f"{country}_{model_name}.npz", observed_counts=observed_counts,
                                observed_latent_centers=actual_centers, observed_tangent_variances=actual_tangent,
                                reference_counts=counts, reference_latent_centers=centers,
                                reference_tangent_variances=variances, report_dates=report_dates.strftime("%Y-%m-%d").to_numpy(dtype="U10"))
            for name, values in (("global_comparison", globals_), ("feature_comparison", components),
                                 ("checks", check_rows), ("variance_floors", floors), ("observed_residuals", observations)):
                pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
    print(pd.DataFrame(globals_).query("method == 'tangent_floor_1'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", default=list(joint.WINDOWS))
    parser.add_argument("--paths", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026100839)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/neural_report_paths")
    main(parser.parse_args())

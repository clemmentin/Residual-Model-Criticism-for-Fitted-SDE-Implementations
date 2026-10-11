"""Estimate extra report noise around the unchanged neural SIR forecasts.

At each original training-country history simulate the same seven-day
forecast intensity L as in neural_weekly_forecast.py. Fit only two observation
coefficients in C|L ~ NB(mean=a*L, variance=a*L+phi*(a*L)^2). Approximate its
conditional mixture likelihood by the fixed simulated intensity bank.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize, root
from scipy.special import betaln, digamma, logsumexp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"experiments/sir_joint_residuals"))
import run as joint
import jax
import jax.numpy as jnp
import equinox as eqx
from audit_data import TRAIN
from neural_weekly_forecast import randomized_forecast_residuals
from weekly_reference import report_features
from tail_comparison import compare


def training_forecasts(args, out):
    columns = list(dict.fromkeys(joint.holdout.RAW_COLUMNS+["new_cases"]))
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=columns, parse_dates=["date"])
    cfg, first_data = joint.make_data(raw, TRAIN[0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    network = joint.native._load_common_original9_model(cfg, first_data)
    jax.config.update("jax_enable_x64", True)
    context = joint.native._make_context(network, first_data, cfg)
    lookback, substeps = context["raw_lookback"], context["n_substeps"]
    weekday = jnp.asarray(6, dtype=jnp.int32)

    @eqx.filter_jit
    def ensemble(history, noise, population):
        def forecast(one):
            future, clips = context["simulate_one"](history, one, weekday)
            loss = (history[-1, 0]-future[-1, 0])*network.norm_std[0]
            return population*jnp.maximum(loss, 0.), clips
        return jax.vmap(forecast)(noise)

    requested = pd.read_csv(HERE/"results/weekly_reference/training_predictors.csv", parse_dates=["date"])
    rows, omitted, banks = [], [], []
    for country_index, country in enumerate(TRAIN):
        began = time.monotonic()
        _, data = (cfg, first_data) if country_index == 0 else joint.make_data(raw, country)
        frame = data.val_features_df
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        population = float(source.population.dropna().iloc[0])
        for report_date in requested[requested.country.eq(country)].date:
            anchor = report_date-pd.Timedelta(days=7)
            if anchor not in frame.index or frame.index.get_loc(anchor) < lookback-1:
                omitted.append(dict(country=country, date=str(report_date.date()),
                                    reason="No full preceding-Sunday control history inside the retained training block."))
                continue
            position = frame.index.get_loc(anchor)
            history = jnp.asarray(frame.iloc[position-lookback+1:position+1].to_numpy())
            observed = float(source.at[report_date, "new_cases"])
            if observed < 0 or observed != round(observed):
                raise ValueError("A training report is not a nonnegative integer.")
            rng = np.random.default_rng(joint.native._country_seed(args.seed, country, str(report_date.date())))
            values = np.empty(args.paths)
            clipped = 0
            for start in range(0, args.paths, args.batch):
                n = min(args.batch, args.paths-start)
                noise = rng.standard_normal((args.batch, 7, substeps))
                rate, clips = ensemble(history, jnp.asarray(noise), population)
                values[start:start+n] = np.asarray(rate)[:n]
                clipped += int(np.sum(np.asarray(clips)[:n] > 0))
            rows.append(dict(country=country, date=str(report_date.date()), anchor=str(anchor.date()),
                             cases=int(observed), intensity_mean=float(values.mean()),
                             intensity_variance=float(values.var(ddof=1)),
                             zero_intensity_paths=int(np.sum(values == 0)), clipped_latent_paths=clipped))
            banks.append(values)
        print(f"{country}: {sum(row['country'] == country for row in rows)} training reports, {time.monotonic()-began:.1f}s", flush=True)
    frame, bank = pd.DataFrame(rows), np.asarray(banks)
    frame.to_csv(out/"training_forecasts.csv", index=False)
    pd.DataFrame(omitted, columns=["country", "date", "reason"]).to_csv(out/"omitted_histories.csv", index=False)
    np.savez_compressed(out/"training_intensities.npz", intensity=bank)
    return frame, bank


def fit_mixture(counts, intensities):
    counts = np.asarray(counts)[:, None]
    intensities = np.asarray(intensities)
    unsupported = (counts[:, 0] > 0)&np.all(intensities == 0, axis=1)
    if np.any(unsupported):
        raise ValueError(f"{int(unsupported.sum())} positive reports have only zero intensities in the fixed simulation bank. Do not silently add an offset or discard them.")

    def objective(par):
        amplitude, phi = np.exp(par)
        mean = amplitude*intensities
        r = 1/phi
        with np.errstate(divide="ignore", invalid="ignore"):
            count_term = np.where(counts == 0, 0., counts*np.log1p(r/mean))
        log_probability = (-betaln(r, counts+1)-np.log(counts+r)-r*np.log1p(mean/r)-count_term)
        log_total = logsumexp(log_probability, axis=1)
        posterior_weight = np.exp(log_probability-log_total[:, None])
        derivative_log_mean = r*(counts-mean)/(r+mean)
        derivative_r = (digamma(counts+r)-digamma(r)-np.log1p(mean/r)+1-(r+counts)/(r+mean))
        gradient = np.array([-np.sum(posterior_weight*derivative_log_mean),
                              r*np.sum(posterior_weight*derivative_r)])/len(counts)
        value = -float(np.mean(log_total-np.log(intensities.shape[1])))
        return value, gradient

    start = np.log([float(counts.sum()/intensities.mean(axis=1).sum()), .2])
    gradient = objective(start)[1]
    numerical = np.array([(objective(start+np.eye(2)[j]*1e-5)[0]-objective(start-np.eye(2)[j]*1e-5)[0])/2e-5
                          for j in range(2)])
    if not np.allclose(gradient, numerical, rtol=2e-4, atol=2e-5):
        raise AssertionError("The report mixture likelihood gradient disagrees with finite differences.")
    gradient_check_error = float(np.max(abs(gradient-numerical)))
    bounds = [(-5., 5.), (-12., 4.)]
    result = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000, "maxls": 50})
    if not result.success or np.max(abs(result.jac)) > 2e-6:
        refined = root(lambda par: objective(par)[1], result.x)
        value, gradient = objective(refined.x)
        inside = all(lo < x < hi for x, (lo, hi) in zip(refined.x, bounds))
        if inside and np.isfinite(value) and value <= result.fun+1e-8 and np.max(abs(gradient)) < 1e-6:
            result.x, result.fun, result.jac = refined.x, value, gradient
            result.success = True
            result.message = "L-BFGS-B followed by score-equation refinement; average score below 1e-6"
    near_boundary = [bool(min(abs(value-lo), abs(value-hi)) < 1e-5) for value, (lo, hi) in zip(result.x, bounds)]
    projected_gradient = result.jac.copy()
    for j, ((lo, hi), value) in enumerate(zip(bounds, result.x)):
        if (value <= lo+1e-5 and projected_gradient[j] > 0) or (value >= hi-1e-5 and projected_gradient[j] < 0):
            projected_gradient[j] = 0.
    if not result.success or np.max(abs(projected_gradient)) > 2e-6:
        raise RuntimeError(f"Mixture likelihood optimization incomplete: {result.message}; gradient={result.jac}")
    return dict(amplitude=float(np.exp(result.x[0])), phi=float(np.exp(result.x[1])),
                average_negative_log_likelihood=float(result.fun), training_reports=len(counts),
                intensity_simulations_per_report=intensities.shape[1],
                average_gradient_max_abs=float(np.max(abs(projected_gradient))),
                gradient_check_max_abs=gradient_check_error,
                amplitude_at_bound=near_boundary[0], phi_at_bound=near_boundary[1], optimization_message=str(result.message))


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(seed=args.seed, training_intensities_per_report=args.paths, batch=args.batch,
                    training_countries=TRAIN, windows=joint.WINDOWS, model_checkpoint=str(joint.MODEL.relative_to(ROOT)),
                    observation_law="C|L ~ NB(mean=a*L, variance=a*L+phi*(a*L)^2), where L is the fixed neural SIR seven-day susceptible loss times population. No count offset is added.",
                    fitting="Maximize the conditional report mixture likelihood using a fixed Monte Carlo intensity bank. Fit only log amplitude and log report dispersion. Preserve all available reports, including zero reports and poor predictions; omit only missing preceding-Sunday histories.",
                    parameter_bounds_log=[[-5, 5], [-12, 4]],
                    periods="All original training-country report dates, and observation-coefficient fitting restricted to dates before 2021-01-01. The neural checkpoint always uses its original training scope, including later dates; the latter fit is not fully chronological validation.",
                    numerical_check="Refit each period using the two halves of the same latent simulation bank to assess finite integration effects. These are not independent data fits or confidence intervals.",
                    target_evaluation="Reuse the 9,999 saved latent intensity draws at each actual target history, with fresh NB observations. Apply the same randomized sequential rank residuals and three fixed features as neural_weekly_forecast.py.",
                    scope="A new two-parameter observation layer around an unchanged fitted network. The dispersion can absorb errors in forecast means and unmodeled reporting; it is not identified as biological or pure measurement noise. Fitting effects and model selection are not removed by conditional reference simulation.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    if args.reuse_training:
        training = pd.read_csv(out/"training_forecasts.csv")
        with np.load(out/"training_intensities.npz") as saved:
            bank = saved["intensity"]
        if bank.shape != (len(training), args.paths):
            raise ValueError("Cached training bank dimensions do not match the requested run.")
    else:
        training, bank = training_forecasts(args, out)
    selected_periods = dict(all_training_dates=np.ones(len(training), dtype=bool),
                            observation_fit_before_first_window=pd.to_datetime(training.date) < pd.Timestamp("2021-01-01"))
    fits, integration = {}, []
    for period, selected in selected_periods.items():
        counts, values = training.loc[selected, "cases"].to_numpy(), bank[selected]
        fits[period] = fit_mixture(counts, values)
        # Keep each completed fit even if a later numerical split needs repair.
        (out/"fits.json").write_text(json.dumps(fits, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(dict(period=period, fit=fits[period])), flush=True)
        for split, part in enumerate(np.array_split(values, 2, axis=1)):
            integration.append(dict(period=period, simulation_half=split+1, **fit_mixture(counts, part)))
    (out/"fits.json").write_text(json.dumps(fits, indent=2)+"\n", encoding="utf-8")
    pd.DataFrame(integration).to_csv(out/"integration_split_fits.csv", index=False)
    original = HERE/"results/neural_weekly_forecast"
    old_predictions = pd.read_csv(original/"predictions.csv")
    prediction_rows, global_rows, feature_rows = [], [], []
    for country in joint.WINDOWS:
        with np.load(original/f"{country}.npz") as saved:
            intensity, observed, dates = saved["reference_intensities"], saved["observed_counts"], saved["report_dates"]
        old = old_predictions[old_predictions.country.eq(country)].set_index("report_date").loc[dates]
        for period, fit in fits.items():
            amplitude, phi = fit["amplitude"], fit["phi"]
            means = amplitude*intensity
            rng = np.random.default_rng(joint.native._country_seed(args.seed, country, period))
            references = rng.negative_binomial(1/phi, 1/(1+phi*means))
            mean = means.mean(axis=1)
            propagated = means.var(axis=1, ddof=1)
            reporting = mean+phi*(means**2).mean(axis=1)
            total = propagated+reporting
            lower, upper = np.quantile(references, [.025, .975], axis=1)
            for j, date in enumerate(dates):
                prediction_rows.append(dict(country=country, period=period, report_date=str(date), observed_count=int(observed[j]),
                                            reference_mean=float(mean[j]), propagated_variance=float(propagated[j]),
                                            reporting_variance=float(reporting[j]), total_variance=float(total[j]),
                                            total_to_reporting_variance=float(total[j]/reporting[j]),
                                            propagation_fraction=float(propagated[j]/total[j]),
                                            lower_95=float(lower[j]), upper_95=float(upper[j]),
                                            inside_95=bool(lower[j] <= observed[j] <= upper[j]),
                                            zero_latent_center=float(amplitude*old.zero_noise_intensity.iloc[j]),
                                            mean_center_energy=float((observed[j]-mean[j])**2/total[j])))
            innovations = []
            for auxiliary in range(4):
                auxiliary_rng = np.random.default_rng(joint.native._country_seed(args.seed+auxiliary, country, period+"-ranks"))
                z, _, _ = randomized_forecast_residuals(observed, references, auxiliary_rng)
                innovations.append(z)
                null_rng = np.random.default_rng(joint.native._country_seed(args.seed+auxiliary, country, "weekly-neural-noise-score"))
                null_z = null_rng.standard_normal((10000, len(observed)))
                target = {key: float(value[0]) for key, value in report_features(z[None]).items()}
                summary, rows = compare(country, period, "sequential_forecast_ranks", target, report_features(null_z))
                summary.update(period=period, auxiliary_randomization=auxiliary, **target)
                global_rows.append(summary)
                for row in rows:
                    row.update(period=period, auxiliary_randomization=auxiliary)
                feature_rows.extend(rows)
            np.savez_compressed(out/f"{country}_{period}.npz", reference_counts=references, observed_counts=observed,
                                randomized_normal_residuals=np.asarray(innovations), report_dates=dates)
    pd.DataFrame(prediction_rows).to_csv(out/"predictions.csv", index=False)
    pd.DataFrame(global_rows).to_csv(out/"global_comparison.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(out/"feature_comparison.csv", index=False)
    print(pd.DataFrame(global_rows).query("auxiliary_randomization == 0").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=512)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026100829)
    parser.add_argument("--reuse-training", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/neural_report_noise")
    main(parser.parse_args())

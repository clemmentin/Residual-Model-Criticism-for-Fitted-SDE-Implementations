"""Exploratory report models matched to the archived weekly observation map.

Compare a previous-report mean with a mean based on the existing fitted SIR
zero-noise one-day infection flow. Fit only a common amplitude and NB dispersion
on the original nine countries. This is a new working report model, not a refit
of a latent neural SDE or a model of all reporting mechanisms.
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
from scipy.special import betaln, digamma

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"experiments/sir_joint_residuals"))
import run as joint
import jax
import jax.numpy as jnp
import equinox as eqx
from observation import DECAY, reconstruct
from audit_data import TRAIN, WINDOWS


def fit_nb(observed, base):
    observed, base = np.asarray(observed), np.asarray(base)
    def objective(par):
        amplitude, phi = np.exp(par)
        mean = amplitude*base
        r = 1/phi
        log1p = np.log1p(mean/r)
        # The beta identity avoids subtracting large log-gamma values for
        # million-case reports; log1p avoids cancellation in the count term.
        log_probability = (-betaln(r, observed+1)-np.log(observed+r)
                           -r*log1p-observed*np.log1p(r/mean))
        derivative_log_mean = r*(observed-mean)/(r+mean)
        derivative_r = digamma(observed+r)-digamma(r)-log1p+1-(r+observed)/(r+mean)
        return -float(log_probability.sum()), np.array([-derivative_log_mean.sum(), r*derivative_r.sum()])
    start = np.log([observed.sum()/base.sum(), .2])
    check_point = start+np.array([.03, -.02])
    gradient = objective(check_point)[1]
    numerical = np.array([(objective(check_point+np.eye(2)[j]*1e-5)[0]-
                           objective(check_point-np.eye(2)[j]*1e-5)[0])/2e-5 for j in range(2)])
    if not np.allclose(gradient, numerical, rtol=2e-4, atol=.02):
        raise AssertionError("NB likelihood gradient disagrees with numerical differentiation.")
    result = minimize(objective, start, jac=True, method="L-BFGS-B",
                      bounds=[(-5, 5), (-8, 4)], options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 1000, "maxls": 50})
    if not result.success or np.max(abs(result.jac))/len(observed) > 1e-6:
        # A large-count likelihood can stop changing before its score is
        # sufficiently close to zero. Refine the same stationary equations.
        refined = root(lambda par: objective(par)[1], result.x)
        value, score = objective(refined.x)
        if not refined.success or value > result.fun+1e-4 or np.max(abs(score))/len(observed) > 1e-7:
            raise RuntimeError(f"NB score refinement failed: {refined.message}; score={score}")
        result.x, result.fun, result.jac = refined.x, value, score
        result.success, result.message = True, "L-BFGS-B followed by solving the likelihood score"
    if not result.success:
        raise RuntimeError(f"{result.message}; coefficients={result.x}, gradient={result.jac}")
    amplitude, phi = np.exp(result.x)
    if np.max(abs(result.jac))/len(observed) > 1e-6:
        raise RuntimeError("The average likelihood gradient is still material.")
    return dict(amplitude=float(amplitude), phi=float(phi), negative_log_likelihood=float(result.fun),
                gradient_max_abs=float(np.max(abs(result.jac))), training_reports=len(observed),
                optimization_message=str(result.message), gradient_check_max_abs=float(np.max(abs(gradient-numerical))))


def correlation_rows(values):
    left, right = values[:, :-1], values[:, 1:]
    left = left-left.mean(axis=1, keepdims=True)
    right = right-right.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(left**2, axis=1)*np.sum(right**2, axis=1))
    return np.divide(np.sum(left*right, axis=1), denominator,
                     out=np.zeros(len(values)), where=denominator > 1e-20)


def report_features(residuals):
    return dict(mean=residuals.mean(axis=1), energy=(residuals**2).mean(axis=1),
                energy_lag1=correlation_rows(residuals**2))


def summarize_features(country, model, family, observed, simulated, upper=()):
    names = list(observed)
    matrix = np.column_stack([simulated[name] for name in names])
    target = np.array([observed[name] for name in names])
    pilot, reference = matrix[::2], matrix[1::2]
    center = np.median(pilot, axis=0)
    scale = np.std(pilot, axis=0, ddof=1)
    if np.any(scale <= 1e-12):
        raise ValueError(f"Degenerate feature scale: {country}, {model}, {family}")
    target_score = abs(target-center)/scale
    reference_score = abs(reference-center)/scale
    for j, name in enumerate(names):
        if name in upper:
            target_score[j] = max((target[j]-center[j])/scale[j], 0.)
            reference_score[:, j] = np.maximum((reference[:, j]-center[j])/scale[j], 0.)
    global_reference = reference_score.max(axis=1)
    target_max = float(target_score.max())
    summary = dict(country=country, model=model, family=family,
                   global_reference_rank=joint.rank(target_max, global_reference),
                   dominant_feature=names[int(np.argmax(target_score))], observed_score=target_max)
    rows = []
    for j, name in enumerate(names):
        rows.append(dict(country=country, model=model, family=family, feature=name,
                         observed=float(target[j]), reference_q025=float(np.quantile(reference[:, j], .025)),
                         reference_median=float(np.median(reference[:, j])),
                         reference_q975=float(np.quantile(reference[:, j], .975)),
                         component_reference_rank=joint.rank(float(target_score[j]), reference_score[:, j]),
                         max_adjusted_reference_rank=joint.rank(float(target_score[j]), global_reference)))
    return summary, rows


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(joint.holdout.RAW_COLUMNS+["new_cases"]))
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=columns, parse_dates=["date"])
    cfg, first_data = joint.make_data(raw, TRAIN[0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    network = joint.native._load_common_original9_model(cfg, first_data)
    jax.config.update("jax_enable_x64", True)
    context = joint.native._make_context(network, first_data, cfg)
    scale = np.asarray(first_data.norm_std)+1e-8
    location = np.asarray(first_data.norm_mean)
    lookback = context["raw_lookback"]

    @eqx.filter_jit
    def sir_means(histories, population):
        def one(history):
            control = context["control_vector"](history, jnp.asarray(5, dtype=jnp.int32))
            predicted = context["transition_terms"](history[-1], control)[0]
            physical_loss = (history[-1, 0]-predicted[0])*network.norm_std[0]
            return 7*population*jnp.maximum(physical_loss, 0.)+1.
        return jax.vmap(one)(histories)

    def base_sir(histories, population):
        result = []
        for begin in range(0, len(histories), args.batch):
            part = histories[begin:begin+args.batch]
            n = len(part)
            if n < args.batch:
                part = np.concatenate([part, np.repeat(part[-1:], args.batch-n, axis=0)])
            result.append(np.asarray(sir_means(jnp.asarray(part), population))[:n])
        return np.concatenate(result)

    @eqx.filter_jit
    def old_I_residuals(initial_history, futures, weekday):
        return jax.vmap(lambda future: context["evaluate_future"](initial_history, future, weekday)[0])(futures)

    training_rows = []
    for country in TRAIN:
        _, data = joint.make_data(raw, country)
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        frame = data.val_features_df
        population = float(source.population.dropna().iloc[0])
        histories, rows = [], []
        for position, day in enumerate(frame.index):
            if day.weekday() != 6 or position < lookback:
                continue
            count = source.at[day, "new_cases"]
            previous_date = day-pd.Timedelta(days=7)
            previous = source.at[previous_date, "new_cases"] if previous_date in source.index else np.nan
            if not np.isfinite(count) or not np.isfinite(previous):
                continue
            histories.append(frame.iloc[position-lookback:position].to_numpy())
            rows.append(dict(country=country, date=str(day.date()), cases=float(count),
                             previous_cases=float(previous), persistence_mean=float(previous+1.)))
        if not rows:
            raise ValueError(f"No usable training reports for {country}.")
        means = base_sir(np.asarray(histories), population)
        for row, mean in zip(rows, means):
            row["sir_mean"] = float(mean)
        training_rows.extend(rows)
    training = pd.DataFrame(training_rows)
    training.to_csv(out/"training_predictors.csv", index=False)
    fits = {name: fit_nb(training.cases, training[f"{name}_mean"]) for name in ("persistence", "sir")}
    (out/"fits.json").write_text(json.dumps(fits, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(training_rows=len(training), fits=fits)), flush=True)
    settings = dict(seed=args.seed, paths=args.paths, training_countries=TRAIN,
                    target_windows=WINDOWS, model_checkpoint=str(joint.MODEL.relative_to(ROOT)),
                    report_law="On Sundays draw an NB report with mean amplitude*base and variance mean+phi*mean^2. Other raw report days are zero. Seven-day smoothed rate is round(report/7,2).",
                    sir_base="Seven times the fixed SIR zero-noise one-day loss of S from Saturday history, times population, plus one case.",
                    persistence_base="Previous Sunday's reported cases plus one case.",
                    one_case_offset="Fixed before fitting, permits positive reports after a zero mean or previous zero report; it is part of both working model definitions.",
                    fitting="Two NB likelihood parameters per model on the same available original-nine-country weekly reports. Retained neural parameters are unchanged; missing weekly targets or predecessors are omitted rather than imputed.",
                    reconstruction="Same 28-day I recursion and cumulative S as observed proxies. Keep the unbounded accumulator for the next update; clip only the state supplied to normalization and the predictor, as in sir_data.py. Saturday prediction uses only states preceding the new report.",
                    scoring="Three weekly-report features: mean standardized residual, mean energy, lag-one energy correlation. Separately reuse the six original infection-residual features against the new report-generated reference law.",
                    scope="Exploratory new working report models, not a refit or validation of a latent neural SDE. Reference ranks condition on fitted parameters; repeated-fit calibration is not established.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    summaries, feature_rows, observed_reports, checks = [], [], [], []
    for country in WINDOWS:
        _, data = joint.make_data(raw, country)
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        frame = data.val_features_df
        start = frame.index.get_loc(pd.Timestamp(WINDOWS[country]))
        dates = pd.date_range(pd.Timestamp(WINDOWS[country])+pd.Timedelta(days=1), periods=60)
        initial_history = frame.iloc[start-lookback+1:start+1].to_numpy()
        population = float(source.population.dropna().iloc[0])
        initial_q = float(source.at[pd.Timestamp(WINDOWS[country]), "new_cases_smoothed"])
        sunday_indices = np.flatnonzero(dates.dayofweek == 6)
        actual_counts = source.loc[dates[dates.dayofweek == 6], "new_cases"].to_numpy(float)
        observed_histories = np.asarray([frame.iloc[start+offset-lookback+1:start+offset+1].to_numpy()
                                        for offset in sunday_indices])
        observed_sir_base = base_sir(observed_histories, population)
        previous_counts = np.r_[np.rint(7*initial_q), actual_counts[:-1]]
        # Independently replay the observed reports through the sequential
        # update used for simulation, including Saturday forecast histories.
        replay_history = initial_history.copy()
        current_physical = initial_history[-1]*scale+location
        replay_S, replay_I = current_physical[0], np.exp(current_physical[1])
        replay_q = initial_q
        replay_states, replay_forecasts = [], []
        report_index = 0
        for day in dates:
            if day.weekday() == 6:
                replay_forecasts.append(base_sir(replay_history[None], population)[0])
                replay_q = round(float(actual_counts[report_index])/7., 2)
                report_index += 1
            replay_S = replay_S-replay_q/population
            replay_I = DECAY*replay_I+replay_q/population
            point = (np.array([np.clip(replay_S, 1e-6, 1-1e-6),
                               np.log(np.clip(replay_I, 1e-8, 1-1e-8))])-location)/scale
            replay_states.append(point)
            replay_history = np.concatenate([replay_history[1:], point[None]])
        state_error = float(np.max(abs(np.asarray(replay_states)-frame.loc[dates].to_numpy())))
        forecast_relative_error = float(np.max(abs(np.asarray(replay_forecasts)-observed_sir_base)/observed_sir_base))
        if state_error > 1e-11 or forecast_relative_error > 1e-9:
            raise AssertionError("Sequential report reconstruction or causal forecast history disagrees with observed data.")
        with np.load(ROOT/f"experiments/sir_joint_residuals/results/{country}.npz") as saved:
            old_observed_z = joint.directions(saved["observed_residual"], saved["observed_covariance"])[0]
        for model_name, fit in fits.items():
            began = time.monotonic()
            amplitude, phi = fit["amplitude"], fit["phi"]
            rng = np.random.default_rng(joint.native._country_seed(args.seed, country, f"weekly-{model_name}"))
            histories = np.repeat(initial_history[None], args.paths, axis=0)
            physical = initial_history[-1]*scale+location
            S = np.full(args.paths, physical[0])
            I = np.full(args.paths, np.exp(physical[1]))
            q = np.full(args.paths, initial_q)
            previous = np.full(args.paths, np.rint(7*initial_q))
            states = np.empty((args.paths, 60, 2))
            report_counts, report_means = [], []
            clipped = np.zeros(args.paths, dtype=int)
            for offset, day in enumerate(dates):
                if day.weekday() == 6:
                    base = previous+1. if model_name == "persistence" else base_sir(histories, population)
                    mean = amplitude*base
                    count = rng.negative_binomial(1/phi, (1/phi)/(1/phi+mean))
                    report_counts.append(count)
                    report_means.append(mean)
                    previous = count
                    q = np.round(count/7., 2)
                proposed_S = S-q/population
                proposed_I = DECAY*I+q/population
                clipped += ((proposed_S < 1e-6) | (proposed_S > 1-1e-6) |
                            (proposed_I < 1e-8) | (proposed_I > 1-1e-8))
                S, I = proposed_S, proposed_I
                visible_S = np.clip(S, 1e-6, 1-1e-6)
                visible_I = np.clip(I, 1e-8, 1-1e-8)
                state = (np.column_stack([visible_S, np.log(visible_I)])-location)/scale
                states[:, offset] = state
                histories = np.concatenate([histories[:, 1:], state[:, None]], axis=1)
            counts = np.column_stack(report_counts)
            means = np.column_stack(report_means)
            preceding_dates = pd.date_range(pd.Timestamp(WINDOWS[country])-pd.Timedelta(days=5), periods=6)
            preceding_raw = source.loc[preceding_dates, "new_cases"].to_numpy(float)
            reconstructed, _ = reconstruct(dates, counts, preceding_raw,
                                           [physical[0], np.exp(physical[1])], population)
            reconstructed[..., 1] = np.log(reconstructed[..., 1])
            reconstruction_error = float(np.max(abs((reconstructed-location)/scale-states)))
            if reconstruction_error > 1e-10:
                raise AssertionError("Simulated paths disagree with the direct archived-data reconstruction map.")
            standardized = (counts-means)/np.sqrt(means+phi*means**2)
            actual_base = previous_counts+1. if model_name == "persistence" else observed_sir_base
            actual_mean = amplitude*actual_base
            actual_z = (actual_counts-actual_mean)/np.sqrt(actual_mean+phi*actual_mean**2)
            checks.append(dict(country=country, model=model_name,
                               observed_state_replay_max_error=state_error,
                               observed_forecast_replay_max_relative_error=forecast_relative_error,
                               simulated_direct_reconstruction_max_error=reconstruction_error,
                               reference_standardized_mean=float(standardized.mean()),
                               reference_mean_energy=float(np.mean(standardized**2)),
                               reference_mean_energy_mc_se=float(np.std(np.mean(standardized**2, axis=1), ddof=1)/np.sqrt(args.paths)),
                               reference_path_clip_fraction=float(np.mean(clipped > 0))))
            for day, count, mean, z in zip(dates[dates.dayofweek == 6], actual_counts, actual_mean, actual_z):
                observed_reports.append(dict(country=country, model=model_name, date=str(day.date()),
                                             cases=float(count), predicted_mean=float(mean), standardized_residual=float(z)))
            observed_features = {key: float(value[0]) for key, value in report_features(actual_z[None]).items()}
            summary, details = summarize_features(country, model_name, "weekly_reports", observed_features, report_features(standardized))
            summary["reference_path_clip_fraction"] = float(np.mean(clipped > 0))
            summaries.append(summary); feature_rows.extend(details)
            null_old_z = []
            weekday = jnp.asarray(pd.Timestamp(WINDOWS[country]).weekday(), dtype=jnp.int32)
            for begin in range(0, args.paths, args.batch):
                null_old_z.append(np.asarray(old_I_residuals(jnp.asarray(initial_history),
                                                            jnp.asarray(states[begin:begin+args.batch]), weekday)))
            null_old_z = np.concatenate(null_old_z)
            original_names = list(joint.native.PRIMARY_COMPONENTS)
            old_target = dict(zip(original_names, joint.ce_features(old_observed_z[None])[0]))
            old_reference = dict(zip(original_names, joint.ce_features(null_old_z).T))
            old_summary, old_details = summarize_features(country, model_name, "original_I_features", old_target, old_reference,
                upper=("martingale_I_max_abs_cum", "bracket_I_max_abs_cum"))
            summaries.append(old_summary); feature_rows.extend(old_details)
            np.savez_compressed(out/f"{country}_{model_name}.npz", reference_weekly_counts=counts,
                                reference_weekly_means=means, reference_weekly_z=standardized,
                                reference_old_I_z=null_old_z, observed_weekly_z=actual_z,
                                observed_weekly_counts=actual_counts, observed_weekly_means=actual_mean,
                                observed_old_I_z=old_observed_z, reference_states=states,
                                reference_clipped_days=clipped,
                                report_dates=dates[dates.dayofweek == 6].strftime("%Y-%m-%d").to_numpy(dtype="U10"))
            pd.DataFrame(summaries).to_csv(out/"global_comparison.csv", index=False)
            pd.DataFrame(feature_rows).to_csv(out/"feature_comparison.csv", index=False)
            pd.DataFrame(observed_reports).to_csv(out/"observed_weekly_reports.csv", index=False)
            pd.DataFrame(checks).to_csv(out/"numerical_checks.csv", index=False)
            print(json.dumps(dict(country=country, model=model_name, seconds=round(time.monotonic()-began, 1),
                                  report_summary=summary, original_I_summary=old_summary)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=250)
    parser.add_argument("--seed", type=int, default=2026100805)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/weekly_reference")
    main(parser.parse_args())

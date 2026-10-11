"""Separate recent trend from the choice of training period in report models.

One added mean predictor is the preceding weekly log growth. Two training
periods are fixed: all available original-nine-country reports, and reports
strictly before the earliest of the six existing target windows. Neither
period nor the added predictor is chosen by target ranks. Keep all reports.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize, root
from scipy.special import betaln, digamma
from scipy.stats import nbinom

from weekly_reference import fit_nb, report_features, summarize_features, ROOT, TRAIN, WINDOWS
from tail_comparison import compare

HERE = Path(__file__).resolve().parent
OLD = HERE/"results/weekly_reference"
CUTOFF = min(pd.Timestamp(day) for day in WINDOWS.values())


def fit_model(frame, model):
    if model == "persistence":
        fitted = fit_nb(frame.cases.to_numpy(), frame.previous_cases.to_numpy()+1.)
        fitted["growth_coefficient"] = 0.
        return fitted
    observed = frame.cases.to_numpy()
    offset = np.log(frame.previous_cases.to_numpy()+1.)
    growth = frame.previous_growth.to_numpy()

    def objective(par):
        log_mean = offset+par[0]+par[1]*growth
        mean = np.exp(log_mean)
        r = np.exp(-par[2])
        log_ratio = np.log1p(mean/r)
        probability = (-betaln(r, observed+1)-np.log(observed+r)
                       -r*log_ratio-observed*np.log1p(r/mean))
        log_mean_derivative = r*(observed-mean)/(r+mean)
        r_derivative = digamma(observed+r)-digamma(r)-log_ratio+1-(r+observed)/(r+mean)
        gradient = [-log_mean_derivative.sum(), -(log_mean_derivative*growth).sum(), r*r_derivative.sum()]
        return -float(probability.sum()), np.asarray(gradient)

    start = np.array([np.log(observed.sum()/(frame.previous_cases+1).sum()), .25, np.log(.2)])
    analytical = objective(start)[1]
    numerical = np.array([(objective(start+np.eye(3)[j]*1e-5)[0]-objective(start-np.eye(3)[j]*1e-5)[0])/2e-5
                          for j in range(3)])
    if not np.allclose(analytical, numerical, rtol=2e-4, atol=.03):
        raise AssertionError("Growth likelihood gradient differs from numerical differentiation.")
    result = minimize(objective, start, jac=True, method="L-BFGS-B",
                      bounds=[(-5, 5), (-2, 2), (-8, 4)],
                      options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 1000, "maxls": 50})
    if not result.success or np.max(abs(result.jac))/len(observed) > 1e-6:
        refined = root(lambda par: objective(par)[1], result.x)
        value, score = objective(refined.x)
        if not refined.success or value > result.fun+1e-4 or np.max(abs(score))/len(observed) > 1e-7:
            raise RuntimeError(f"Growth score refinement failed: {refined.message}; score={score}")
        result.x, result.fun, result.jac = refined.x, value, score
        result.success, result.message = True, "L-BFGS-B followed by solving the likelihood score"
    if not result.success or np.max(abs(result.jac))/len(observed) > 1e-6:
        raise RuntimeError(f"Incomplete growth fit: {result.message}, {result.jac}")
    if any(abs(value-limit) < 1e-5 for value, limits in zip(result.x, [(-5, 5), (-2, 2), (-8, 4)]) for limit in limits):
        raise RuntimeError("A fitted coefficient reached an optimization bound.")
    return dict(amplitude=float(np.exp(result.x[0])), growth_coefficient=float(result.x[1]),
                phi=float(np.exp(result.x[2])), negative_log_likelihood=float(result.fun),
                gradient_max_abs=float(np.max(abs(result.jac))), training_reports=len(observed),
                optimization_message=str(result.message), gradient_check_max_abs=float(np.max(abs(analytical-numerical))))


def conditional_mean(previous, earlier, fit):
    return fit["amplitude"]*(previous+1.)*np.exp(fit["growth_coefficient"]*np.log((previous+1.)/(earlier+1.)))


def prediction_rows(frame, fit):
    mean = conditional_mean(frame.previous_cases.to_numpy(), frame.two_weeks_ago.to_numpy(), fit)
    phi = fit["phi"]
    count = frame.cases.to_numpy()
    probability = 1/(1+phi*mean)
    lower, upper = nbinom.ppf(.025, 1/phi, probability), nbinom.ppf(.975, 1/phi, probability)
    rows = frame.copy()
    rows["predicted_mean"] = mean
    rows["standardized_residual"] = (count-mean)/np.sqrt(mean+phi*mean**2)
    rows["negative_log_probability"] = -nbinom.logpmf(count, 1/phi, probability)
    rows["lower_95"], rows["upper_95"] = lower, upper
    return rows


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=["iso_code", "date", "new_cases"], parse_dates=["date"])
    training = pd.read_csv(OLD/"training_predictors.csv", parse_dates=["date"])
    lagged = raw.rename(columns={"iso_code": "country", "new_cases": "two_weeks_ago"}).copy()
    lagged["date"] += pd.Timedelta(days=14)
    training = training.merge(lagged, on=["country", "date"], how="left")
    missing = int(training.two_weeks_ago.isna().sum())
    training = training.dropna(subset=["two_weeks_ago"]).copy()
    training["previous_growth"] = np.log((training.previous_cases+1)/(training.two_weeks_ago+1))
    periods = {"all_training_dates": training, "before_first_window": training[training.date < CUTOFF]}
    settings = dict(seed=args.seed, paths=args.paths, training_countries=TRAIN, target_windows=WINDOWS,
                    cutoff_exclusive=str(CUTOFF.date()), omitted_missing_second_lag=missing,
                    mean="a*(previous_count+1)*((previous_count+1)/(two_weeks_ago_count+1))**b; b=0 for persistence.",
                    law="NB conditional report variance mean+phi*mean^2; one causal Sunday report at a time.",
                    design="Two training periods, all available reports or only dates preceding the earliest original target window. Same reports across the two mean predictors within a period; no outlier deletion.",
                    validation="Leave one original training country out, fit on the other eight, then evaluate conditional log probabilities in the excluded country within the same date scope.",
                    target_scoring="Three weekly innovation features only. Keep absolute-median and exploratory equal-tail scores on independent even/odd reference split.",
                    scope="Exploratory report model comparison. These fits do not retrain the neural SIR model or prove repeated-fit calibration. Conditional predictive scores are descriptive sums over dependent reports.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")

    training["growth_group"] = pd.cut(training.previous_growth, [-np.inf, -.5, -.1, .1, .5, np.inf]).astype(str)
    training["next_log_growth"] = np.log((training.cases+1)/(training.previous_cases+1))
    training.to_csv(out/"training_predictors.csv", index=False)
    grouped = training.groupby("growth_group", observed=True).agg(reports=("cases", "size"),
                    next_log_growth_median=("next_log_growth", "median"))
    grouped.to_csv(out/"training_growth_groups.csv")

    fits, validation = {}, []
    old_fit = json.loads((OLD/"fits.json").read_text())["persistence"]
    for period, frame in periods.items():
        fits[period] = {}
        for model in ("persistence", "recent_growth"):
            fit = fit_model(frame, model)
            fits[period][model] = fit
            if period == "all_training_dates" and model == "persistence":
                if missing or not np.allclose([fit[key] for key in ("amplitude", "phi")],
                                             [old_fit[key] for key in ("amplitude", "phi")], rtol=2e-6):
                    raise AssertionError("All-date persistence fit no longer reproduces its saved result.")
            print(json.dumps(dict(period=period, model=model, fit=fit)), flush=True)
            for country in TRAIN:
                subset = frame[frame.country.ne(country)]
                country_fit = fit_model(subset, model)
                predicted = prediction_rows(frame[frame.country.eq(country)], country_fit)
                validation.append(dict(period=period, model=model, country=country,
                                       reports=len(predicted), total_nll=float(predicted.negative_log_probability.sum()),
                                       mean_nll=float(predicted.negative_log_probability.mean()),
                                       **{key: country_fit[key] for key in ("amplitude", "phi", "growth_coefficient")}))
    (out/"fits.json").write_text(json.dumps(fits, indent=2)+"\n", encoding="utf-8")
    pd.DataFrame(validation).to_csv(out/"country_validation.csv", index=False)

    predictive, globals_, components, tails, tail_components, checks = [], [], [], [], [], []
    for c, (country, start) in enumerate(WINDOWS.items()):
        source = raw[raw.iso_code.eq(country)].set_index("date").new_cases
        dates = pd.date_range(pd.Timestamp(start)+pd.Timedelta(days=1), periods=60)
        report_dates = dates[dates.weekday == 6]
        count = source.loc[report_dates].to_numpy()
        previous = source.loc[report_dates-pd.Timedelta(days=7)].to_numpy()
        earlier = source.loc[report_dates-pd.Timedelta(days=14)].to_numpy()
        target_frame = pd.DataFrame(dict(country=country, date=report_dates, cases=count,
                                         previous_cases=previous, two_weeks_ago=earlier))
        for p, (period, model_fits) in enumerate(fits.items()):
            for m, (model, fit) in enumerate(model_fits.items()):
                predicted = prediction_rows(target_frame, fit)
                predicted["period"], predicted["model"] = period, model
                predictive.append(predicted)
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, c, p, m]))
                last = np.full(args.paths, previous[0])
                before_last = np.full(args.paths, earlier[0])
                counts = np.empty((args.paths, len(count)))
                means = np.empty_like(counts)
                for j in range(len(count)):
                    mean = conditional_mean(last, before_last, fit)
                    generated = rng.negative_binomial(1/fit["phi"], 1/(1+fit["phi"]*mean))
                    counts[:, j], means[:, j] = generated, mean
                    before_last, last = last, generated
                z = (counts-means)/np.sqrt(means+fit["phi"]*means**2)
                actual_z = predicted.standardized_residual.to_numpy()
                observed = {key: float(values[0]) for key, values in report_features(actual_z[None]).items()}
                simulated = report_features(z)
                name = f"{period}_{model}"
                summary, rows = summarize_features(country, name, "weekly_reports", observed, simulated)
                summary["period"], summary["predictor"] = period, model
                globals_.append(summary)
                components.extend(rows)
                tail, tail_rows = compare(country, name, "weekly_reports", observed, simulated)
                tail["period"], tail["predictor"] = period, model
                tails.append(tail)
                tail_components.extend(tail_rows)
                checks.append(dict(country=country, period=period, model=model,
                                   reference_mean=float(z.mean()), reference_energy=float(np.mean(z*z)),
                                   reference_energy_mc_se=float(np.std(np.mean(z*z, axis=1), ddof=1)/np.sqrt(args.paths)),
                                   max_simulated_report=float(counts.max())))
                np.savez_compressed(out/f"{country}_{name}.npz", reference_counts=counts, reference_means=means,
                                    reference_z=z, observed_z=actual_z, observed_counts=count,
                                    report_dates=report_dates.strftime("%Y-%m-%d").to_numpy(dtype="U10"))

    pd.concat(predictive, ignore_index=True).to_csv(out/"predictive_reports.csv", index=False)
    for name, rows in [("global_comparison", globals_), ("feature_comparison", components),
                       ("tail_global_comparison", tails), ("tail_component_comparison", tail_components),
                       ("numerical_checks", checks)]:
        pd.DataFrame(rows).to_csv(out/f"{name}.csv", index=False)
    totals = pd.concat(predictive).groupby(["period", "model"]).agg(reports=("cases", "size"),
                    mean_nll=("negative_log_probability", "mean"), energy=("standardized_residual", lambda x: np.mean(x*x)))
    totals.to_csv(out/"predictive_overall.csv")
    print(totals.to_string())
    print(pd.DataFrame(tails).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026100809)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/weekly_growth")
    main(parser.parse_args())

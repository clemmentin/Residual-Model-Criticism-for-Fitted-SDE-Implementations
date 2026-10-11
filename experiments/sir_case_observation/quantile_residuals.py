"""Compare Pearson and standard randomized quantile report residuals.

Keep fitted laws, observations, reference counts and the three feature
definitions fixed. This compares residual transformations, not covariance
weights alone. Reference and observed randomization are independent; retain
four realizations rather than selecting a favorable one.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri_exp
from scipy.stats import nbinom

from weekly_reference import report_features, summarize_features, WINDOWS
from tail_comparison import compare

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/quantile_residuals"
SEED = 2026100819


def log_probabilities(counts, means, phi):
    r = 1/phi
    p = 1/(1+phi*means)
    return nbinom.logcdf(counts-1, r, p), nbinom.logpmf(counts, r, p), nbinom.logsf(counts, r, p)


def from_log_probabilities(parts, uniforms):
    log_below, log_mass, log_above = parts
    uniforms = np.maximum(uniforms, np.nextafter(0., 1.))
    log_lower = np.logaddexp(log_below, np.log(uniforms)+log_mass)
    log_upper = np.logaddexp(log_above, np.log1p(-uniforms)+log_mass)
    lower_half = log_lower <= np.log(.5)
    # Work with the smaller tail so an extreme probability is not rounded to 1.
    tail_quantile = ndtri_exp(np.where(lower_half, log_lower, log_upper))
    result = np.where(lower_half, tail_quantile, -tail_quantile)
    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite quantile residual; inspect the probability computation.")
    return result


def randomized_quantiles(counts, means, phi, uniforms):
    return from_log_probabilities(log_probabilities(counts, means, phi), uniforms)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    simple_dir = HERE/"results/weekly_reference"
    growth_dir = HERE/"results/weekly_growth"
    simple_fits = json.loads((simple_dir/"fits.json").read_text())
    growth_fits = json.loads((growth_dir/"fits.json").read_text())
    growth_predictions = pd.read_csv(growth_dir/"predictive_reports.csv")
    tasks = []
    for country in WINDOWS:
        for model, fit in simple_fits.items():
            tasks.append((country, "weekly_reference", model, fit["phi"], simple_dir/f"{country}_{model}.npz", None))
        for period, fits in growth_fits.items():
            for model, fit in fits.items():
                mean = growth_predictions[(growth_predictions.country == country)&(growth_predictions.period == period)&
                                          (growth_predictions.model == model)].sort_values("date").predicted_mean.to_numpy()
                name = f"{period}_{model}"
                tasks.append((country, "weekly_growth", name, fit["phi"], growth_dir/f"{country}_{name}.npz", mean))
    (OUT/"settings.json").write_text(json.dumps(dict(seed=SEED, randomizations=4,
        source="Dunn and Smyth (1996), Randomized quantile residuals, https://gksmyth.github.io/pubs/residual.pdf, sections 3 and 4.",
        definition="Q=Phi^-1(F(C-1|history)+U*Pr(C|history)), with independent U~Uniform(0,1). Use the fitted conditional NB law.",
        fixed="Existing fitted parameters, windows, observed reports, conditional means, reference count banks, even/odd pilot/reference split, and mean/energy/lag-one-energy-correlation features.",
        comparisons="Retain both the original absolute-median feature score and the same exploratory equal-tail feature score for both residual transformations.",
        primary_randomization=0,
        additional_randomizations="Three further independent realizations measure sensitivity to discrete randomization. Do not select the smallest reference rank or treat their minimum as a calibrated statistic.",
        scope="This changes the residual transformation using the entire conditional distribution. It does not isolate covariance weighting, erase fitted-model uncertainty, or calibrate model selection."
    ), indent=2)+"\n", encoding="utf-8")
    globals_, features, tails, tail_features, checks, observations = [], [], [], [], [], []
    for task_index, (country, source, label, phi, path, supplied_mean) in enumerate(tasks):
        with np.load(path) as saved:
            if source == "weekly_reference":
                count, mean = saved["reference_weekly_counts"], saved["reference_weekly_means"]
                actual_count, actual_mean = saved["observed_weekly_counts"], saved["observed_weekly_means"]
            else:
                count, mean = saved["reference_counts"], saved["reference_means"]
                actual_count, actual_mean = saved["observed_counts"], supplied_mean
            dates = saved["report_dates"].copy()
        country_index = list(WINDOWS).index(country)
        reference_parts, actual_parts = log_probabilities(count, mean, phi), log_probabilities(actual_count, actual_mean, phi)
        complement = np.logaddexp(np.logaddexp(reference_parts[0], reference_parts[1]), reference_parts[2])
        complement_error = float(np.max(abs(np.expm1(complement))))
        if complement_error > 1e-8:
            raise AssertionError("The computed NB probability masses do not add to one.")
        primary_arrays = {}
        for randomization in (-1, 0, 1, 2, 3):
            residual = "Pearson" if randomization == -1 else "randomized_quantile"
            if randomization == -1:
                z = (count-mean)/np.sqrt(mean+phi*mean**2)
                observed_z = (actual_count-actual_mean)/np.sqrt(actual_mean+phi*actual_mean**2)
            else:
                reference_rng = np.random.default_rng(np.random.SeedSequence([SEED, task_index, randomization, 2]))
                observed_rng = np.random.default_rng(np.random.SeedSequence([SEED, country_index, randomization, 1]))
                z = from_log_probabilities(reference_parts, reference_rng.random(count.shape))
                observed_z = from_log_probabilities(actual_parts, observed_rng.random(actual_count.shape))
            metadata = dict(source=source, fitted_model=label, residual=residual, randomization=randomization)
            model_label = f"{source}/{label}/{residual}/{randomization}"
            observed = {key: float(value[0]) for key, value in report_features(observed_z[None]).items()}
            simulated = report_features(z)
            summary, details = summarize_features(country, model_label, "weekly_reports", observed, simulated)
            summary.update(metadata); globals_.append(summary)
            for detail in details:
                detail.update(metadata)
            features.extend(details)
            tail, details = compare(country, model_label, "weekly_reports", observed, simulated)
            tail.update(metadata); tails.append(tail)
            for detail in details:
                detail.update(metadata)
            tail_features.extend(details)
            checks.append(dict(country=country, **metadata, reference_mean=float(z.mean()),
                               reference_energy=float(np.mean(z*z)),
                               reference_adjacent_cross_product=float(np.mean(z[:, :-1]*z[:, 1:])),
                               complement_error=complement_error))
            for day, c, predicted, value in zip(dates, actual_count, actual_mean, observed_z):
                observations.append(dict(country=country, **metadata, date=day, cases=float(c),
                                         predicted_mean=float(predicted), residual_value=float(value)))
            if randomization in (-1, 0):
                primary_arrays[f"{residual}_reference"] = z
                primary_arrays[f"{residual}_observed"] = observed_z
        np.savez_compressed(OUT/f"{country}_{source}_{label}.npz", **primary_arrays)
    for name, rows in [("global_comparison", globals_), ("feature_comparison", features),
                       ("tail_global_comparison", tails), ("tail_component_comparison", tail_features),
                       ("numerical_checks", checks), ("observed_residuals", observations)]:
        pd.DataFrame(rows).to_csv(OUT/f"{name}.csv", index=False)
    table = pd.DataFrame(tails)
    primary = table[table.randomization.isin([-1, 0])].pivot(index=["source", "fitted_model", "country"], columns="residual", values="tail_global_reference_rank")
    primary.to_csv(OUT/"primary_comparison.csv")
    table[table.randomization.ge(0)].groupby(["source", "fitted_model", "country"]).tail_global_reference_rank.agg(["min", "max"]).to_csv(OUT/"randomization_range.csv")
    print(primary.to_string())


if __name__ == "__main__":
    main()

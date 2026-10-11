"""Compare conditional report forecasts with a standard finite-ensemble CRPS.

All methods predict the same 53 archived reports from information already
available at the preceding Sunday. The count-scale and prior-report-scaled
scores are descriptive; no independence of those 53 errors is assumed.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE/"results"
SEED = 2026100831
NB_REFERENCES = 40_000


def fair_crps(reference, observed):
    values = np.asarray(reference, dtype=float)
    n = values.shape[1]
    if n < 2:
        raise ValueError("The pairwise CRPS estimate needs at least two reference members.")
    coefficients = 2*np.arange(1, n+1)-n-1
    spread = np.sum(np.sort(values, axis=1)*coefficients, axis=1)/(n*(n-1))
    return np.mean(abs(values-np.asarray(observed)[:, None]), axis=1)-spread


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    example = np.array([[0., 2., 5.]])
    direct = np.mean(abs(example-3.))-.5*np.sum(abs(example[:, :, None]-example[:, None, :]))/(3*2)
    if not np.isclose(fair_crps(example, np.array([3.]))[0], direct, atol=1e-14):
        raise AssertionError("Sorted and direct pairwise CRPS calculations disagree.")
    predictors = pd.read_csv(RESULTS/"weekly_growth/predictive_reports.csv", parse_dates=["date"])
    fitted = json.loads((RESULTS/"weekly_growth/fits.json").read_text())
    single_day = pd.read_csv(RESULTS/"weekly_reference/observed_weekly_reports.csv", parse_dates=["date"])
    old_fits = json.loads((RESULTS/"weekly_reference/fits.json").read_text())
    observations = predictors[predictors.period.eq("before_first_window")&predictors.model.eq("persistence")]
    countries = list(dict.fromkeys(observations.country))
    rows = []

    def add(country, model, reference, target_frame, expected_mean=None):
        scores = fair_crps(reference, target_frame.cases.to_numpy())
        means = np.mean(reference, axis=1) if expected_mean is None else np.asarray(expected_mean)
        for j, (_, target) in enumerate(target_frame.iterrows()):
            rows.append(dict(country=country, date=str(target.date.date()), model=model,
                             observed_count=int(target.cases), previous_report=float(target.previous_cases),
                             forecast_mean=float(means[j]), crps=float(scores[j]),
                             scaled_crps=float(scores[j]/(target.previous_cases+1.)),
                             ensemble_members=reference.shape[1]))

    for c, country in enumerate(countries):
        target = observations[observations.country.eq(country)].sort_values("date")
        with np.load(RESULTS/f"neural_weekly_forecast/{country}.npz") as saved:
            if not np.array_equal(saved["observed_counts"], target.cases.to_numpy()):
                raise AssertionError("The models do not evaluate exactly the same reports.")
            add(country, "neural_weekly_poisson", saved["reference_counts"], target,
                saved["reference_intensities"].mean(axis=1))
        noise_file = args.noise_directory/"fits.json"
        if noise_file.exists():
            noise_fits = json.loads(noise_file.read_text())
            for period in noise_fits:
                with np.load(args.noise_directory/f"{country}_{period}.npz") as saved:
                    add(country, "neural_weekly_NB_"+period, saved["reference_counts"], target)
        for p, (period, fits) in enumerate(fitted.items()):
            for m, (model, fit) in enumerate(fits.items()):
                frame = predictors[predictors.country.eq(country)&predictors.period.eq(period)&predictors.model.eq(model)].sort_values("date")
                if not np.array_equal(frame.cases.to_numpy(), target.cases.to_numpy()):
                    raise AssertionError("A report baseline changed its target counts.")
                mean = frame.predicted_mean.to_numpy()
                rng = np.random.default_rng(np.random.SeedSequence([SEED, c, p, m]))
                reference = rng.negative_binomial(1/fit["phi"], 1/(1+fit["phi"]*mean[:, None]),
                                                  size=(len(mean), NB_REFERENCES))
                add(country, period+"_"+model, reference, target, mean)
        frame = single_day[single_day.country.eq(country)&single_day.model.eq("sir")].sort_values("date")
        mean, phi = frame.predicted_mean.to_numpy(), old_fits["sir"]["phi"]
        rng = np.random.default_rng(np.random.SeedSequence([SEED, c, 47]))
        reference = rng.negative_binomial(1/phi, 1/(1+phi*mean[:, None]), size=(len(mean), NB_REFERENCES))
        add(country, "all_training_dates_single_day_SIR_NB", reference, target, mean)
    table = pd.DataFrame(rows)
    table.to_csv(out/"report_scores.csv", index=False)
    by_country = table.groupby(["model", "country"]).agg(reports=("crps", "size"),
                 mean_crps=("crps", "mean"), mean_scaled_crps=("scaled_crps", "mean"))
    by_country.to_csv(out/"country_scores.csv")
    overall = table.groupby("model").agg(reports=("crps", "size"), mean_crps=("crps", "mean"),
                                          mean_scaled_crps=("scaled_crps", "mean"))
    overall["equal_country_scaled_crps"] = by_country.groupby("model").mean_scaled_crps.mean()
    overall.to_csv(out/"overall.csv")
    (out/"settings.json").write_text(json.dumps(dict(seed=SEED, baseline_references=NB_REFERENCES,
        neural_noise_results=str(args.noise_directory),
        definition="mean_i |X_i-y| - sum_{i!=j}|X_i-X_j|/(2*M*(M-1)); count-scale CRPS estimated without the finite-ensemble diagonal bias.",
        implementation="For ordered X_(i), half the mean off-diagonal distance equals sum_i (2*i-M-1)*X_(i)/(M*(M-1)). Checked against a direct pairwise calculation.",
        source="Ferro (2014), Fair scores for ensemble forecasts, section 2.3; https://doi.org/10.1002/qj.2270 ; author version https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf",
        information="Every conditional mean is a function of reports known at the preceding Sunday. The single-day SIR predictor uses the subsequent Saturday proxy, which is already determined by that preceding report and adds no new report information.",
        scaling="Divide each score by previous_report+1, a common positive quantity known before the target report. This preserves the conditional forecast comparison and avoids raw count scale alone determining the overall summary.",
        scope="Descriptive scores on six previously examined windows. Lower is better for this loss; no cross-country significance test, real-time validation or universal model ranking is asserted. The 53 report errors are not treated as independent observations."
    ), indent=2)+"\n", encoding="utf-8")
    print(overall.sort_values("mean_scaled_crps").to_string())
    print(by_country.mean_scaled_crps.unstack("model").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-directory", type=Path, default=RESULTS/"neural_report_noise")
    parser.add_argument("--out-dir", type=Path, default=RESULTS/"forecast_scores")
    main(parser.parse_args())

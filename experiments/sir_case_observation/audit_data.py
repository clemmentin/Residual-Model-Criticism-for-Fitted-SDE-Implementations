"""Check the archived daily-case inputs and their seven-day smoothing."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
WINDOWS = {"CZE": "2021-01-01", "GRC": "2021-01-01", "MDA": "2022-08-08",
           "FIN": "2022-04-02", "NOR": "2022-06-04", "SWE": "2022-06-04"}
TRAIN = ["DEU", "FRA", "ITA", "ESP", "NLD", "BEL", "AUT", "CHE", "GBR"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    columns = ["iso_code", "date", "new_cases", "new_cases_smoothed", "total_cases", "population"]
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=columns, parse_dates=["date"])
    summaries, daily = [], []
    for country in [*WINDOWS, *TRAIN]:
        data = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        calc = data.new_cases.rolling(7, min_periods=7).mean()
        calc_zero = data.new_cases.fillna(0).clip(lower=0).rolling(7, min_periods=7).mean()
        if country in WINDOWS:
            start = pd.Timestamp(WINDOWS[country])+pd.Timedelta(days=1)
            end = pd.Timestamp(WINDOWS[country])+pd.Timedelta(days=60)
        else:
            start, end = pd.Timestamp("2020-03-15"), data.index[-1]
        part = data.loc[start:end].copy()
        part["calculated_seven_day_mean"] = calc.loc[part.index]
        part["calculated_zero_filled_mean"] = calc_zero.loc[part.index]
        difference = part.new_cases_smoothed-part.calculated_seven_day_mean
        finite = difference.notna()
        nonzero = part.new_cases.fillna(0).gt(0)
        positive_dates = part.index[nonzero]
        gaps = np.diff(positive_dates.to_numpy())/np.timedelta64(1, "D")
        weekday_totals = part.groupby(part.index.dayofweek).new_cases.sum().reindex(range(7), fill_value=0)
        total = weekday_totals.sum()
        summaries.append(dict(country=country, role="existing_window" if country in WINDOWS else "training_series",
                              start=str(start.date()), end=str(end.date()), n_days=len(part),
                              missing_raw=int(part.new_cases.isna().sum()),
                              missing_smoothed=int(part.new_cases_smoothed.isna().sum()),
                              raw_zero_fraction=float(part.new_cases.eq(0).mean()),
                              raw_positive_days=int(nonzero.sum()),
                              median_gap_between_positive_days=float(np.median(gaps)) if len(gaps) else np.nan,
                              fraction_positive_gaps_equal_seven=float(np.mean(gaps == 7)) if len(gaps) else np.nan,
                              dominant_reporting_weekday=int(weekday_totals.idxmax()),
                              dominant_weekday_share=float(weekday_totals.max()/total) if total else np.nan,
                              smoothed_mean=float(part.new_cases_smoothed.mean()),
                              smoothing_pairs=int(finite.sum()),
                              max_abs_smoothing_difference=float(abs(difference[finite]).max()),
                              smoothing_match_to_001=float((abs(difference[finite]) <= .00101).mean()),
                              max_abs_difference_after_rounding_to_2_decimals=float(abs(part.new_cases_smoothed-np.round(part.calculated_seven_day_mean, 2)).max()),
                              max_abs_zero_filled_smoothing_difference=float(abs(part.new_cases_smoothed-part.calculated_zero_filled_mean).max())))
        if country in WINDOWS:
            part["country"] = country
            daily.append(part.reset_index())
    result = pd.DataFrame(summaries)
    result.to_csv(OUT/"case_data_audit.csv", index=False)
    pd.concat(daily, ignore_index=True).to_csv(OUT/"existing_window_daily_cases.csv", index=False)
    (OUT/"case_data_settings.json").write_text(json.dumps(dict(
        analysis_date="2026-10-08", source="cache/owid_covid_data.csv",
        windows=WINDOWS, training_countries=TRAIN,
        audit="Compare the stored smoothed incidence with trailing seven-day raw-case means; report raw reporting patterns without redistributing counts."
    ), indent=2)+"\n", encoding="utf-8")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()

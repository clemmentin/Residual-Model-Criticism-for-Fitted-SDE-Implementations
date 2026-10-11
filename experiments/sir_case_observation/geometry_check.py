"""Reproduce the observed proxies and check the dimensions of report variation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from observation import reconstruct, linear_map
from audit_data import ROOT, OUT, WINDOWS


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv",
                      usecols=["iso_code", "date", "new_cases", "new_cases_smoothed", "population"],
                      parse_dates=["date"])
    rng = np.random.default_rng(2026100801)
    rows = []
    for country, beginning in WINDOWS.items():
        source = raw[raw.iso_code.eq(country)].set_index("date").sort_index()
        with np.load(ROOT/f"experiments/sir_joint_residuals/results/{country}.npz") as saved:
            physical = saved["observed_states"]*(saved["norm_std"]+1e-8)+saved["norm_mean"]
        physical[:, 1] = np.exp(physical[:, 1])
        start = pd.Timestamp(beginning)
        dates = pd.date_range(start+pd.Timedelta(days=1), periods=60)
        future_raw = source.loc[dates, "new_cases"].to_numpy()
        reports = future_raw[dates.dayofweek == 6]
        previous = source.loc[start-pd.Timedelta(days=5):start, "new_cases"].to_numpy()
        population = float(source.population.dropna().iloc[0])
        replay, smoothed = reconstruct(dates, reports, previous, physical[0], population)
        state_error = np.max(abs(replay-physical[1:]))
        smooth_error = np.max(abs(smoothed-source.loc[dates, "new_cases_smoothed"].to_numpy()))
        if state_error > 1e-12 or smooth_error > 1e-9:
            raise AssertionError(f"Reconstruction does not replay {country}.")
        matrix = linear_map(dates, population)
        q = np.round(reports/7., 2)
        baseline, _ = reconstruct(dates, np.zeros_like(reports), previous, physical[0], population, clip=False)
        map_error = np.max(abs(replay-(baseline.reshape(-1)+matrix@q).reshape(60, 2)))
        rank = int(np.linalg.matrix_rank(matrix))
        # Use a positive arbitrary report-variance profile for an algebraic
        # check. These are not estimated epidemiological variances.
        variances = np.maximum(q, 1.)+0.04*np.maximum(q, 1.)**2
        factor = matrix*np.sqrt(variances)[None, :]
        u, singular, _ = np.linalg.svd(factor, full_matrices=False)
        innovations = rng.normal(size=(200, len(reports)))*np.sqrt(variances)
        path_residuals = innovations@matrix.T
        path_energy = np.sum((path_residuals@u/singular)**2, axis=1)
        report_energy = np.sum(innovations**2/variances, axis=1)
        energy_error = np.max(abs(path_energy-report_energy))/max(np.max(report_energy), 1.)
        if rank != len(reports) or energy_error > 1e-10:
            raise AssertionError("Reconstructed-path whitening should equal report standardization.")
        rows.append(dict(country=country, daily_rows=60, future_weekly_reports=len(reports),
                         observed_state_replay_max_error=float(state_error), smoothed_replay_max_error=float(smooth_error),
                         affine_map_max_error=float(map_error), physical_path_dimension=120,
                         physical_path_variation_rank=rank,
                         whitening_vs_report_energy_relative_error=float(energy_error),
                         all_non_sunday_raw_reports_zero=bool(np.all(future_raw[dates.dayofweek != 6] == 0))))
    results = pd.DataFrame(rows)
    results.to_csv(OUT/"reconstruction_geometry.csv", index=False)
    (OUT/"geometry_settings.json").write_text(json.dumps(dict(
        seed=2026100801, domain="unclipped (S,I) reconstruction, fixed pre-window reports and initial states",
        report_rounding="seven-day mean rounded to two decimals, matching the archived fields",
        energy_identity="Full-column-rank affine observation map L: (L e)'(L D L')^+(L e)=e'D^-1 e.",
        caveat="Exact (S,log I) covariance may have curvature directions. Rank of the first derivative and rank of a nonlinear vector's covariance are different."
    ), indent=2)+"\n", encoding="utf-8")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

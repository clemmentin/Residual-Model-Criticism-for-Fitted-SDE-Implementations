# Weekly reports and reconstruction

This directory reproduces the report analysis in Section 5 and Supplement S8
of the 8 October manuscript. It includes the reported comparisons and their
numerical checks, including comparisons that did not improve detection.

Run commands from the repository root. See [REPRODUCE.md](../../REPRODUCE.md)
for installation, archived inputs and the complete figure build.
The required inputs are the archived OWID data and the original fitted neural
SIR model. The neural model is loaded, not retrained by these experiments.

## Calculation order

The following stages depend on earlier stages. The scripts use recorded
defaults unless an option is shown. Keep the recorded batch sizes to replay
the same random streams. Large simulation arrays and figures are generated
locally; the repository contains the small result tables and settings.

1. Generate the six observed histories and direct-state reference paths:

   ```text
   .\.venv\Scripts\python.exe experiments/sir_joint_residuals/run.py --direct-mc 8192
   .\.venv\Scripts\python.exe experiments/sir_case_observation/audit_data.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/geometry_check.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/weekly_reference.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/weekly_growth.py
   ```

2. Generate conditional forecasts, then fit the report layer. Both integration
   sizes are needed for the reported sensitivity comparison:

   ```text
   .\.venv\Scripts\python.exe experiments/sir_case_observation/neural_weekly_forecast.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/neural_report_noise.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/summarize_neural_noise.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/neural_report_noise.py --paths 4096 --out-dir experiments/sir_case_observation/results/neural_report_noise_4096
   .\.venv\Scripts\python.exe experiments/sir_case_observation/summarize_neural_noise.py --directory experiments/sir_case_observation/results/neural_report_noise_4096
   .\.venv\Scripts\python.exe experiments/sir_case_observation/forecast_scores.py --noise-directory experiments/sir_case_observation/results/neural_report_noise_4096 --out-dir experiments/sir_case_observation/results/forecast_scores_4096
   ```

3. Generate complete report paths, which update the reconstructed history
   after every generated report. Their pilot paths are reused by the later
   comparisons:

   ```text
   .\.venv\Scripts\python.exe experiments/sir_case_observation/neural_report_paths.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/summarize_neural_paths.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/neural_path_power.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/summarize_neural_path_power.py
   ```

4. Reproduce the conditional weighting and controlled dispersion comparisons:

   ```text
   .\.venv\Scripts\python.exe experiments/sir_case_observation/neural_conditional_weights.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/neural_conditional_direct.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/summarize_neural_conditional.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/propagated_reports.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/propagated_report_overdispersion.py
   ```

5. Reproduce the separate persistence-reference dependence comparison:

   ```text
   .\.venv\Scripts\python.exe experiments/sir_case_observation/quantile_residuals.py
   .\.venv\Scripts\python.exe experiments/sir_case_observation/dependence_from_reporting.py
   ```

   `observation_intervals.py` supplies functions used by this calculation;
   its separate exploratory experiment is not needed.

6. Run the five-history and complete-path conditional-moment checks using
   the commands in [conditional_moment_power.md](conditional_moment_power.md).
   These need the original application arrays from step 3.

The optional `neural_zero_flow.py` calculation examines the Dutch training
report identified by the mixture-integration check in step 2. It supports the
reported explanation of the unstable full-period fit.

## Retained results

Paths below are relative to `results/`. Each simulation directory includes
its settings. The result tables retain all specified countries, generating
laws and weighting variants, including adverse results.

| Manuscript material | Result files or directories |
| --- | --- |
| Archived count fields and report dates, S8.1 | `case_data_audit.csv`, `existing_window_daily_cases.csv` |
| Reconstruction identity, S8.1 | `reconstruction_geometry.csv` |
| Report fit and integration sensitivity, S8.2 | `neural_report_noise/`, `neural_report_noise_4096/`, `neural_zero_flow/` |
| Observed ranks and Figure 6, Section 5 and S8.3 | `neural_report_paths/` |
| Persistence reference and daily dependence, S8.3 | `weekly_reference/`, `report_dependence/` |
| Controlled report dispersion, S8.4 | `propagated_reports/`, `propagated_report_overdispersion/` |
| Six-history conditional comparison, S8.4 | `neural_conditional_weights/`, `neural_conditional_direct/` |
| Complete-path rejection rates, S8.5 | `neural_path_power/` |
| Five selected histories, S8.6 | `conditional_scale_check_20261010/` |
| First inner bank, including the SD comparison, S8.6 | `conditional_moment_power_20261010/` |
| Second inner bank on the same outer paths, S8.6 | `conditional_moment_bank_check_20261010/` |
| Forecast losses, S8.7 | `forecast_scores_4096/` |

`neural_weekly_forecast/`, `weekly_growth/` and `quantile_residuals/` contain
inputs or checks needed by the calculations above. Other exploratory runs
and preliminary small runs are omitted from this reproduction package.

The application fit uses report amplitude 1.04873184. The separate
six-history conditional experiment fixes amplitude 1 and computes its
weights from an independent pilot. These are different experiments.
The complete-path power experiment uses 100 independent groups; the
conditional-moment comparison uses 10. Targets within a group share a
reference sample, so uncertainty is computed from group means or paired
group differences, not from targets treated as independent repetitions.

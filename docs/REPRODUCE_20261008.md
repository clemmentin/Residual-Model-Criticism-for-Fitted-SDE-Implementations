# Additional experiments for the 8 October 2026 manuscript

Run these commands from the source repository root (the local `code/`
directory). Use the environment and dependencies in [REPRODUCE.md](../REPRODUCE.md).
The September reproduction commands retain their original meaning.

## Inputs and included results

The new experiments reuse the OWID snapshot and the original fitted neural
SIR model in the existing [Zenodo archive](https://doi.org/10.5281/zenodo.22212995).
No additional external data or neural model is needed. Extract the archive's
`cache/` and `models/` directories beside `reproduce.py`, as before.

The required input files are:

- `cache/owid_covid_data.csv`;
- `models/country_cv/corrected_fixednorm_matchedsolver/neural_sde_sir_valFIN_baseline_recov28_frzgamma.eqx`.

Earlier bundles name the model directory
`corrected_20260714_fixednorm_matchedsolver`; the new loader accepts that
name too. These are two names for the same retained fit. Neural analyses
load this model without retraining it. The controlled simulations separately
generate synthetic data and refit the parameters specified in their settings.

The four experiment directories include the original scripts, CSV tables,
JSON settings and analysis notes, including adverse comparisons. They do not
include the large `.npz` simulation arrays or generated figures. The commands
below regenerate those files locally from the archived inputs and recorded
seeds. Reading the included tables needs no new simulation; summary scripts
that read `.npz` files require their preceding simulation commands.

| Result in the October manuscript | Included tables, relative to `experiments/` |
| --- | --- |
| Controlled repeated fitting, Supplement S6 | `sir_refit_scale/results/comparison.csv`, `fitting.csv`, `paired.csv` |
| Additional susceptible training observations | `sir_refit_scale/joint_training/comparison.csv`, `fitting.csv`, `paired.csv` |
| Report fields and reconstruction checks | `sir_case_observation/results/case_data_audit.csv`, `reconstruction_geometry.csv` |
| Fitted report noise | `sir_case_observation/results/neural_report_noise_4096/fits.json`, `integration_split_fits.csv` |
| Full report paths and residual features | `sir_case_observation/results/neural_report_paths/global_comparison.csv`, `feature_comparison.csv` |
| Full-path rejection rates and paired intervals | `sir_case_observation/results/neural_path_power/comparison.csv`, `paired.csv`, `group_rates.csv` |
| Five-history conditional moments, Supplement S8.6 | `sir_case_observation/results/conditional_scale_check_20261010/summary.csv` |
| Full-path conditional-moment comparison and SD decomposition | `sir_case_observation/results/conditional_moment_power_20261010/` |
| Independent inner-bank replay on the same outer paths | `sir_case_observation/results/conditional_moment_bank_check_20261010/` |
| Forecast scores | `sir_case_observation/results/forecast_scores_4096/` |
| Conditional weighting comparison | `sir_case_observation/results/neural_conditional_direct/comparison.csv`, `paired.csv` |
| Added report dispersion in the controlled model | `sir_case_observation/results/propagated_report_overdispersion/comparison.csv`, `paired.csv` |
| Dependence under report reconstruction | `sir_case_observation/results/report_dependence/daily_feature_reference_comparison.csv` |

Each result directory records its own settings. The commands below use the
recorded defaults, except for the explicitly selected 4096-draw report fit.
Reducing simulation sizes is useful for checking installation, but does not
reproduce the reported Monte Carlo results. Keep batch sizes as recorded
when replaying the same random streams.

The 10 October simulation commands below use new directories ending in
`_reproduced`, because the included result directories already contain
settings and tables that these scripts refuse to overwrite. The analysis
commands read those same new directories. Choose another name for a further
repeat; the recorded seeds and scientific settings stay unchanged.

## Follow-up score comparison on 10 October

The local follow-up compares SD, IQR, median absolute deviation, and empirical
tail transformations on common complete paths. It keeps the original fitted
model, report parameters, feature pilots, five features, and tail directions.
It uses a new seed (`2026101001`) and 20 groups per country, with 499 references
and 50 targets per group under each of the original five generating laws.
This is an exploratory screen and has not replaced the manuscript results.

```powershell
python -B experiments/sir_case_observation/score_scale_power.py --out-dir experiments/sir_case_observation/results/score_scale_power_reproduced
python -B experiments/sir_case_observation/analyze_score_scale_power.py --out-dir experiments/sir_case_observation/results/score_scale_power_reproduced
```

The command requires the original application pilot arrays from
`results/neural_report_paths/`, produced by the full-report-path command below.
The retained tables are in `experiments/sir_case_observation/results/score_scale_power_20261010/`;
the command above writes the new arrays and tables to `score_scale_power_reproduced/`.
The script saves raw features as well as scores so later score comparisons can
reuse the paths. See the accompanying `score_scale_comparison.md` for the fixed
design, result files, and interpretation limits.

## Conditional moment checks on 10 October

Five fixed histories from the saved application pilot are examined separately:
three unusual histories and two ordinary controls. The check replays preceding
saved reports, verifies the original centres and tangent variances, and then
simulates 32768 independent one-week latent paths per history with seed
`2026101002`. Report moments and upper-tail probabilities are calculated from
the fixed negative-binomial observation law. It does not fit a new model or
replace the complete-path diagnostic.

```powershell
python -B experiments/sir_case_observation/conditional_scale_check.py --out-dir experiments/sir_case_observation/results/conditional_scale_check_reproduced
```

This uses the same original application arrays and report fit as the score
comparison. Retained tables are in
`experiments/sir_case_observation/results/conditional_scale_check_20261010/`;
the command above writes to `conditional_scale_check_reproduced/`.
See `experiments/sir_case_observation/conditional_scale_check.md` for the five
points, numerical findings, and limits of the conditional comparison.

## Full-path conditional-moment comparison on 10 October

This follow-up applies one fixed 256-draw Gaussian bank to every pre-report
history in the CZE and GRC pilots, references and targets. It compares the
original zero-input centre and tangent variance with finite-bank conditional
means and variances. Both residual rules use floor one and the same five-feature
IQR maximum, with their own recomputed pilot transformations. The original
network, reporting coefficients and generating alternatives are retained.

```powershell
python -B experiments/sir_case_observation/conditional_moment_power.py --out-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced
python -B experiments/sir_case_observation/analyze_conditional_moment_power.py --out-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced
python -B experiments/sir_case_observation/plot_conditional_moment_power.py --out-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced
python -B experiments/sir_case_observation/analyze_conditional_moment_sd.py --out-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced
```

The defaults use inner-bank seed `2026101003`, outer seed `2026101004`, 10 groups
per country, 199 references per group, and 50 targets per group under each of
the five original generating laws. The comparison requires the original
2500-path pilots in the saved `neural_report_paths` arrays and the same inputs
as the preceding conditional check. Retained tables are in
`experiments/sir_case_observation/results/conditional_moment_power_20261010/`;
the commands above write to `conditional_moment_power_reproduced/`.
The simulation refuses to overwrite an existing run; use a different
`--out-dir` when repeating it. The analysis command only reads saved arrays.
See `experiments/sir_case_observation/conditional_moment_power.md` for the
design and interpretation. This two-country comparison is briefly described as an approximation check
in the application; the tables and full design are in Supplement S8.6.
The six-country observed results retain the original residual rule; finite-bank
moments are not exact conditional moments.

The final command is a post hoc decomposition added after the CZE IQR results
were seen. It recomputes the original SD score for both residual rules from the
same saved paths, retaining all alternatives, to examine the interaction of
residual moments and feature scaling. Its two tables are labelled
`sd_followup_*`; it does not change the primary IQR comparison or simulate data.

The independent inner-bank check reuses every saved report path, pilot and
group assignment from that run. It uses 256 Gaussian inputs with seed
`2026101005`, recomputes conditional moments and pilot transformations, and
checks that the original residual features, scores and ranks are unchanged.

```powershell
python -B experiments/sir_case_observation/conditional_moment_bank_check.py --source-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced --out-dir experiments/sir_case_observation/results/conditional_moment_bank_check_reproduced
python -B experiments/sir_case_observation/analyze_conditional_moment_power.py --out-dir experiments/sir_case_observation/results/conditional_moment_bank_check_reproduced
python -B experiments/sir_case_observation/analyze_conditional_moment_sd.py --out-dir experiments/sir_case_observation/results/conditional_moment_bank_check_reproduced
python -B experiments/sir_case_observation/plot_conditional_moment_power.py --out-dir experiments/sir_case_observation/results/conditional_moment_bank_check_reproduced
```

No new outer paths are generated. The two banks share the same outer samples;
their targets and groups must not be pooled as independent repetitions. The
replay's `--source-dir` and `--out-dir` options allow a different source or
destination. A same-bank replay of the small implementation check reproduced
all original arrays exactly; its results are not part of the independent-bank
experiment.

## Figures in the current manuscript

The current manuscript has six main figures and eight supplementary figures.
After supplying the data/model bundle and generating the complete report paths
as described below, these existing commands generate the figures:

```powershell
python -B reproduce.py figures
python -B experiments/linear_boundary/plot_score_gap.py
python -B experiments/sir_refit_scale/plot_manuscript.py
python -B experiments/sir_case_observation/summarize_neural_paths.py
```

The first command supplies main Figures 1–3 and supplementary Figures S1–S8.
It retains the September output names and also generates the older fixed-calendar
figure, which is not cited in the current manuscript. The next three commands
supply main Figures 4–6. The last command reads the arrays generated by
`neural_report_paths.py`; it does not simulate new paths.

All paths in the table are relative to the code repository root.

| Current figure | Generated PDF | Manuscript filename |
| --- | --- | --- |
| Main 1 | `output/figures/01_main_motivation.pdf` | `main_figure_1.pdf` |
| Main 2 | `output/figures/score_comparisons.pdf` | `main_figure_2.pdf` |
| Main 3 | `output/figures/02_main_geometry.pdf` | `main_figure_3.pdf` |
| Main 4 | `experiments/linear_boundary/results/linear_boundary_score_gap.pdf` | `main_figure_4.pdf` |
| Main 5 | `experiments/sir_refit_scale/results/controlled_sir_training_weights.pdf` | `main_figure_5.pdf` |
| Main 6 | `experiments/sir_case_observation/results/neural_report_paths/matched_report_cumulative_curves.pdf` | `main_figure_6.pdf` |
| S1 | `output/figures/11_supp_feedback_selection.pdf` | `supp_figure_S1.pdf` |
| S2 | `output/figures/03_main_sensitivity.pdf` | `supp_figure_S2.pdf` |
| S3 | `output/figures/08_main_neural_matching.pdf` | `supp_figure_S3.pdf` |
| S4 | `output/figures/10_main_weight_selection.pdf` | `supp_figure_S4.pdf` |
| S5 | `output/figures/06_country_energy.pdf` | `supp_figure_S5.pdf` |
| S6 | `output/figures/07_window_energy.pdf` | `supp_figure_S6.pdf` |
| S7 | `output/figures/paper1_nordic_window_sensitivity.pdf` | `supp_figure_S7.pdf` |
| S8 | `output/figures/09_main_mda_dependence.pdf` | `supp_figure_S8.pdf` |

Main Figure 2 is copied from the included `assets/score_comparisons.pdf`.
For Figure S6 only, the manuscript uses `trim=0 95bp 0 0,clip` to omit the lower
panels, which are shown separately in S8. Keep the generated PDF complete and
apply this crop in TeX. Figures S5, S7 and S8 are not cropped. The retained
copies of these four earlier figures are in `output/earlier_figures/`.

The singular-boundary script evaluates the distributions in Supplement S3.5
using one-dimensional CDF integration and numerical maximisation, with
H = sigma1 = 1, L = 10, K = 2 and identity weights. It does not simulate paths
or repeat fitting. It writes PDF/PNG files beside the included curve CSV and
numerical settings in `experiments/linear_boundary/results/`.

The controlled SIR figure reads the included summaries of the original and
joint-training comparisons. Its two panels keep fitted-reference null rejection
separate from detection using true-parameter references and fitted scoring
rules. The five plotted rows and original pointwise Wilson intervals are in
`experiments/sir_refit_scale/results/controlled_sir_training_weights.csv`.
Neither of these two figures requires a new outer simulation.

## Controlled repeated fitting

This study is self-contained and does not use the OWID data or neural model.
Run the base experiment before the joint-training comparison: the latter
reuses its paired baseline arrays.

```powershell
python experiments/sir_refit_scale/run.py
python experiments/sir_refit_scale/summarize.py
python experiments/sir_refit_scale/joint_training.py
python experiments/sir_refit_scale/group_fit_error.py
```

The formal runs use seed `2026100702`, 10,000 repetitions and 499 references
per repetition. Outputs go to `results/`, `joint_training/` and
`fit_error_groups/` under `sir_refit_scale/`. See the experiment's
[notes](../experiments/sir_refit_scale/README.md) for the fitted parameter,
training observations and scope of the comparison.

## Reconstructed SIR paths and reporting inputs

Run the joint-residual simulation first. Its arrays supply the observed
histories and original reference comparisons used by the reporting studies.

```powershell
python experiments/sir_joint_residuals/run.py
python experiments/sir_case_observation/audit_data.py
python experiments/sir_case_observation/geometry_check.py
python experiments/sir_case_observation/weekly_reference.py
python experiments/sir_case_observation/weekly_growth.py
```

The joint-residual run uses seed `2026100711`, 5000 paths per country and
4096 direct simulation draws at each checked state. The weekly reference
run uses seed `2026100805`; the weekly growth run uses `2026100809`.

For the additional reconstruction comparisons described in the
[joint-residual notes](../experiments/sir_joint_residuals/README.md), run:

```powershell
python experiments/sir_joint_residuals/reconstruct_reference.py --conditional-only
python experiments/sir_joint_residuals/reconstruct_reference.py
python experiments/sir_joint_residuals/mechanism.py
python experiments/sir_joint_residuals/summarize.py
```

## Neural forecasts, report noise and complete report paths

After the reporting inputs above, run these commands in order:

```powershell
python experiments/sir_case_observation/neural_weekly_forecast.py
python experiments/sir_case_observation/neural_report_noise.py --paths 4096 --out-dir experiments/sir_case_observation/results/neural_report_noise_4096
python experiments/sir_case_observation/summarize_neural_noise.py --directory experiments/sir_case_observation/results/neural_report_noise_4096
python experiments/sir_case_observation/forecast_scores.py --noise-directory experiments/sir_case_observation/results/neural_report_noise_4096 --out-dir experiments/sir_case_observation/results/forecast_scores_4096
python experiments/sir_case_observation/neural_report_paths.py
python experiments/sir_case_observation/summarize_neural_paths.py
python experiments/sir_case_observation/neural_path_power.py
python experiments/sir_case_observation/summarize_neural_path_power.py
```

The forecast seed is `2026100827`; the report-layer fit uses `2026100829`.
The latter estimates reporting coefficients while keeping the neural model
fixed. The full report-path run uses seed `2026100839` and 5000 paths per
country. Its summary script generates
`results/neural_report_paths/matched_report_cumulative_curves.pdf`, used in
the main paper.

The full-path power run uses seed `2026100841`, 100 independent reference
groups, 499 references per group and 50 targets per group and alternative.
Its intervals account for reuse of each group's reference bank. It reuses
the independent pilot paths from the preceding report-path experiment.

## Other reported comparisons

After the neural forecast run, the six-history conditional comparison is:

```powershell
python experiments/sir_case_observation/neural_conditional_weights.py
python experiments/sir_case_observation/neural_conditional_direct.py
python experiments/sir_case_observation/summarize_neural_conditional.py
```

The first command defines the histories and intensity comparisons; the
second generates fresh conditional transitions using seed `2026100837`.

For the controlled report-dispersion study, generate its Poisson baseline
first so that the script can check the paired zero-dispersion control:

```powershell
python experiments/sir_case_observation/propagated_reports.py
python experiments/sir_case_observation/propagated_report_overdispersion.py
```

Both use seed `2026100815`. These are controlled two-substep simulations,
not refits of the neural SIR model.

After the weekly reference and growth runs, generate the count-residual
comparison before comparing dependence:

```powershell
python experiments/sir_case_observation/quantile_residuals.py
python experiments/sir_case_observation/dependence_from_reporting.py
```

The longer [reporting-study notes](../experiments/sir_case_observation/README.md)
contain the additional exploratory comparisons and their commands. Their
figures and arrays are also generated locally. The original Zenodo archive
continues to supply the unchanged input data, neural model and earlier
results; the new scripts and small tables are supplied in this source tree.

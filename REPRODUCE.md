# Reproduction instructions

Run all commands from the repository root with Python 3.12. These instructions
cover the 29 September 2026 paper, with five main and seven supplementary figures.

For the additional experiments in the 8 October working manuscript, follow
[REPRODUCE_20261008.md](docs/REPRODUCE_20261008.md). It uses the same archived
data and model and lists the order for regenerating the new simulated arrays.

On Linux/macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`
and use forward slashes in paths.

For the nonlinear and neural comparison tables, install the dependencies and run
`.\.venv\Scripts\python.exe reproduce.py tables`. Their small per-fit numerical sources are
included in this package. `table1` is the supplementary nonlinear weight
comparison, and `table2` is the neural conditional-score comparison in
Supplementary Section S5.2. The supplementary
5,000-refit benchmark uses `.\.venv\Scripts\python.exe reproduce.py full-refit`
and requires the data and model bundle.

`.\.venv\Scripts\python.exe reproduce.py figures` produces the twelve cited
figures. Section 4 lists its inputs and explains the CZE/GRC path replay.

For the feedback extension in Supplementary Section S3.7, run
`.\.venv\Scripts\python.exe experiments/feedback_weight_selection/summarize.py`.
It recalculates the bounds from saved paired counts and replays the 16 final tests.
The [experiment README](experiments/feedback_weight_selection/README.md)
gives the model, seeds, dependencies and commands for full simulation.

The two-parameter comparison in Supplementary Table `joint-feedback-exclusion`
uses `.\.venv\Scripts\python.exe experiments/feedback_weight_selection/joint_point_check.py`.
It rebuilds the bounds from included results for one fixed training dataset;
`--replay` regenerates the training ranks, weights and probability checks.

For a new SIR fit, `.\.venv\Scripts\python.exe reproduce.py sir-settings` prints the reported
nine-country configuration and `.\.venv\Scripts\python.exe reproduce.py sir-fit` fits it into
`output/sir_fit/`. Existing valid outputs there are loaded; a new `--out-dir`
requests a separate fit. The country audits use their saved models and must
be run separately.

**Windows:** unpack into a short path such as `C:\repro\`. Some filenames in
the bundle can exceed the Windows path-length limit under a deep directory.

## Key settings

`config.py` contains development defaults. The runners change these for the
reported models. The table lists the final settings and where they are set;
[SETTINGS.md](SETTINGS.md) explains the differences from `config.py`.

| Setting | Reported value | Where set | Cross-reference |
| --- | --- | --- | --- |
| Training cohort | DEU, FRA, ITA, ESP, NLD, BEL, AUT, CHE, GBR (nine) | `DEVELOPMENT_COUNTRIES`, `_config()` in `experiments/run_sir_sde_native_country_audit.py` | Supplement, "Fitted implementation" (12,661 length-60 sequences) |
| Held-out descriptive analyses | FIN, NOR, SWE (never trained on; windows selected using outcomes) | `CONFIRMATORY_COUNTRIES` (historical variable name) in the same runner | Supplement, "Score choice and analysis history"; detailed results archived |
| `VAL_COUNTRY` (`config.py`) | template only; GBR is a *training* country in the reported fit | n/a | Validation pass is diagnostic; no early stopping / best-checkpoint selection |
| Registered random-draw countries | LTU, MDA, SVN | `experiments/run_registered_random_country_replication.py` | NumPy `Generator(PCG64)`, draw seed 20260813, no substitution |
| First fixed-calendar holdout | CZE | `experiments/run_fixed_calendar_holdout.py` | NumPy `Generator(PCG64)`, draw seed 20260903; 2021-01-01--2021-03-02; 2,500 pilot and 2,500 reference paths |
| Second fixed-calendar holdout | GRC | `experiments/run_second_fixed_calendar_holdout.py` | Same window and score; CZE excluded; draw seed 2026090302; reference-bank base seed 2026090302001 |
| Reconstruction horizon | 28 days (`recov28_frzgamma`); `config.py` default is 14 | `CASES` in `experiments/run_sir_bi_bootstrap.py` | Supplement, "Reconstruction on the recorded scale" |
| gamma | frozen (`FREEZE_GAMMA = True`) | `CASES["recov28_frzgamma"]` | Supplement, "Fitted implementation" |
| Solver substeps | 10 projected Euler substeps/day, `SDE_SUBSTEP_DT = 0.1`, `FAST_EULER_LOSS = False` | `config.py` and `run_sir_sde_native_country_audit.py` | Supplement, "Fitted implementation" |
| Optimiser | 60 fixed epochs, batch 512, AdamW weight decay 1e-4, gradient clipping at 1; cosine learning rate starts at 5e-3, last applied rate about 5.1834e-4 | `config.py`; `sir_training.py`; details below | Supplement, "Training uses 60 fixed epochs..." |
| Training-data seed | `SEED = 42` | `config.py` | Supplement, training protocol |
| Full-refit seed | `20260710`; 5,000 outer replicates, 500 pilot paths, 999 evaluation paths | `experiments/bi_synthetic_full_refit_internal_pvalue_calibration.py` | Supplement, `internal-p-full` |
| Coordinate-ablation seeds | `20260828`--`20260833`, one per condition/strength row | the six commands below | Supplement, coordinate/calibration tables |
| Other experiment seeds | country draw 20260813, Nordic bank 20260814, linear geometry simulation 2026082807 | the corresponding runner defaults and commands below | see `docs/REPRODUCTION_MAP.md` |

For the reported 12,661 training sequences, each epoch uses 24 full batches
of 512 and drops the remaining 373 sequences after shuffling. This gives
1,440 optimizer updates. The cosine schedule uses the ceiling batch count
(25 per epoch), so its `5e-4` endpoint is at update 1,500; the last applied
learning rate is approximately `5.1834e-4`. These are the retained training
settings.

## 1. Install and check the source tree

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m compileall -q experiments tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test*.py" -q
```

## 2. Supply the data and models

The [data and model deposit](https://doi.org/10.5281/zenodo.22212995) is available
online. Download the matching bundle and unpack these directories at the
repository root:

```text
cache/
models/
```

The small neural comparison tables under `output/` are included in this source
release. CZE/GRC path files under `output/sir_figure_data/residuals/`
are optional: step 4 reconstructs them if missing. Fresh neural score-level
reanalysis requires both full neural output directories (or the refits below).

The country/window comparison requires
`cache/summaries/random_country_selection_sensitivity/fixed_calendar_and_neighbor_windows/`.

The fixed-calendar CZE result is retained under
`cache/summaries/fixed_calendar_holdout/causal_window/`.
The second fixed-calendar GRC result is retained under
`cache/summaries/fixed_calendar_holdout/second_holdout/`.

The source repository excludes these large or separately licensed files.
Table aggregation and the feedback examples can run without them; SIR analyses
and the complete figure build require the bundle.

## 3. Reproduce the numerical results

[REPRODUCTION_MAP.md](docs/REPRODUCTION_MAP.md) lists the inputs and commands
for each figure and table. Use the saved CSV/NPZ results to rebuild the figures
and tables. The commands below rerun the reported analyses when new simulation
is needed.

### Full-refit calibration (`internal-p-full`)

For ordinary reproduction, rebuild the tables from the retained global ECDF:

```powershell
.\.venv\Scripts\python.exe experiments\summarize_full_refit_calibration.py
```

This uses all 5,000 saved global p-values. The six component KS Monte Carlo
p-values are recomputed from their retained KS distances, sample sizes and
rank grids; component rejection rates and moments remain the retained
summaries because the individual component p-values are unavailable.
Both KS calculations compare integer CDF-difference numerators, preserving
exact ties. They use 100,000 simulations, global seed 20260711, and component
seeds `20260711 + 50000 + 1009*(j+1)` in the script's fixed component order.
The corrected global KS p-value is 0.4909. This reporting step does not rerun
model fitting or reconstruct unavailable per-replicate component results.

The default settings are the reported complete fit--select--test design. The
explicit command below writes the reported `_final` output directory:

```powershell
.\.venv\Scripts\python.exe experiments\bi_synthetic_full_refit_internal_pvalue_calibration.py --outer-replicates 5000 --train-paths 32 --selection-paths 8 --steps 96 --pilot-paths 500 --evaluation-paths 999 --epochs 100 --seed 20260710 --out-dir cache\summaries\full_refit_internal_pvalue_calibration_r5000_p500_e999_final
```

This is an expensive refit experiment. For ordinary reproduction, use the
retained result directory from the matching bundle rather than rerunning 5,000
fits.
When resuming a new full-refit run, keep the original `--seed`; changing it
requires a new `--out-dir` or explicit `--overwrite`.

### Coordinate comparison and SIR checks

The six coordinate commands reproduce the supplementary comparison.
The SIR checks use the matching bundle; the recovery-rate reconstruction
check needs only `cache/owid_covid_data.csv`.

```powershell
.\.venv\Scripts\python.exe experiments\run_coordinate_ablation.py --condition-tag cond1_lo --kappa 0.5 --extra-sigma1 0.020 --scale-factor 1.06 --seed 20260828 --out-dir cache\summaries\coordinate_ablation  # coordinate-ablation tables; repeat for all six rows below
.\.venv\Scripts\python.exe experiments\run_coordinate_ablation.py --condition-tag cond1_hi --kappa 0.5 --extra-sigma1 0.030 --scale-factor 1.08 --seed 20260829 --out-dir cache\summaries\coordinate_ablation
.\.venv\Scripts\python.exe experiments\run_coordinate_ablation.py --condition-tag cond2_lo --kappa 2.0 --extra-sigma1 0.120 --scale-factor 1.05 --seed 20260830 --out-dir cache\summaries\coordinate_ablation
.\.venv\Scripts\python.exe experiments\run_coordinate_ablation.py --condition-tag cond2_hi --kappa 2.0 --extra-sigma1 0.160 --scale-factor 1.10 --seed 20260831 --out-dir cache\summaries\coordinate_ablation
.\.venv\Scripts\python.exe experiments\run_coordinate_ablation.py --condition-tag cond3_lo --kappa 2.0 --nonlinear-kappa --extra-sigma1 0.050 --scale-factor 1.05 --seed 20260832 --out-dir cache\summaries\coordinate_ablation
.\.venv\Scripts\python.exe experiments\run_coordinate_ablation.py --condition-tag cond3_hi --kappa 2.0 --nonlinear-kappa --extra-sigma1 0.060 --scale-factor 1.10 --seed 20260833 --out-dir cache\summaries\coordinate_ablation
.\.venv\Scripts\python.exe experiments\audit_sir_gamma_reconstruction.py --output tmp\gamma_reconstruction.json  # recovery-rate reconstruction check
.\.venv\Scripts\python.exe experiments\run_sir_tangent_map_comparison.py    # direct one-day sim / positive-part branch / geometry precision
.\.venv\Scripts\python.exe experiments\audit_sir_te7_deletion.py --output tmp\te7_deletion.json  # lag-7 component-deletion check
.\.venv\Scripts\python.exe experiments\run_sir_sde_native_short_window_audit.py --phase freeze  # freeze the 30-increment schedule
.\.venv\Scripts\python.exe experiments\run_sir_sde_native_short_window_audit.py --phase evaluate  # evaluate the frozen schedule
```

To rerun the country and Nordic-window analyses in a fresh copy of the
repository containing the data and model bundle:

```powershell
.\.venv\Scripts\python.exe experiments\run_sir_sde_native_country_audit.py --phase develop
.\.venv\Scripts\python.exe experiments\run_sir_sde_native_country_audit.py --phase evaluate
.\.venv\Scripts\python.exe experiments\run_sir_sde_native_temporal_audit.py --phase freeze
.\.venv\Scripts\python.exe experiments\run_sir_sde_native_temporal_audit.py --phase evaluate
```

### Summarize the coordinate-ablation tables

After supplying the six trial CSVs and their metadata, or running the six
commands above, rebuild the strength-specific rates, pooled null rates,
paired power differences and their uncertainty with:

```powershell
.\.venv\Scripts\python.exe experiments\summarize_coordinate_ablation.py
```

The script reads `cache/summaries/coordinate_ablation/` and writes
`output/tables/coordinate_ablation.json`. `strengths` supplies the
`coordinate-ablation-strengths` table; `pooled_null_calibration` and
`pooled_power_comparisons` supply Table `coordinate-ablation` and its
reported tests. Multiply probabilities and differences by 100 for the
displayed percentages and percentage points.

The calculation uses 20,000 paired bootstrap resamples within each strength,
seed 2026082803, exact McNemar tests with Holm adjustment over six power
comparisons, and a separate Holm family of nine exact null-rate tests.
The original A/C null-grid KS calculations are also retained in the output:
they occur between settings in the shared random stream, which preserves
the reported bootstrap intervals. No fitting is performed. Use `--input-dir`
and `--output` for a separate set of trial results and summary.

The coordinate experiment's intermediate reference banks, per-step
covariances and per-replicate fits were not retained. The saved trial exports
and six simulation commands above reproduce the reported comparison.

### Country and window comparisons

This retrospective result tests three neighboring windows and three common
calendar starts for each of LTU, MDA, and SVN. It generated 18 new fitted-null
banks; all 18 global ranks are below 0.05. The retained design, summaries, and
window-level CSV files are under
`cache/summaries/random_country_selection_sensitivity/`.

To regenerate it from the matching bundle:

```powershell
.\.venv\Scripts\python.exe experiments\run_random_country_selection_sensitivity.py --phase freeze
.\.venv\Scripts\python.exe experiments\run_random_country_selection_sensitivity.py --phase evaluate
```

To check country eligibility and window placement from
`cache/owid_covid_data.csv`:

```powershell
.\.venv\Scripts\python.exe experiments\audit_country_selection_rules.py --json docs\results\country_selection_audit.json
```

To regenerate the LTU/MDA/SVN country draw and results in a fresh copy of the
repository containing the bundle, run the phases in this order:

```powershell
.\.venv\Scripts\python.exe experiments\run_registered_random_country_replication.py --phase draw
.\.venv\Scripts\python.exe experiments\run_registered_random_country_replication.py --phase evaluate
```

The country comparison table also includes the earlier BGR/HUN/SVK batch:

```powershell
.\.venv\Scripts\python.exe experiments\reproduce_random_country_5000_reference_draws.py
```

### Fixed-calendar CZE and GRC holdouts

The fixed-calendar result uses a data-only 16-country European pool, one target
draw, and a common calendar interval fixed before the selected continuation is
scored.  The retained result is \(S_{\mathrm{CE}}=2.7789\) with global reference
rank \(0.06118\); the global decision is do not reject at 0.05, with
`bracket_I_energy_acf1` as the dominant component.

The second holdout reuses that window and analysis, excludes CZE as a prior
target, and draws once from the remaining eligible pool. It selected GRC and
gave \(S_{\mathrm{CE}}=5.9226\), above all 2,500 reference scores, for rank
\(1/2501\). Both selected countries are reported regardless of outcome.

To regenerate the selection and then the 5,000-path bank:

Run these phases in a fresh copy of the repository containing the bundle.
For an existing frozen draw, run only the evaluation phase.

```powershell
.\.venv\Scripts\python.exe experiments\run_fixed_calendar_holdout.py --phase freeze
.\.venv\Scripts\python.exe experiments\run_fixed_calendar_holdout.py --phase evaluate
.\.venv\Scripts\python.exe experiments\run_second_fixed_calendar_holdout.py --phase freeze
.\.venv\Scripts\python.exe experiments\run_second_fixed_calendar_holdout.py --phase evaluate
```

The exact candidate pool, selected target, window, seeds and score settings are
in `cache/summaries/fixed_calendar_holdout/causal_window/holdout_freeze.json`.

## 4. Reproduce the twelve cited figures

```powershell
.\.venv\Scripts\python.exe reproduce.py figures
```

Inputs are the matching `cache/` and `models/` bundle, the included nonlinear
`coupling/` and `separation/` tables,
`output/neural_training_comparison/combined_results.csv`, and
`experiments/feedback_weight_selection/results/fit00/` through `fit15/`.
The twelve cited figures comprise five in the main paper and seven in the
supplement. Eleven are generated from numerical inputs; the conceptual
Figure 2 is copied from `assets/score_comparisons.pdf` without simulation.
The command reconstructs window-energy ratios from the archived component
summaries. If CZE/GRC residual files are missing, it runs
`experiments/replay_fixed_calendar_residual_paths.py`, replaying the recorded
5,000-path banks and comparing all metrics and ranks against retained results.
It does not refit the epidemic model.

Outputs go to `output/figures/`. The submission figure filenames are listed
in `docs/REPRODUCTION_MAP.md`.
To replay the CZE/GRC paths or run the figure builder directly:

```powershell
.\.venv\Scripts\python.exe experiments/replay_fixed_calendar_residual_paths.py
.\.venv\Scripts\python.exe experiments/make_manuscript_figures.py
```

The last command writes `output/figures/`; `--additions-only`
rebuilds the neural, MDA-dependence, nonlinear-weight and feedback-weight
figures. To rerun the supplementary linear covariance check and the
coordinate-sensitivity simulation:

```powershell
.\.venv\Scripts\python.exe experiments/finite_step_geometry_synthetic.py --out-dir cache/summaries/finite_step_geometry_synthetic
.\.venv\Scripts\python.exe experiments/run_linear_geometry_mechanism.py run
```

## 5. Nonlinear weight-selection experiment

The cited directory is
`experiments/nonlinear_weight_selection/`.
Its scripts and small numerical outputs are included. Supplement Table `nonlinear-weights` uses
`coupling/results.csv`, grouping 64 fits at each training size and method,
with `null_rejection_cv` for conditional rejection and `weak_matched` for
true-null-calibrated power. The supplementary strong-power table uses
`strong_matched`. Both coupling values and all fits are retained.

To rerun the reported comparison (262,144 pilot paths, 32,768 evaluation paths,
64 fits, seed 2026092121), then the independent interval verification
(262,144 and 2,097,152 nested paths, seed 2026092141):

```powershell
.\.venv\Scripts\python.exe experiments/nonlinear_weight_selection/coupling.py
.\.venv\Scripts\python.exe experiments/nonlinear_weight_selection/verify_separation.py
```

These full commands regenerate the results in the cited directory. For a
separate trial use `--out-dir output/nonlinear_trial`; the validation script
still deliberately reads the published first n=1024 fit from `coupling/fits.csv`.
Changing sample counts creates a different experiment, not the paper result.
See the included README and `separation.md` for the exact estimators and bounds.

## 6. Neural training comparison

Supplement Table `ce-conditional` and Supplement Figure `ce-training-variance` use the included
`output/neural_training_comparison/combined_results.csv`.
To recompute this file from per-path scores, supply the two archived directories
`output/ce_conditional_fit_pilot/` and
`output/ce_conditional_tangent_fit/`, or generate them with:

```powershell
.\.venv\Scripts\python.exe experiments/run_ce_conditional_fit_pilot.py --train-variance plugin --training-implementation standard --out-dir output/ce_conditional_fit_pilot
.\.venv\Scripts\python.exe experiments/run_ce_conditional_fit_pilot.py --train-variance tangent --training-implementation batched --out-dir output/ce_conditional_tangent_fit
.\.venv\Scripts\python.exe experiments/compare_ce_training_variances.py
```

Run fresh fits into empty directories. After an interrupted run, repeat the same
command with `--resume`: it checks the saved settings, keeps complete replicate
groups, and reruns incomplete groups with their original seeds. Both
arms use seed 2026090907, 12 training groups, 48/192 training paths, 112 steps,
3,000 Adam updates, 10 Euler substeps, a 60-step continuation, 2,500 pilot paths,
and 8,192 paths for each conditional score distribution. The reference size
is 2,500. Each fit is assessed using tangent-standardized residuals, regardless
of its training variance. These are controlled synthetic fits, not SIR refits.

For the numerical equivalence check of standard and batched losses/gradients,
run `.\.venv\Scripts\python.exe experiments/check_ce_training_calculation.py` after supplying the
plug-in output. `.\.venv\Scripts\python.exe experiments/run_ce_conditional_fit_pilot.py --check-only
--out-dir output/ce_checks` checks the feature and rank calculations without
running the full fits.

## Numerical checks

The unit tests cover model normalization, solver settings, country/window
scoring, table aggregation and the retained feedback calculations. Run the
unit-test command in section 1 after installation.

The feedback summary replays the 16 final tests from their recorded seeds;
the joint-parameter command recomputes five exclusion bounds. The coordinate
summary recomputes paired intervals and multiplicity adjustments from retained
trial results. The CZE/GRC figure replay compares regenerated residual metrics
and ranks with the archived results before writing the paths.

Table aggregation does not refit models. The full-refit component p-values and
the coordinate-ablation intermediate arrays were not retained; the available
summaries and the commands for new runs are described above. Same-seed
agreement checks reproducibility, not robustness to new samples.

## Earlier analyses

The October supplement keeps the model definitions, selection history and
key state-diagnostic results. Section S7 includes four earlier state plots:
`supp_figure_S5.pdf` (country energy patterns), `supp_figure_S6.pdf`
(additional windows), `supp_figure_S7.pdf` (Nordic window comparisons)
and `supp_figure_S8.pdf` (the earlier MDA state comparison). Their saved
files remain under `output/earlier_figures/`; copies are included in the
current manuscript's figure directory and arXiv package. Figure S6 shows
only the window comparison; its lower panels are shown separately in S8.

Older diagnostic and ablation scripts remain available but are not needed
for the twelve cited figures. `train_sde.py` uses development defaults;
use `reproduce.py sir-fit` for the paper's SIR settings.

The older figure builder generates additional geometry, Nordic and country
comparisons. Run it separately if those analyses are needed:

```powershell
.\.venv\Scripts\python.exe experiments/make_paper1_core_figures.py --out-dir output/earlier_figures
```

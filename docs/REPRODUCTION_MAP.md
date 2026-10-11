# Figure and table reproduction map

For the current 8 October manuscript, use the [complete 14-figure map and
commands](REPRODUCE_20261008.md#figures-in-the-current-manuscript). The map below
retains the September figure numbers.

This map covers the 29 September 2026 paper: five main figures and seven
supplementary figures. Run commands from the repository root.
`reproduce.py tables` calculates the nonlinear and neural comparison tables
from the included per-fit results. `reproduce.py figures` generates the eleven
numerical figures and copies the conceptual diagram, using the matching data
and model bundle where needed.

## Figures

`experiments/make_manuscript_figures.py` builds all twelve figures. It uses
the core and linear drawing functions and the saved SIR results. Numerical
figures are saved as PDFs and PNGs in `output/figures/`; the diagram is copied
from `assets/score_comparisons.pdf`.

| Paper figure | Manuscript label | Generated PDF | TeX filename |
| --- | --- | --- | --- |
| 1 | `audit-motivation` | `01_main_motivation.pdf` | `main_figure_1.pdf` |
| 2 | `score-comparisons` | `score_comparisons.pdf` | `score_comparisons.pdf` |
| 3 | `finite-grid-motivation` | `02_main_geometry.pdf` | `main_figure_2.pdf` |
| 4 | `sir-fixed-calendar-paths` | `05_fixed_calendar.pdf` | `main_figure_5.pdf` |
| 5 | `sir-mda-dependence` | `09_main_mda_dependence.pdf` | `main_figure_6.pdf` |
| S1 | `feedback-weight-selection` | `11_supp_feedback_selection.pdf` | `supp_figure_S1.pdf` |
| S2 | `linear-coordinate-sensitivity` | `03_main_sensitivity.pdf` | `main_figure_3.pdf` |
| S3 | `ce-training-variance` | `08_main_neural_matching.pdf` | `supp_figure_S2.pdf` |
| S4 | `nonlinear-weights` | `10_main_weight_selection.pdf` | `main_figure_4.pdf` |
| S5 | `sir-country-patterns` | `06_country_energy.pdf` | `supp_figure_S3.pdf` |
| S6 | `sir-window-patterns` | `07_window_energy.pdf` | `supp_figure_S4.pdf` |
| S7 | `nordic-window-sensitivity` | `paper1_nordic_window_sensitivity.pdf` | `supp_figure_S5.pdf` |

Figure S6 uses panels (a)--(c); the TeX source crops the lower panels.

The neural figure reads the included
`output/neural_training_comparison/combined_results.csv`.
The nonlinear figure reads `coupling/results.csv`, `separation/point_bounds.csv`
and `separation/bound_refinement.csv` in `experiments/nonlinear_weight_selection/`.
The feedback figure reads `fit00/bounds.csv` through `fit15/bounds.csv`
in `experiments/feedback_weight_selection/results/`.
CZE/GRC residual and log-I paths are replayed from retained fits and seeds
when absent; all other application figures use archived component summaries
and the six-country residual cache. Window ratios are recomputed from those
summaries.

## Tables

| Manuscript label | Numerical source / command |
| --- | --- |
| Supplement `nonlinear-weights` | `.\.venv\Scripts\python.exe reproduce.py table1`; aggregates `experiments/nonlinear_weight_selection/coupling/results.csv` at kappa=0.1. |
| Supplement `ce-conditional` | `.\.venv\Scripts\python.exe reproduce.py table2`; aggregates `output/neural_training_comparison/combined_results.csv`. |
| Supplement `internal-p-full` | `.\.venv\Scripts\python.exe reproduce.py full-refit`; summarizes 5,000 saved p-values from the matching data and model bundle. |
| Supplement `coordinate-ablation-strengths` and `coordinate-ablation` | `.\.venv\Scripts\python.exe experiments/summarize_coordinate_ablation.py`; uses the six trial CSVs and metadata in `cache/summaries/coordinate_ablation/`. |
| Supplement `nonlinear-strong-power` | `experiments/nonlinear_weight_selection/coupling/results.csv`; strong-direction power, averaged over 64 fits. |
| Supplementary Section S3.7 feedback extension | `.\.venv\Scripts\python.exe experiments/feedback_weight_selection/summarize.py`; recomputes bounds and final ranks from the 16 included fits with overall level below 5%. Full simulation commands are in that directory's README. |
| Supplement `joint-feedback-exclusion` | `.\.venv\Scripts\python.exe experiments/feedback_weight_selection/joint_point_check.py`; recomputes five exclusions from the retained training ranks and two independent probability checks. |
| Supplement `fixed-calendar-holdout-protocol` | Settings and results in `cache/summaries/fixed_calendar_holdout/`; `run_fixed_calendar_holdout.py` and `run_second_fixed_calendar_holdout.py`, each `--phase freeze`, then `--phase evaluate`. |
| Supplement `sir-analysis-status` | Recorded country/window protocols and saved results, including the fixed-calendar and random-country draw files. |
| Supplement `sir-country-summary` and window summaries | `global_rank_pvalue` from the saved country/window score CSVs listed below; see the country runners and `run_random_country_selection_sensitivity.py` in `REPRODUCE.md`. |

For `sir-country-summary`, read each country's `layer_and_global_scores.csv`:
BGR/HUN/SVK are under `cache/summaries/random_country_5000_reference_draws/`,
and LTU/MDA/SVN are under
`cache/summaries/sde_native_random_country_replication/random_country_batch2_frozen/evaluation/`.
The additional-window summaries read `window_scores.csv` under
`cache/summaries/random_country_selection_sensitivity/fixed_calendar_and_neighbor_windows/evaluation/`;
the figure builder also writes the energy ratios to `output/sir_figure_data/window_energy_ratios.csv`.

The tables are typeset directly in TeX. Aggregated CSV probabilities must be
converted to percentages where the caption says percent. Full commands for
rerunning the nonlinear simulations and neural fits are in sections 5–6 of
`REPRODUCE.md`. Smaller smoke runs verify execution only.

## Earlier analyses

The extra geometry comparison, reconstruction-memory table, detailed Nordic
histories and separate generator diagnostic are outside this paper. Their
scripts and saved results remain in the repository and matching bundle.
See the final section of [REPRODUCE.md](../REPRODUCE.md#earlier-analyses) for
the older figure builder. These figures are excluded from `reproduce.py figures`.

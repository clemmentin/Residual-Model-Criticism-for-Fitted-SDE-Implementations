# Histories and direct-state reference paths

This directory supplies the six reconstructed histories and direct-state
reference paths needed by the weekly-report analysis in Supplement S8.
It uses the archived OWID data and the original fitted neural SIR model.
See [REPRODUCE.md](../../REPRODUCE.md) for installation and archived inputs.

Run from the repository root before the reporting calculations:

```text
.\.venv\Scripts\python.exe experiments/sir_joint_residuals/run.py --direct-mc 8192
```

The reported run uses seed `2026100711`, 5000 paths per country, batches of
250, and 8192 direct one-day simulations at each checked state. The command
sets the latter explicitly because the script default is 4096. The six existing
windows are CZE, GRC, MDA, FIN, NOR and SWE; no new windows are selected.
The checkpoint is loaded in its stored precision and evaluated in float64.
The loader accepts both archived directory names for the same fitted model.

The command generates `results/<country>.npz`, with observed and simulated
states, residuals, covariances, dates and reconstruction checks. These arrays
are used by `sir_case_observation/geometry_check.py`, `weekly_reference.py`
and `dependence_from_reporting.py`. They are regenerated locally rather
than included in the source package.

The included small outputs are:

- `results/settings.json`: parameters, seeds, model path and library versions;
- `results/feature_comparison.csv`: daily residual features and reference ranks;
- `results/energy_comparison.csv`: energy comparisons from the same paths;
- `results/geometry.csv`: covariance and reconstruction checks;
- `results/direct_checks.csv`: direct simulation checks of local covariances.

In S8.3, the Moldova comparison uses this batch of direct-state references.
The weekly persistence model generates a different reference law and then
repeats smoothing and reconstruction. Their difference does not isolate the
effect of smoothing, because the reference means and generating laws change.

The script also exports the existing data, model and residual functions used
by reporting scripts. Earlier joint-residual exploration, reconstruction
variants and preliminary runs are omitted from this reproduction package.

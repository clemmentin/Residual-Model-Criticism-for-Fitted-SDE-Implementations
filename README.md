# Residual Model Criticism for Fitted SDE Implementations

Code and small numerical results for the 29 September 2026 paper, with five
main figures and seven supplementary figures. Manuscript sources are supplied
separately. SIR analyses and the complete figure build require the data and
model bundle described below.

The main paper develops residual comparisons with a fixed fitted numerical
implementation, studies propagation and weighting in a linear family, and
applies the diagnostic to reconstructed SIR paths. Nonlinear weight selection
and neural fitting comparisons are reported in the supplement.

## Installation

Use Python 3.12. Clone the repository and run commands from its root:

```text
git clone https://github.com/clemmentin/Residual-Model-Criticism-for-Fitted-SDE-Implementations.git
cd Residual-Model-Criticism-for-Fitted-SDE-Implementations
```

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux/macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

## Reproduce the paper

```powershell
.\.venv\Scripts\python.exe reproduce.py tables        # Nonlinear and neural comparisons
.\.venv\Scripts\python.exe reproduce.py figures       # All 12 cited figures; requires the bundle
.\.venv\Scripts\python.exe reproduce.py sir-settings  # Print the reported SIR settings
.\.venv\Scripts\python.exe reproduce.py sir-fit       # Fit the SIR model; requires the data
```

Tables are calculated from the included per-fit results and written to
`output/tables/`. Figures go to `output/figures/`. Figure 2 is copied from
`assets/score_comparisons.pdf`; the other eleven figures are generated from
numerical results. Missing CZE/GRC residual paths are regenerated from saved
models and seeds, so the first figure run can take longer.

SIR fitting writes to `output/sir_fit/` and reuses an existing fit there.
Use `--out-dir output/fresh_run` for a new fit. Simulation and training
commands, seeds, and limits of the saved results are in
[REPRODUCE.md](REPRODUCE.md).

The feedback extension in Supplementary Section S3.7 is self-contained:

```powershell
.\.venv\Scripts\python.exe experiments/feedback_weight_selection/summarize.py
.\.venv\Scripts\python.exe experiments/feedback_weight_selection/joint_point_check.py
```

The first command recalculates selection bounds and replays the 16 final tests
from included counts and seeds. The second rebuilds the supplementary
two-parameter exclusion table. Outputs go to `output/feedback_weight_selection/`.
See the experiment's [README](experiments/feedback_weight_selection/README.md)
for full simulation commands and the scope of each result.

## Data and models

Unpack the matching bundle's `cache/` and `models/` directories beside
`reproduce.py`. The bundle contains the archived OWID snapshot, checkpoints
and simulation results. On Windows, use a short path such as `C:\repro\`.
The source checkout alone cannot reproduce every result.

The [data and model deposit](https://doi.org/10.5281/zenodo.22212995) is available
online. Use the matching bundle for analyses that require the archived data
or fitted models. The nonlinear
and neural comparison tables and the feedback study use the small results
included here. See [DATA_SOURCES.md](DATA_SOURCES.md) for sources and reuse terms.

## Files and documentation

- `reproduce.py`: main reproduction commands.
- `neural_sde.py`, `trajectory.py`, `losses.py`, `brownian_inversion.py`: model and residual calculations.
- `sir_*.py`: data preparation, training and evaluation.
- `experiments/`: paper experiments and figure scripts.
- `docs/`: reproduction notes, figure/table mapping and retained numerical checks.
- [Reproduction map](docs/REPRODUCTION_MAP.md): inputs and scripts for each figure and table.
- [Settings](SETTINGS.md): reported settings and differences from the development defaults in `config.py`.

`config1.py` lets Python read older saved data files (`.pkl`).

## Citation and licence

See [CITATION.cff](CITATION.cff) for citation metadata. Cite the code release
and matching data archive together. Original code is licensed under
[GPL-3.0-only](LICENSE); separate terms apply to data and third-party material.

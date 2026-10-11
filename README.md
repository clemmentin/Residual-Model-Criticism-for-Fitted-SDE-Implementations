# Residual Model Criticism for Fitted SDE Implementations

Reproduction code and small numerical results for the 8 October 2026 manuscript,
including its six main figures, eight supplementary figures and reported
comparisons. The package contains the scripts, settings and results used by the
paper. Unreported exploration and working notes are omitted.

## Install

The source package was checked with Python 3.13.6. Use Python 3.13, clone
the repository and run commands from its root:

```text
git clone https://github.com/clemmentin/Residual-Model-Criticism-for-Fitted-SDE-Implementations.git
cd Residual-Model-Criticism-for-Fitted-SDE-Implementations
```

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux/macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

## Reproduce

Start with [REPRODUCE.md](REPRODUCE.md) for the commands and their order, or use
the [figure and table map](docs/REPRODUCTION_MAP.md) to find a particular result.

```powershell
.\.venv\Scripts\python.exe reproduce.py tables
.\.venv\Scripts\python.exe reproduce.py figures
```

The tables command uses included results. The figures command generates all
14 manuscript figures in `output/figures/`; it requires the archive below and
the simulated report paths produced by the report experiment commands.

For SIR analyses, unpack the existing [Zenodo data and model archive](https://doi.org/10.5281/zenodo.22212995)
so that `cache/` and `models/` sit beside `reproduce.py`. On Windows, use a short
path such as `C:\repro\`. Large new simulation arrays are regenerated locally.
[DATA_SOURCES.md](DATA_SOURCES.md) describes the archived inputs and reuse terms.

The main files are `reproduce.py`, the model and residual modules at the root,
and the experiment scripts and results under `experiments/`.
[SETTINGS.md](SETTINGS.md) records the SIR training settings. The existing
`tests/` directory checks calculations and execution. Manuscript sources are
supplied separately.

## Citation and licence

See [CITATION.cff](CITATION.cff). Cite the code and data archive together.
Original code is licensed under [GPL-3.0-only](LICENSE); data and third-party
material retain their own terms.

Earlier manuscript commands and the complete development records remain in
[the preceding commit](https://github.com/clemmentin/Residual-Model-Criticism-for-Fitted-SDE-Implementations/tree/0253a8532b0e7dc364a272f671e42a4950a2aab3).

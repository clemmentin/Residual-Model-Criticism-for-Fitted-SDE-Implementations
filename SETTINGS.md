# Reported SIR settings

Print the paper's settings or fit the SIR model with:

```text
.\.venv\Scripts\python.exe reproduce.py sir-settings
.\.venv\Scripts\python.exe reproduce.py sir-fit
```

The first command prints the settings; the second uses them to fit the model
and writes it under `output/sir_fit/`. Both use
`run_sir_sde_native_country_audit._config()` with GBR as a diagnostic
validation country inside the nine-country training cohort. The fit does
not select a model using validation scores.

## Differences from `config.py`

`config.py` contains development defaults. The paper's runners change the
training countries, validation country and reconstruction horizon:

| `config.py` default | Reported runs | Where the override lives |
| --- | --- | --- |
| `TRAIN_COUNTRIES` = 8 countries (no GBR) | 9 countries **including GBR** | `DEVELOPMENT_COUNTRIES` in `experiments/run_sir_sde_native_country_audit.py` |
| `VAL_COUNTRY = "GBR"` | GBR is a **training** country; FIN/NOR/SWE are held out for descriptive analyses; LTU/MDA/SVN are the registered random draw, also analysed descriptively | `_config()` in the same runner; `REPRODUCE.md` |
| `SIR_RECOVERY_DAYS = 14.0` | `28.0` (`recov28_frzgamma`) | `CASES` in `experiments/run_sir_bi_bootstrap.py` |

## Solver and training

* Solver: 10 projected Euler substeps/day, `SDE_SUBSTEP_DT = 0.1`,
  `FAST_EULER_LOSS = False`; asserted at load in
  `experiments/run_sir_sde_native_country_audit.py`.
* Optimiser: 60 fixed epochs, batch 512, AdamW weight decay `1e-4`,
  gradient clipping at 1. The cosine schedule starts at `5e-3` and has a
  `5e-4` endpoint at update 1,500. With 12,661 training sequences, each epoch
  uses 24 full batches and drops the remainder after shuffling: 1,440 updates
  in total, with a last applied learning rate of approximately `5.1834e-4`.
* Training-data seed `SEED = 42`, set in `config.py`.

Country draws, simulation seeds and full commands are listed in
[REPRODUCE.md](REPRODUCE.md#key-settings). The supplement's "Fitted
implementation" section describes the model and training calculation.

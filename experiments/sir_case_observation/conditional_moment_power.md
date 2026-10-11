# Conditional-moment checks

These calculations reproduce Supplement S8.6. They retain the fitted network,
report parameters, original 2500-path feature pilots and generating alternatives.
Run from the repository root after `neural_report_paths.py`; see
[REPRODUCE.md](../../REPRODUCE.md) for the preceding commands.

## Five fixed histories

The check uses three unusual pilot histories and two ordinary controls from
Czechia and Greece. Each history has 32768 independent latent forecasts with
seed 2026101002. Conditional negative-binomial moments and tail probabilities
are integrated over those forecasts. The saved report draws provide checks.

```text
.\.venv\Scripts\python.exe experiments/sir_case_observation/conditional_scale_check.py --out-dir experiments/sir_case_observation/results/conditional_scale_check_reproduced
```

## Complete paths and the first inner bank

The comparison uses the same outer paths for two residual rules: the original
zero-input centre and tangent variance, or finite-bank conditional moments.
Both use variance floor one, five features and separately estimated pilot
medians and interquartile ranges. An upper-tail mean-energy score is retained.
One 256-input Gaussian bank, seed 2026101003, is shared by all histories.
The outer seed is 2026101004. Each country has 10 independent groups with
199 references and 50 targets per generating law per group.

```text
.\.venv\Scripts\python.exe experiments/sir_case_observation/conditional_moment_power.py --out-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced
.\.venv\Scripts\python.exe experiments/sir_case_observation/analyze_conditional_moment_power.py --out-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced
.\.venv\Scripts\python.exe experiments/sir_case_observation/analyze_conditional_moment_sd.py --out-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced
```

The SD comparison was added after the IQR results were examined. It changes
feature scaling on the same paths and remains a post hoc decomposition.
All null and alternative rates are retained, including the absence of a
clear IQR gain in Czechia and adverse volatility comparisons.

## Second inner bank

Seed 2026101005 supplies another 256-input bank. Every outer report path,
pilot and group assignment is retained; the banks are not independent outer
experiments. The original-rule features and ranks are checked for equality.

```text
.\.venv\Scripts\python.exe experiments/sir_case_observation/conditional_moment_bank_check.py --source-dir experiments/sir_case_observation/results/conditional_moment_power_reproduced --out-dir experiments/sir_case_observation/results/conditional_moment_bank_check_reproduced
.\.venv\Scripts\python.exe experiments/sir_case_observation/analyze_conditional_moment_power.py --out-dir experiments/sir_case_observation/results/conditional_moment_bank_check_reproduced
.\.venv\Scripts\python.exe experiments/sir_case_observation/analyze_conditional_moment_sd.py --out-dir experiments/sir_case_observation/results/conditional_moment_bank_check_reproduced
```

Included results use directory names ending in `_20261010`; these commands
use new `_reproduced` directories because simulations refuse to overwrite an
existing run. The tables include rates, paired group intervals, component
checks, pilot scales and SD results. Intervals condition on the fixed pilot
and bank. They do not measure fitting or general integration uncertainty.

"""Check randomized conditional ranks under dependent count histories and ties."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from neural_weekly_forecast import randomized_forecast_residuals

OUT = Path(__file__).resolve().parent/"results/forecast_rank_check"
SEED, REPETITIONS, REPORTS, REFERENCES = 2026100833, 20_000, 9, 99


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for law_index, law in enumerate(("deterministic_zero", "low_count_poisson", "adaptive_NB")):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, law_index]))
        last = np.full(REPETITIONS, 100. if law == "adaptive_NB" else 0.)
        earlier = last.copy()
        z = np.empty((REPETITIONS, REPORTS))
        tie_count = 0
        for j in range(REPORTS):
            if law == "deterministic_zero":
                observed = np.zeros(REPETITIONS, dtype=int)
                reference = np.zeros((REPETITIONS, REFERENCES), dtype=int)
            elif law == "low_count_poisson":
                mean = .2+.6*last
                observed = rng.poisson(mean)
                reference = rng.poisson(mean[:, None], size=(REPETITIONS, REFERENCES))
            else:
                mean = 1.02*(last+1)*((last+1)/(earlier+1))**.65
                phi = .055
                observed = rng.negative_binomial(1/phi, 1/(1+phi*mean))
                reference = rng.negative_binomial(1/phi, 1/(1+phi*mean[:, None]), size=(REPETITIONS, REFERENCES))
            z[:, j], _, ties = randomized_forecast_residuals(observed, reference, rng)
            tie_count += int(np.sum(ties > 0))
            earlier, last = last, observed
        mean_p = 2*norm.sf(abs(z.sum(axis=1))/np.sqrt(REPORTS))
        magnitude = np.sum(z*z, axis=1)
        energy_p = np.minimum(1., 2*np.minimum(chi2.cdf(magnitude, REPORTS), chi2.sf(magnitude, REPORTS)))
        rows.append(dict(law=law, repetitions=REPETITIONS, reports=REPORTS, conditional_references=REFERENCES,
                         mean_normal_residual=float(z.mean()), mean_normal_energy=float(np.mean(z*z)),
                         pooled_adjacent_residual_correlation=float(np.corrcoef(z[:, :-1].ravel(), z[:, 1:].ravel())[0, 1]),
                         conditional_rank_has_ties_fraction=tie_count/(REPETITIONS*REPORTS),
                         two_sided_mean_rejection=float(np.mean(mean_p <= .05)),
                         two_sided_energy_rejection=float(np.mean(energy_p <= .05))))
    pd.DataFrame(rows).to_csv(OUT/"checks.csv", index=False)
    (OUT/"settings.json").write_text(json.dumps(dict(seed=SEED, repetitions=REPETITIONS, reports=REPORTS, references=REFERENCES,
                scope="Numerical check of the same conditional rank implementation under three exactly specified count laws, including deterministic and heavily tied observations. Use analytical normal/chi-square two-sided tests of the resulting innovations; no parameter fitting, reference-law approximation or selected acceptance criterion.",
                reason="Validate tie randomization and sequential conditioning before interpreting the neural report diagnostic. This does not test whether the actual neural report model is correct."
                ), indent=2)+"\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

"""Explain remaining fitted-reference error using saved paired repetitions."""
from pathlib import Path
import numpy as np
import pandas as pd
from simulate_weights import mean_profiles, PHI, K

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/fit_direction"
METHODS = ("standardized_reports", "fit_variance_weight", "remove_fitted_mean_direction")


def main():
    rows = []
    boundaries = [0., .9, .95, 1., 1.05, 1.1, np.inf]
    for profile, mu in mean_profiles().items():
        for n in (16, 256):
            with np.load(OUT/f"{profile}_n{n}.npz") as saved:
                amplitudes = saved["fitted_amplitudes"]
                decisions = saved["decisions"][:, 0, 0, 2:]
                scores = saved["target_scores"][:, 0, 2:]
            fitted_means = amplitudes[:, None]*mu
            fitted_variance = fitted_means+PHI*fitted_means**2
            true_variance = mu+PHI*mu**2
            direction = mu/np.sqrt(fitted_variance)
            norm2 = np.sum(direction**2, axis=1)
            ratio = true_variance/fitted_variance
            location_term = (1-amplitudes)**2*norm2/K
            trace = np.sum(ratio, axis=1)
            direction_variance = np.sum(direction**2*ratio, axis=1)/norm2
            variance_a = (amplitudes*mu.mean()+PHI*(amplitudes*mu.mean())**2)/(n*mu.mean()**2)
            amount = variance_a*norm2
            shrink = amount/(1+amount)
            theoretical_mean = np.column_stack([
                trace/K+location_term,
                (trace-shrink*direction_variance)/K+(1-shrink)*location_term,
                (trace-direction_variance)/K])
            reference_mean = np.column_stack([np.ones(len(amplitudes)), (K-shrink)/K,
                                              np.full(len(amplitudes), (K-1)/K)])
            for low, high in zip(boundaries[:-1], boundaries[1:]):
                selected = (amplitudes >= low) & (amplitudes < high)
                count = int(selected.sum())
                if not count:
                    continue
                for j, method in enumerate(METHODS):
                    rows.append(dict(profile=profile, training_n=n, amplitude_low=low, amplitude_high=high,
                                     method=method, fits=count, rejections=int(decisions[selected, j].sum()),
                                     rejection_rate=float(decisions[selected, j].mean()),
                                     mean_score_observed=float(scores[selected, j].mean()),
                                     mean_score_from_unrounded_moments=float(theoretical_mean[selected, j].mean()),
                                     mean_reference_score_from_unrounded_moments=float(reference_mean[selected, j].mean()),
                                     mean_unweighted_covariance_ratio=float(ratio[selected].mean()),
                                     mean_standardized_location_error=float(location_term[selected].mean())))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"fit_error_groups.csv", index=False)
    show = result[(result.profile == "sir_curve") & (result.training_n == 16)]
    print(show[["amplitude_low", "amplitude_high", "method", "fits", "rejection_rate",
                "mean_unweighted_covariance_ratio", "mean_standardized_location_error"]].to_string(index=False))


if __name__ == "__main__":
    main()

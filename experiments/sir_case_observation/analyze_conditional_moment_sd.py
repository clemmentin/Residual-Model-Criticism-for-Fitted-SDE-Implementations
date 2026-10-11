r"""Post hoc SD-score decomposition using saved conditional-moment paths.

Run from the repository root:
    .\.venv\Scripts\python.exe -B experiments/sir_case_observation/analyze_conditional_moment_sd.py

This analysis was added after the two residual rules gave nearly equal CZE
IQR-score power. Its purpose is to check whether changing residual moments also
restores sensitivity of the original SD score. It is not a new primary comparison
or grounds for choosing a winning score. The primary comparison remains IQR.
No paths are generated. All five original target laws are retained; group-based
intervals condition on the fixed original pilot paths and inner Gaussian bank.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from conditional_moment_power import FEATURES, score_iqr, rank_scores
from neural_path_power import score as original_score, group_interval, standardized, features


HERE = Path(__file__).resolve().parent
STATISTICS = ("CE_SD", "CE_IQR")


def scores(matrix, pilot):
    values = {name: matrix[:, j] for j, name in enumerate(FEATURES)}
    pilot_values = {name: pilot[:, j] for j, name in enumerate(FEATURES)}
    return np.column_stack((original_score(values, pilot_values)[:, 1], score_iqr(matrix, pilot)[:, 1]))


def main(out):
    settings = json.loads((out/"settings.json").read_text(encoding="utf-8"))
    if tuple(settings["features"]) != FEATURES or len(settings["methods"]) != 2:
        raise ValueError("Expected the original five features and two residual rules.")
    groups, references, targets = (settings[k] for k in
                                  ("reference_groups", "references_per_group", "targets_per_group"))
    level = settings["nominal_level"]
    iqr_index = settings["statistics"].index("CE_IQR")
    rows, paired, completed = [], [], []
    for country in settings["countries"]:
        if not (out/f"{country}_ranks.npz").exists():
            continue
        with np.load(out/f"{country}_pilot.npz") as saved:
            pilots = saved["features"]
        with np.load(HERE/f"results/neural_report_paths/{country}_NB_early_observation_fit.npz") as saved:
            old_z, _ = standardized(saved["reference_counts"][::2],
                                    saved["reference_latent_centers"][::2],
                                    saved["reference_tangent_variances"][::2],
                                    settings["report_amplitude"], settings["report_phi"], "tangent", 1.)
        original_features = features(old_z)
        original_pilot = np.column_stack([original_features[name] for name in FEATURES])
        # Compare arrays, not rounded CSV scales, to verify exact reproduction.
        np.testing.assert_array_equal(pilots[:, 0], original_pilot)
        old_scale = np.std(pilots[:, 0], axis=0, ddof=1)
        np.testing.assert_array_equal(old_scale, np.std(original_pilot, axis=0, ddof=1))
        print(f"{country}: original pilot features and all five SD scales match exactly; energy SD={old_scale[2]:.12g}.")

        with np.load(out/f"{country}_reference.npz") as saved:
            reference_scores = np.stack([scores(saved["features"][:, m], pilots[:, m]) for m in range(2)], axis=1)
            np.testing.assert_array_equal(reference_scores[:, :, 1], saved["scores"][:, :, iqr_index])
        reference_scores = reference_scores.reshape(groups, references, 2, 2)
        with np.load(out/f"{country}_ranks.npz") as saved:
            stored_iqr_ranks = saved["ranks"][:, :, :, :, iqr_index]
        for law_index, law in enumerate(settings["targets"]):
            with np.load(out/f"{country}_{law}.npz") as saved:
                target_scores = np.stack([scores(saved["features"][:, m], pilots[:, m]) for m in range(2)], axis=1)
                np.testing.assert_array_equal(target_scores[:, :, 1], saved["scores"][:, :, iqr_index])
            target_scores = target_scores.reshape(groups, targets, 2, 2)
            ranks = rank_scores(reference_scores, target_scores)
            np.testing.assert_array_equal(ranks[:, :, :, 1], stored_iqr_ranks[law_index])
            rejections = ranks <= level
            group_rates = rejections.mean(axis=1)
            for m, method in enumerate(settings["methods"]):
                for s, statistic in enumerate(STATISTICS):
                    rows.append(dict(country=country, target=law, method=method, statistic=statistic,
                                     analysis="post_hoc_SD_decomposition", reference_groups=groups,
                                     targets=groups*targets, rejections=int(rejections[:, :, m, s].sum()),
                                     pilot_energy_SD=float(np.std(pilots[:, m, 2], ddof=1)),
                                     **group_interval(group_rates[:, m, s], probability=True)))
            # Four edges of the 2x2 comparison; all use the same target paths.
            for first_m, first_s, second_m, second_s in ((1, 0, 0, 0), (1, 1, 0, 1),
                                                       (0, 1, 0, 0), (1, 1, 1, 0)):
                interval = group_interval(group_rates[:, first_m, first_s]-group_rates[:, second_m, second_s])
                paired.append(dict(country=country, target=law, analysis="post_hoc_SD_decomposition",
                                   first_method=settings["methods"][first_m], first_statistic=STATISTICS[first_s],
                                   second_method=settings["methods"][second_m], second_statistic=STATISTICS[second_s],
                                   difference=interval.pop("rate"), **interval))
        completed.append(country)
    if not completed:
        raise ValueError("No completed country ranks are available yet.")
    pd.DataFrame(rows).to_csv(out/"sd_followup_rates.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"sd_followup_paired.csv", index=False)
    print(f"Checked IQR scores and ranks for {', '.join(completed)}; wrote post hoc SD follow-up tables in {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/conditional_moment_power_20261010")
    main(parser.parse_args().out_dir)

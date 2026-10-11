r"""Decompose saved conditional-moment comparisons without simulating paths.

Run from the repository root:
    .\.venv\Scripts\python.exe -B experiments/sir_case_observation/analyze_conditional_moment_power.py

Only countries with a completed ranks file are processed. Component events use
each group's global 5% threshold and may overlap. Dropping the correlation term
is an arithmetic check of its effect on these saved scores, not a new proposed
score or an independent validation. The Gaussian bank and both pilots stay fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from conditional_moment_power import FEATURES, UPPER_COLUMNS, iqr_parameters, score_iqr, rank_scores


HERE = Path(__file__).resolve().parent


def components(matrix, pilot):
    center, spread = iqr_parameters(pilot)
    signed = (matrix-center)/spread
    departure = abs(signed)
    departure[:, UPPER_COLUMNS] = np.maximum(signed[:, UPPER_COLUMNS], 0.)
    return departure


def main(out):
    settings = json.loads((out/"settings.json").read_text(encoding="utf-8"))
    if tuple(settings["features"]) != FEATURES:
        raise ValueError("Saved feature order differs from the scoring code.")
    groups, references = settings["reference_groups"], settings["references_per_group"]
    targets, level = settings["targets_per_group"], settings["nominal_level"]
    k = int(np.floor(level*(references+1)))
    if k < 1:
        raise ValueError("Too few references to reject at the requested level.")
    score_index = settings["statistics"].index("CE_IQR")
    correlation_index = FEATURES.index("energy_lag1")
    other_indices = [j for j in range(len(FEATURES)) if j != correlation_index]
    rows, threshold_rows, pilot_rows, completed = [], [], [], []

    for country in settings["countries"]:
        rank_file = out/f"{country}_ranks.npz"
        if not rank_file.exists():
            continue
        with np.load(out/f"{country}_pilot.npz") as saved:
            pilots = saved["features"]
        with np.load(out/f"{country}_reference.npz") as saved:
            reference_features, stored_reference_scores = saved["features"], saved["scores"]
        with np.load(rank_file) as saved:
            stored_ranks = saved["ranks"]

        for m, method in enumerate(settings["methods"]):
            pilot = pilots[:, m]
            center, spread = iqr_parameters(pilot)
            energy = pilot[:, FEATURES.index("energy_mean")]
            pilot_rows.append(dict(country=country, method=method, paths=len(energy),
                                   mean=float(energy.mean()), median=float(np.median(energy)),
                                   q95=float(np.quantile(energy, .95)), q975=float(np.quantile(energy, .975)),
                                   SD=float(energy.std(ddof=1)), maximum=float(energy.max()),
                                   IQR=float(spread[FEATURES.index("energy_mean")])))
            correlation_bound = float((1+abs(center[correlation_index]))/spread[correlation_index])
            reference_components = components(reference_features[:, m], pilot)
            reference_scores = score_iqr(reference_features[:, m], pilot)
            np.testing.assert_array_equal(reference_scores, stored_reference_scores[:, m])
            np.testing.assert_array_equal(reference_components.max(axis=1), reference_scores[:, score_index])
            reference_scores = reference_scores.reshape(groups, references, -1)
            reference_without = reference_components[:, other_indices].max(axis=1).reshape(groups, references)
            thresholds = np.sort(reference_scores[:, :, score_index], axis=1)[:, -k]
            thresholds_without = np.sort(reference_without, axis=1)[:, -k]
            for g in range(groups):
                threshold_rows.append(dict(
                    country=country, method=method, group=g, references=references,
                    nominal_level=level, critical_order_from_largest=k,
                    global_threshold=float(thresholds[g]),
                    correlation_pilot_median=float(center[correlation_index]),
                    correlation_pilot_IQR=float(spread[correlation_index]),
                    correlation_score_upper_bound=correlation_bound,
                    threshold_at_or_above_correlation_bound=bool(thresholds[g] >= correlation_bound),
                    threshold_without_correlation=float(thresholds_without[g]),
                    removing_correlation_changes_threshold=bool(thresholds[g] != thresholds_without[g])))

            for law_index, law in enumerate(settings["targets"]):
                with np.load(out/f"{country}_{law}.npz") as saved:
                    matrix = saved["features"][:, m]
                    target_components = components(matrix, pilot)
                    target_scores = score_iqr(matrix, pilot)
                    np.testing.assert_array_equal(target_scores, saved["scores"][:, m])
                    np.testing.assert_array_equal(target_components.max(axis=1), target_scores[:, score_index])
                target_scores = target_scores.reshape(groups, targets, -1)
                ranks = rank_scores(reference_scores, target_scores)
                np.testing.assert_array_equal(ranks, stored_ranks[law_index, :, :, m])
                full_rejections = ranks[:, :, score_index] <= level
                target_components = target_components.reshape(groups, targets, len(FEATURES))
                component_rejections = target_components > thresholds[:, None, None]
                np.testing.assert_array_equal(component_rejections.any(axis=2), full_rejections)
                without_scores = target_components[:, :, other_indices].max(axis=2)
                without_ranks = rank_scores(reference_without, without_scores)
                without_rejections = without_ranks <= level
                np.testing.assert_array_equal(without_scores > thresholds_without[:, None], without_rejections)
                if np.any(abs(matrix[:, correlation_index]) > 1+1e-12):
                    raise AssertionError("A saved correlation feature lies outside [-1,1].")
                for j, feature in enumerate(FEATURES):
                    rows.append(dict(
                        country=country, target=law, method=method, statistic="CE_IQR", feature=feature,
                        paths=groups*targets, reference_groups=groups,
                        component_rejections=int(component_rejections[:, :, j].sum()),
                        component_rate=float(component_rejections[:, :, j].mean()),
                        full_rejections=int(full_rejections.sum()), full_rate=float(full_rejections.mean()),
                        groups_at_or_above_correlation_bound=int(np.sum(thresholds >= correlation_bound)),
                        rejections_without_correlation=int(without_rejections.sum()),
                        rate_without_correlation=float(without_rejections.mean()),
                        decisions_changed_without_correlation=int(np.sum(without_rejections != full_rejections)),
                        rejections_added_without_correlation=int(np.sum(without_rejections & ~full_rejections)),
                        rejections_lost_without_correlation=int(np.sum(full_rejections & ~without_rejections))))
        completed.append(country)

    if not completed:
        raise ValueError("No completed country ranks are available yet.")
    for name, values in (("component_rejections", rows), ("thresholds", threshold_rows),
                         ("pilot_energy_summary", pilot_rows)):
        pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
    print(f"Checked scores, ranks and component unions for {', '.join(completed)}; critical reference is #{k} from largest.")
    print(f"Saved component_rejections.csv, thresholds.csv and pilot_energy_summary.csv in {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/conditional_moment_power_20261010")
    main(parser.parse_args().out_dir)

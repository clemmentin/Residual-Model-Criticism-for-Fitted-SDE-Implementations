r"""Decompose the saved score comparison without generating new paths.

Run from the repository root:
    .\.venv\Scripts\python.exe -B experiments/sir_case_observation/analyze_score_scale_power.py

Only tangent_floor_1 is examined. Each component is compared with its own
group's global 5% score threshold, not with a separate component threshold.
Components can reject on the same path, so their rates must not be added.
This is a mechanism decomposition of the same screening sample, not an
independent validation. Countries without a completed ranks file are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_scale_power import FEATURES, UPPER_COLUMNS, pilot_scales, rank_scores
from tail_comparison import tail_score
from neural_path_power import group_interval


HERE = Path(__file__).resolve().parent
METHOD = "tangent_floor_1"
STATISTICS = ("CE_SD", "CE_IQR", "CE_MAD", "CE_empirical_tail")


def component_scores(matrix, pilot):
    center, scales = pilot_scales(pilot)
    deviation = matrix-center
    departures = abs(deviation)
    departures[:, UPPER_COLUMNS] = np.maximum(deviation[:, UPPER_COLUMNS], 0.)
    distances = departures[:, None, :]/scales[None, :, :]
    tails = np.column_stack([
        tail_score(matrix[:, j], pilot[:, j], upper=j in UPPER_COLUMNS)
        for j in range(len(FEATURES))
    ])
    return np.concatenate((distances, tails[:, None, :]), axis=1)


def main(out):
    settings = json.loads((out/"settings.json").read_text(encoding="utf-8"))
    if tuple(settings["features"]) != FEATURES:
        raise ValueError("The saved feature order differs from the scoring code.")
    method = settings["methods"].index(METHOD)
    statistic_indices = [settings["statistics"].index(name) for name in STATISTICS]
    groups = settings["reference_groups"]
    references = settings["references_per_group"]
    targets = settings["targets_per_group"]
    # The plus-one upper rank is <= .05 exactly when a target exceeds the
    # k-th largest reference score, including when reference values are tied.
    k = int(np.floor(.05*(references+1)))
    if k < 1:
        raise ValueError("Too few references to reject at the 5% level.")

    rows, completed = [], []
    for country in settings["countries"]:
        ranks_path = out/f"{country}_ranks.npz"
        if not ranks_path.exists():
            continue
        with np.load(out/f"{country}_pilot.npz") as saved:
            pilot = saved["features"][:, method]
        with np.load(out/f"{country}_reference.npz") as saved:
            reference_components = component_scores(saved["features"][:, method], pilot)
            reference_scores = reference_components.max(axis=2)
            np.testing.assert_array_equal(reference_scores, saved["scores"][:, method][:, statistic_indices])
        reference_scores = reference_scores.reshape(groups, references, len(STATISTICS))
        thresholds = np.sort(reference_scores, axis=1)[:, -k]
        with np.load(ranks_path) as saved:
            stored_ranks = saved["ranks"][:, :, :, method][:, :, :, statistic_indices]

        for law_index, law in enumerate(settings["targets"]):
            with np.load(out/f"{country}_{law}.npz") as saved:
                components = component_scores(saved["features"][:, method], pilot)
                target_scores = components.max(axis=2)
                np.testing.assert_array_equal(target_scores, saved["scores"][:, method][:, statistic_indices])
            components = components.reshape(groups, targets, len(STATISTICS), len(FEATURES))
            target_scores = target_scores.reshape(groups, targets, len(STATISTICS))
            recalculated_ranks = rank_scores(reference_scores, target_scores)
            np.testing.assert_array_equal(recalculated_ranks, stored_ranks[law_index])
            full_rejections = recalculated_ranks <= .05
            component_rejections = components > thresholds[:, None, :, None]
            np.testing.assert_array_equal(component_rejections.any(axis=3), full_rejections)
            for s, statistic in enumerate(STATISTICS):
                for j, feature in enumerate(FEATURES):
                    rows.append(dict(
                        country=country, target=law, method=METHOD, statistic=statistic,
                        feature=feature, paths=groups*targets,
                        component_rejections=int(component_rejections[:, :, s, j].sum()),
                        component_rate=float(component_rejections[:, :, s, j].mean()),
                        full_rejections=int(full_rejections[:, :, s].sum()),
                        full_rate=float(full_rejections[:, :, s].mean()),
                        global_threshold_min=float(thresholds[:, s].min()),
                        global_threshold_median=float(np.median(thresholds[:, s])),
                        global_threshold_max=float(thresholds[:, s].max())))
        completed.append(country)
    if not completed:
        raise ValueError("No completed country ranks are available yet.")
    pd.DataFrame(rows).to_csv(out/"component_rejections.csv", index=False)
    # A changed feature score also changes the manuscript's comparison of
    # propagated and report-only residual scales. Compare them on shared groups.
    rates = pd.read_csv(out/"group_rates.csv", keep_default_na=False)
    rates = rates[rates["country"].isin(completed) & rates["method"].isin(
        ["report_only_floor_1", "tangent_floor_1"])]
    paired = []
    for (country, law, statistic), values in rates.groupby(["country", "target", "statistic"], sort=False):
        wide = values.pivot(index="group", columns="method", values="rate")
        interval = group_interval(wide["tangent_floor_1"]-wide["report_only_floor_1"])
        paired.append(dict(country=country, target=law, statistic=statistic,
                           first_method="tangent_floor_1", second_method="report_only_floor_1",
                           difference=interval.pop("rate"), **interval))
    pd.DataFrame(paired).to_csv(out/"propagation_pairs.csv", index=False)
    print(f"Checked saved scores, ranks and component unions for {', '.join(completed)}.")
    print(f"Wrote {len(rows)} rows to {out/'component_rejections.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/score_scale_power_20261010")
    main(parser.parse_args().out_dir)

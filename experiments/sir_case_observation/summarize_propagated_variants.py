"""Pair the center and tangent checks with their original SIR report runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent/"results"


def main():
    out = RESULTS/"propagated_report_variants"
    out.mkdir(parents=True, exist_ok=True)
    tables, paired, checks = [], [], []
    for experiment in ("propagated_reports", "propagated_report_fits"):
        base_saved = np.load(RESULTS/experiment/"replicates.npz")
        for center in ("conditional_mean", "zero_noise"):
            suffix = "_zero_noise" if center == "zero_noise" else ""
            exact_dir = RESULTS/(experiment+suffix)
            with np.load(exact_dir/"replicates.npz") as exact:
                exact_ranks = exact["ranks"]
                for propagation in ("exact", "tangent_at_zero"):
                    directory = RESULTS/(experiment+suffix+("_tangent" if propagation != "exact" else ""))
                    table = pd.read_csv(directory/"comparison.csv", keep_default_na=False)
                    table["experiment"], table["center"], table["propagation"] = experiment, center, propagation
                    tables.append(table)
                    with np.load(directory/"replicates.npz") as saved:
                        fit_preserved = (bool(np.array_equal(saved["fitted_parameters"], base_saved["fitted_parameters"]))
                                         if experiment.endswith("fits") else None)
                        other_scores_preserved = bool(np.array_equal(saved["ranks"][..., :2], exact_ranks[..., :2]))
                        if fit_preserved is False or not other_scores_preserved:
                            raise AssertionError("A variance or center variant changed an intended fixed part of the experiment.")
                        checks.append(dict(experiment=experiment, center=center, propagation=propagation,
                                           fitted_parameters_preserved=fit_preserved,
                                           first_two_ranks_preserved_when_only_propagation_changes=other_scores_preserved))
                        if propagation != "exact":
                            delta = (saved["ranks"][..., 2] <= .05).astype(float)-(exact_ranks[..., 2] <= .05)
                            means = delta.mean(axis=0)
                            se = delta.std(axis=0, ddof=1)/np.sqrt(len(delta))
                            index = table[table.method == "propagated_and_reporting_variance"].copy()
                            if experiment.endswith("fits"):
                                index = index.sort_values(["training_reports", "target", "reference_law"],
                                                          key=lambda x: x)
                                settings = json.loads((directory/"settings.json").read_text())
                                for row in index.to_dict("records"):
                                    position = (settings["training_sizes"].index(row["training_reports"]),
                                                settings["targets"].index(row["target"]),
                                                settings["reference_laws"].index(row["reference_law"]))
                                    row.update(tangent_minus_exact=float(means[position]),
                                               paired_ci_low=float(means[position]-1.96*se[position]),
                                               paired_ci_high=float(means[position]+1.96*se[position]))
                                    paired.append(row)
                            else:
                                for j, row in enumerate(index.to_dict("records")):
                                    row.update(tangent_minus_exact=float(means[j]),
                                               paired_ci_low=float(means[j]-1.96*se[j]),
                                               paired_ci_high=float(means[j]+1.96*se[j]))
                                    paired.append(row)
        base_saved.close()
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"tangent_paired_differences.csv", index=False)
    (out/"preserved_parts.json").write_text(json.dumps(checks, indent=2)+"\n")
    known = combined[combined.experiment.eq("propagated_reports")]
    print(known.pivot(index=["center", "propagation", "target"], columns="method", values="rate").to_string())
    print("Maximum tangent/exact change in rejection fraction:", float(pd.DataFrame(paired).tangent_minus_exact.abs().max()))


if __name__ == "__main__":
    main()

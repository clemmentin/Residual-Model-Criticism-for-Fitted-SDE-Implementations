"""Paired comparison with the preserved repeated-fit report experiment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/repeated_fit_quantiles"


def interval(values):
    mean = float(values.mean())
    half = 1.96*values.std(ddof=1)/np.sqrt(len(values))
    return mean, mean-half, mean+half


def main():
    settings = json.loads((OUT/"settings.json").read_text())
    with np.load(OUT/"replicates.npz") as new, np.load(HERE/"results/repeated_fit/replicates.npz") as old:
        changed_ranks = int(np.count_nonzero(new["ranks"][..., :2, :]-old["ranks"]))
        fit_difference = float(np.max(abs(new["fitted_parameters"]-old["fitted_parameters"])))
        if changed_ranks or fit_difference:
            raise AssertionError("Adding quantile residuals changed an existing score or fit.")
        decisions = new["ranks"] <= .05
    rows, paired = [], []
    for t, training in enumerate(settings["training_settings"]):
        for a, target in enumerate(settings["targets"]):
            for l, law in enumerate(settings["reference_laws"]):
                for s, score in enumerate(settings["scores"]):
                    for m, method in enumerate(settings["methods"]):
                        per_repeat = decisions[:, t, :, a, l, m, s].mean(axis=1)
                        rate, low, high = interval(per_repeat)
                        rows.append(dict(training=training, target=target, reference_law=law,
                                         score=score, method=method, rate=rate, ci_low=low, ci_high=high,
                                         independent_repetitions=len(per_repeat), windows_per_repeat=6))
                    difference = (decisions[:, t, :, a, l, 2, s].astype(float)-
                                  decisions[:, t, :, a, l, 1, s]).mean(axis=1)
                    value, low, high = interval(difference)
                    paired.append(dict(training=training, target=target, reference_law=law,
                                       score=score, quantile_minus_Pearson=value, ci_low=low, ci_high=high))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"aggregate.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT/"aggregate_paired.csv", index=False)
    (OUT/"preserved_comparison.json").write_text(json.dumps(dict(changed_original_rank_entries=changed_ranks,
                            largest_fitted_parameter_difference=fit_difference,
                            mc_error_unit="Complete independent repetition; average over the six targets sharing that fit before computing intervals."), indent=2)+"\n")
    print(frame.query("score == 'equal_tail' and method != 'common_report_scale'").to_string(index=False))
    print(pd.DataFrame(paired).query("score == 'equal_tail'").to_string(index=False))


if __name__ == "__main__":
    main()

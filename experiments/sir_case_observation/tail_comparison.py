"""Check low-tail sensitivity without changing any fitted law or feature.

The original absolute-median-distance scores remain saved. This exploratory
comparison maps each feature through the independent pilot empirical tails,
then ranks the maximum using the same independent reference bank.
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from weekly_reference import report_features, joint, WINDOWS
OUT = HERE/"results/weekly_reference"


def tail_score(values, pilot, upper=False):
    ordered = np.sort(pilot)
    lower_count = np.searchsorted(ordered, values, side="right")
    upper_count = len(ordered)-np.searchsorted(ordered, values, side="left")
    lower = (1+lower_count)/(len(ordered)+1.)
    high = (1+upper_count)/(len(ordered)+1.)
    probability = high if upper else np.minimum(1., 2*np.minimum(lower, high))
    return -np.log(probability)


def compare(country, model, family, target, arrays, upper=()):
    names = list(target)
    target_scores, reference_scores, rows = [], [], []
    for name in names:
        values = arrays[name]
        pilot, reference = values[::2], values[1::2]
        target_score = float(tail_score(target[name], pilot, upper=name in upper))
        reference_score = tail_score(reference, pilot, upper=name in upper)
        target_scores.append(target_score); reference_scores.append(reference_score)
        lower = joint.rank(-target[name], -reference)
        high = joint.rank(target[name], reference)
        rows.append(dict(country=country, model=model, family=family, feature=name,
                         lower_reference_rank=lower, upper_reference_rank=high,
                         equal_tail_reference_proportion=min(1., 2*min(lower, high)),
                         pilot_tail_score=target_score))
    reference_max = np.column_stack(reference_scores).max(axis=1)
    largest = max(target_scores)
    summary = dict(country=country, model=model, family=family,
                   tail_global_reference_rank=joint.rank(largest, reference_max),
                   dominant_feature=names[int(np.argmax(target_scores))])
    for row, score in zip(rows, target_scores):
        row["tail_max_adjusted_reference_rank"] = joint.rank(score, reference_max)
    return summary, rows


def main():
    global_rows, component_rows = [], []
    for country in WINDOWS:
        for model in ("persistence", "sir"):
            with np.load(OUT/f"{country}_{model}.npz") as saved:
                target = {name: float(value[0]) for name, value in report_features(saved["observed_weekly_z"][None]).items()}
                summary, rows = compare(country, model, "weekly_reports", target, report_features(saved["reference_weekly_z"]))
                global_rows.append(summary); component_rows.extend(rows)
                names = list(joint.native.PRIMARY_COMPONENTS)
                target = dict(zip(names, joint.ce_features(saved["observed_old_I_z"][None])[0]))
                arrays = dict(zip(names, joint.ce_features(saved["reference_old_I_z"]).T))
                summary, rows = compare(country, model, "original_I_features", target, arrays,
                                        upper=("martingale_I_max_abs_cum", "bracket_I_max_abs_cum"))
                global_rows.append(summary); component_rows.extend(rows)
    original = pd.read_csv(OUT/"global_comparison.csv")
    summary = pd.DataFrame(global_rows).merge(original[["country", "model", "family", "global_reference_rank"]],
                                             on=["country", "model", "family"])
    summary.to_csv(OUT/"tail_global_comparison.csv", index=False)
    pd.DataFrame(component_rows).to_csv(OUT/"tail_component_comparison.csv", index=False)
    (OUT/"tail_comparison_settings.json").write_text(json.dumps(dict(
        reason="Several observed energies fall below the central reference interval although absolute-median-distance global scores are not extreme; reference distributions are strongly right-skewed.",
        map="Negative log of the plus-one pilot upper tail, or twice the smaller plus-one pilot tail, capped at one for two-sided features.",
        unchanged="Fitted models, target windows, raw features, path banks, pilot/reference split and final maximum-score ranking.",
        scope="Exploratory follow-up; not a preregistered replacement analysis or a new repeated-fit calibration claim.",
        example="For X~Exp(1), the median is log(2). Even X=0 gives P(|X-log(2)|>=log(2))=1/4. Thus absolute distance from a median need not be sensitive to an extreme low tail."
    ), indent=2)+"\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

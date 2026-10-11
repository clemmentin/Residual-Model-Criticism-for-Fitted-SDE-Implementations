"""Plot the two controlled-SIR comparisons already reported in the manuscript.

Only saved CSV summaries are read; no fitting or simulation is performed.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLORS = {"whitening": "#B34B39", "joint": "#287AA2", "regularised": "#2B8062"}


def select(table, **conditions):
    keep = np.ones(len(table), dtype=bool)
    for name, value in conditions.items():
        keep &= table[name].to_numpy() == value
    rows = table.loc[keep]
    if len(rows) != 1:
        raise ValueError(f"Expected one result for {conditions}, found {len(rows)}.")
    row = rows.iloc[0].to_dict()
    if not np.isclose(row["rate"], row["rejections"] / row["replicates"], atol=1e-14):
        raise ValueError("Saved rejection count does not match the reported rate.")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--joint-dir", type=Path, default=HERE / "joint_training")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    base = pd.read_csv(args.results_dir / "comparison.csv", keep_default_na=False)
    joint = pd.read_csv(args.joint_dir / "comparison.csv", keep_default_na=False)
    settings = json.loads((args.results_dir / "settings.json").read_text(encoding="utf-8"))
    joint_settings = json.loads((args.joint_dir / "settings.json").read_text(encoding="utf-8"))
    for key in ("alpha", "references", "replicates", "horizon", "model"):
        if settings[key] != joint_settings[key]:
            raise ValueError(f"The two saved experiments differ in {key}.")

    left = [
        select(base, training_n=64, calibration="fitted_reference", target="null", method="whitening"),
        select(joint, training_protocol="SI_training", training_n=64,
               calibration="fitted_reference", target="null", method="whitening"),
        select(base, training_n=64, calibration="fitted_reference", target="null", method="regularised"),
    ]
    right = [select(base, training_n=64, calibration="true_null_reference",
                    target="weak_noise", method=method)
             for method in ("whitening", "regularised")]
    rows = []
    for panel, data, protocols in (("a", left, ("I_training", "SI_training", "I_training")),
                                   ("b", right, ("I_training", "I_training"))):
        for row, protocol in zip(data, protocols):
            rows.append({"panel": panel, "training_protocol": protocol, **row})
    selected = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / "controlled_sir_training_weights"
    selected.to_csv(stem.with_suffix(".csv"), index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 9.5,
                         "xtick.labelsize": 8.2, "ytick.labelsize": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    fig.subplots_adjust(left=.075, right=.99, bottom=.24, top=.80, wspace=.32)
    labels = [
        ["Infectious only\nWhitened", "Both states\nWhitened", "Infectious only\nDownweighted"],
        ["Whitened", "Downweighted"],
    ]
    titles = ["(a) Fitted-reference procedure\nNull targets",
              "(b) True-parameter references\nNoise added to susceptible coordinate"]
    for index, (ax, data) in enumerate(zip(axes, (left, right))):
        rates = np.array([row["rate"] for row in data]) * 100
        lows = np.array([row["ci_low"] for row in data]) * 100
        highs = np.array([row["ci_high"] for row in data]) * 100
        x = np.arange(len(data))
        colors = ([COLORS["whitening"], COLORS["joint"], COLORS["regularised"]]
                  if index == 0 else [COLORS["whitening"], COLORS["regularised"]])
        ax.bar(x, rates, width=.55, color=colors, zorder=2)
        ax.errorbar(x, rates, yerr=np.array([rates - lows, highs - rates]),
                    fmt="none", color="#222222", capsize=3, elinewidth=.85, capthick=.85, zorder=3)
        for position, value, high in zip(x, rates, highs):
            ax.text(position, high + 2.3, f"{value:.2f}", ha="center", va="bottom", fontsize=8.7)
        ax.axhline(settings["alpha"] * 100, color="#777777", ls=(0, (3, 2)), lw=.85, zorder=1)
        ax.set_xticks(x, labels[index])
        ax.set_title(titles[index], loc="left", pad=10, linespacing=1.4)
        ax.set_ylim(0, 82)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_xlim(-.6, len(data)-.4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#eeeeee", lw=.65)
    axes[0].set_ylabel("Null rejection (%)")
    axes[1].set_ylabel("Detection (%)")
    axes[1].tick_params(labelleft=True)
    axes[1].set_xlabel("Same infectious-only fits", labelpad=9, fontsize=8.4)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    plt.close(fig)
    print(selected[["panel", "training_protocol", "calibration", "target", "method", "rejections", "rate"]].to_string(index=False))
    print(f"Figure and plotted values: {stem}")


if __name__ == "__main__":
    main()

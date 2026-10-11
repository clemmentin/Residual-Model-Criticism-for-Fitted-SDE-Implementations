"""Group saved null decisions by the initial weak-direction centring error.

Fixed bin edges use a training-only quantity. No target decisions are used
to choose bins. The true beta enters this explanatory simulation diagnostic;
the grouping is not an implementable real-data selection rule.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.audit_statistics import wilson_interval

EDGES = np.array([0, .1, .25, .5, 1, 2, 4, np.inf])


def load_cases():
    settings = json.loads((HERE/"results/settings.json").read_text(encoding="utf-8"))
    cases = []
    for n in (64, 16384):
        path = HERE/"results"/f"n{n}_replicates.npz"
        with np.load(path) as stored:
            cases.append((f"I_training_n{n}", settings["methods"], dict(stored), path))
    joint = HERE/"joint_training/replicates.npz"
    if joint.is_file():
        joint_settings = json.loads((joint.parent/"settings.json").read_text(encoding="utf-8"))
        if joint_settings["references"] != settings["references"]:
            raise ValueError("Reference counts differ between the original and joint-training data.")
        with np.load(joint) as stored:
            cases.append(("SI_training_n64", joint_settings["methods"], dict(stored), joint))
    return settings, cases


def plot(frame, out):
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    labels = {"I_training_n64": "只观察感染者，n=64", "I_training_n16384": "只观察感染者，n=16,384",
              "SI_training_n64": "观察两个状态，n=64"}
    markers = {"I_training_n64": "o", "I_training_n16384": "s", "SI_training_n64": "^"}
    styles = {"I_training_n64": "-", "I_training_n16384": ":", "SI_training_n64": "--"}
    for protocol in frame.training_protocol.unique():
        for method in ("I_only", "whitening"):
            part = frame[(frame.training_protocol == protocol) & (frame.method == method)]
            usable = part[part.n >= 30]
            sparse = part[(part.n > 0) & (part.n < 30)]
            color = "#0284c7" if method == "I_only" else "#c2410c"
            label = labels[protocol]+("：单分量" if method == "I_only" else "：白化")
            for ax in axes:
                ax.errorbar(usable.error_median, usable.rate*100,
                            yerr=np.maximum(0, np.array([usable.rate-usable.ci_low, usable.ci_high-usable.rate]))*100,
                            color=color, marker=markers[protocol], linestyle=styles[protocol],
                            capsize=3, linewidth=1.2, markersize=4, label=label)
                if len(sparse):
                    ax.errorbar(sparse.error_median, sparse.rate*100,
                                yerr=np.maximum(0, np.array([sparse.rate-sparse.ci_low, sparse.ci_high-sparse.rate]))*100,
                                color="#94a3b8", marker=markers[protocol], linestyle="none", alpha=.55,
                                capsize=2, markersize=4)
                ax.axhline(5, color="#94a3b8", ls="--", lw=.7)
                ax.set_xlabel("初始弱方向标准化中心误差的绝对值（组内中位数）")
                ax.set_ylabel("拟合参考下的误报率（%）")
    axes[0].set_xlim(0, max(5, float(frame.error_median.max())*1.08))
    axes[0].set_ylim(0, 103)
    axes[0].set_title("全部误差范围")
    axes[0].legend(fontsize=7.5, loc="center right")
    axes[1].set_xlim(0, .5)
    axes[1].set_ylim(0, 25)
    axes[1].set_title("放大小误差区域")
    fig.savefig(out/"error_and_rejection.png", dpi=180)
    fig.savefig(out/"error_and_rejection.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE/"fit_error_groups")
    args = parser.parse_args()
    settings, cases = load_cases()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, counts = [], []
    for protocol, methods, data, path in cases:
        error = np.abs(data["initial_scaled_bias"][:, 1])
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite saved training errors cannot be omitted.")
        groups = np.searchsorted(EDGES, error, side="right")-1
        decisions = (data["exceedances"][:, 0, 0]+1)/(settings["references"]+1) <= settings["alpha"]
        covered = np.zeros(len(error), dtype=bool)
        for group in range(len(EDGES)-1):
            selected = groups == group
            covered |= selected
            n = int(selected.sum())
            for m, method in enumerate(methods):
                count = int(decisions[selected, m].sum())
                lo, hi = wilson_interval(count, n)
                rows.append(dict(training_protocol=protocol, bin_index=group,
                    error_low=EDGES[group], error_high=EDGES[group+1], n=n,
                    error_median=float(np.median(error[selected])) if n else np.nan,
                    method=method, rejections=count, rate=count/n if n else np.nan, ci_low=lo, ci_high=hi))
        if not covered.all():
            raise ValueError("Some fits are outside the reported error groups.")
        for m, method in enumerate(methods):
            total = sum(row["rejections"] for row in rows if row["training_protocol"] == protocol and row["method"] == method)
            if total != int(decisions[:, m].sum()):
                raise ValueError("Grouped and original null counts differ.")
        counts.append(dict(training_protocol=protocol, fits=len(error),
                           source=str(path.relative_to(HERE)), all_fits_covered=True))
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir/"grouped_rejections.csv", index=False)
    metadata = dict(bin_edges=[str(value) for value in EDGES],
        variable="Absolute initial weak-direction zero-noise centring error divided by its fitted exact remaining SD.",
        interpretation="Training-only grouping of simulated fits; uses the true parameter and is not a real-data weight-selection rule.",
        plot="All counts remain in the table; groups with fewer than 30 fits are shown as grey isolated points, not trend lines.",
        sources=counts, alpha=settings["alpha"], references=settings["references"])
    (args.out_dir/"settings.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    plot(frame, args.out_dir)
    print(frame[(frame.method == "whitening") & (frame.n > 0)][
        ["training_protocol", "error_low", "error_high", "n", "error_median", "rate", "ci_low", "ci_high"]].to_string(index=False))


if __name__ == "__main__":
    main()

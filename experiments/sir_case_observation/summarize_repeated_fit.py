"""Summarize across six anchors while retaining the shared-fit dependence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent/"results/repeated_fit"


def interval(values):
    mean = float(values.mean())
    half = 1.96*np.std(values, ddof=1)/np.sqrt(len(values))
    return mean, mean-half, mean+half


def main():
    settings = json.loads((OUT/"settings.json").read_text())
    with np.load(OUT/"replicates.npz") as saved:
        decisions = saved["ranks"] <= .05
        parameters = saved["fitted_parameters"]
        gradients = saved["average_fit_gradient_max"]
    rows, paired, fitted = [], [], []
    for t, training in enumerate(settings["training_settings"]):
        for a, target in enumerate(settings["targets"]):
            for l, law in enumerate(settings["reference_laws"]):
                for s, score in enumerate(settings["scores"]):
                    for m, method in enumerate(settings["methods"]):
                        # Six targets in one repetition share a fitted model.
                        # The independent units for the MC error are repetitions.
                        per_repeat = decisions[:, t, :, a, l, m, s].mean(axis=1)
                        rate, low, high = interval(per_repeat)
                        rows.append(dict(training=training, target=target, reference_law=law,
                                         method=method, score=score, rate=rate, ci_low=low, ci_high=high,
                                         independent_repetitions=len(per_repeat), windows_per_repetition=6))
                    delta = (decisions[:, t, :, a, l, 1, s].astype(float)-
                             decisions[:, t, :, a, l, 0, s]).mean(axis=1)
                    difference, low, high = interval(delta)
                    paired.append(dict(training=training, target=target, reference_law=law,
                                       score=score, difference= difference, ci_low=low, ci_high=high,
                                       comparison="conditional_variance_minus_common_scale"))
            for m, method in enumerate(settings["methods"]):
                for s, score in enumerate(settings["scores"]):
                    delta = (decisions[:, t, :, a, 0, m, s].astype(float)-
                             decisions[:, t, :, a, 1, m, s]).mean(axis=1)
                    difference, low, high = interval(delta)
                    paired.append(dict(training=training, target=target, method=method, score=score,
                                       difference=difference, ci_low=low, ci_high=high,
                                       comparison="fitted_reference_minus_true_parameter_reference"))
        for j, parameter in enumerate(("amplitude", "growth_coefficient", "phi")):
            fitted.append(dict(training=training, parameter=parameter, true_value=settings["true_coefficients"][parameter],
                               mean=float(parameters[:, t, j].mean()), sd=float(parameters[:, t, j].std(ddof=1)),
                               q025=float(np.quantile(parameters[:, t, j], .025)),
                               q975=float(np.quantile(parameters[:, t, j], .975)),
                               largest_average_fit_gradient=float(gradients[:, t].max())))
    aggregate = pd.DataFrame(rows)
    aggregate.to_csv(OUT/"aggregate.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT/"aggregate_paired.csv", index=False)
    pd.DataFrame(fitted).to_csv(OUT/"fit_summary.csv", index=False)
    print(aggregate.query("score == 'equal_tail'").to_string(index=False))

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), constrained_layout=True)
    panels = [("null", "fitted_reference", "使用拟合参考的误报"),
              ("mean_increase", "true_parameter_reference", "均值增加 20%：共同水平比较"),
              ("variance_increase", "true_parameter_reference", "离散参数增加：共同水平比较")]
    names = {"common_report_scale": "各周使用共同尺度", "conditional_report_variance": "按各周条件方差标准化"}
    colors = {"common_report_scale": "#456CA4", "conditional_report_variance": "#B56C35"}
    for ax, (target, law, title) in zip(axes, panels):
        for offset, method in zip((-.07, .07), settings["methods"]):
            selected = aggregate[(aggregate.target == target)&(aggregate.reference_law == law)&
                                 (aggregate.score == "equal_tail")&(aggregate.method == method)]
            selected = selected.set_index("training").loc[settings["training_settings"]]
            y = 100*selected.rate.to_numpy()
            error = 100*np.vstack([selected.rate-selected.ci_low, selected.ci_high-selected.rate])
            ax.errorbar(np.arange(3)+offset, y, yerr=error, color=colors[method], marker="o", lw=1.6,
                        capsize=3, label=names[method])
        ax.set_xticks(np.arange(3), ["参数已知", "88 条训练报告", "340 条训练报告"], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("拒绝比例（%）")
        ax.grid(axis="y", alpha=.15)
        if target == "null":
            ax.axhline(5., color="#606060", ls="--", lw=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("每次重新生成并拟合训练报告；六个固定初始历史的平均结果\n2000 次独立重复，误差线按完整重复计算", fontsize=12)
    fig.savefig(OUT/"repeated_fit_comparison.png", dpi=170)
    fig.savefig(OUT/"repeated_fit_comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

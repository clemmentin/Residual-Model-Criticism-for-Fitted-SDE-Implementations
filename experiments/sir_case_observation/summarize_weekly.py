"""Compare prediction accuracy and reference width, not just reference ranks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import nbinom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/weekly_reference"


def main():
    reports = pd.read_csv(OUT/"observed_weekly_reports.csv")
    fits = json.loads((OUT/"fits.json").read_text())
    rows = []
    for (country, model), data in reports.groupby(["country", "model"], sort=False):
        count = data.cases.to_numpy()
        mean = data.predicted_mean.to_numpy()
        phi = fits[model]["phi"]
        r = 1/phi
        log_probability = (gammaln(count+r)-gammaln(r)-gammaln(count+1)
                           -r*np.log1p(mean/r)+count*(np.log(mean/r)-np.log1p(mean/r)))
        low, high = nbinom.ppf([.025, .975], r, r/(r+mean[:, None])).T
        data = data.copy()
        data["negative_log_probability"] = -log_probability
        data["conditional_q025"] = low
        data["conditional_q975"] = high
        rows.append(dict(country=country, model=model, reports=len(data),
                         mean_negative_log_probability=float(np.mean(-log_probability)),
                         total_negative_log_probability=float(np.sum(-log_probability)),
                         mean_absolute_log_ratio=float(np.mean(abs(np.log((count+1)/(mean+1))))),
                         median_conditional_interval_width_over_mean=float(np.median((high-low)/mean)),
                         fraction_observed_in_conditional_95=float(np.mean((count >= low)&(count <= high)))))
        data.to_csv(OUT/f"{country}_{model}_predictive_scores.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"predictive_comparison.csv", index=False)
    comparison = summary.pivot(index="country", columns="model", values="mean_negative_log_probability")
    comparison["sir_minus_persistence"] = comparison.sir-comparison.persistence
    comparison.to_csv(OUT/"predictive_score_differences.csv")
    total = summary.groupby("model").agg(reports=("reports", "sum"), total_nll=("total_negative_log_probability", "sum"))
    total["mean_nll"] = total.total_nll/total.reports
    total.to_csv(OUT/"predictive_overall.csv")
    print(comparison.to_string())
    print(total.to_string())

    # Two example windows already used in the main manuscript; no selection
    # according to which forecast model wins.
    with plt.rc_context({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
        for ax, country, title in zip(axes, ["CZE", "GRC"], ["捷克", "希腊"]):
            for model, color, label, offset in (("persistence", "#236192", "上一周报告基准", -.12),
                                                ("sir", "#BA4A24", "SIR 均值预测器", .12)):
                data = pd.read_csv(OUT/f"{country}_{model}_predictive_scores.csv")
                x = np.arange(len(data))+offset
                ax.vlines(x, data.conditional_q025, data.conditional_q975,
                          color=color, linewidth=4, alpha=.25)
                ax.plot(x, data.predicted_mean, "o", color=color, markersize=4, label=label)
            ax.plot(np.arange(len(data)), data.cases, "k.-", label="实际周报告")
            ax.set(title=title, xlabel="窗口中的周报告编号", ylabel="报告病例数")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        axes[0].legend(frameon=False)
        fig.suptitle("匹配报告和重构后，仍要检查预测是否过宽")
        fig.text(.08, .02, "竖线为给定实际历史的逐周 95% 预测区间；未将区间包含观测当作校准保证。", fontsize=10)
        fig.tight_layout(rect=(0, .07, 1, .94))
        fig.savefig(OUT/"weekly_predictive_intervals.png", dpi=180, bbox_inches="tight")
        fig.savefig(OUT/"weekly_predictive_intervals.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()

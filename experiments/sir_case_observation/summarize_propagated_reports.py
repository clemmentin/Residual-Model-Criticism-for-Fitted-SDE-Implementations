"""Display report variance propagation and the fixed known-parameter comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/propagated_reports"


def main():
    table = pd.read_csv(OUT/"comparison.csv", keep_default_na=False)
    with np.load(OUT/"example_paths.npz") as saved:
        means = saved["predicted_means"]
        variances = saved["propagated_variances"]
    summary = []
    for j in range(means.shape[1]):
        ratio = variances[:, j]/means[:, j]
        summary.append(dict(week=j+1, median_report_mean=float(np.median(means[:, j])),
                            median_total_variance=float(np.median(variances[:, j])),
                            median_total_to_reporting_variance=float(np.median(ratio)),
                            q025_total_to_reporting_variance=float(np.quantile(ratio, .025)),
                            q975_total_to_reporting_variance=float(np.quantile(ratio, .975))))
    pd.DataFrame(summary).to_csv(OUT/"variance_by_week.csv", index=False)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), constrained_layout=True)
    weeks = np.arange(means.shape[1])+1
    for values, color, label in [(means, "#456CA4", "只计泊松报告方差"),
                                  (variances, "#B56C35", "加入区间传播方差")]:
        axes[0].plot(weeks, np.median(values, axis=0), color=color, lw=1.7, label=label)
        axes[0].fill_between(weeks, np.quantile(values, .25, axis=0), np.quantile(values, .75, axis=0), color=color, alpha=.13)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("周报告次序")
    axes[0].set_ylabel("条件方差（对数轴）")
    axes[0].set_title("传播到感染流量的噪声增加了病例方差", fontsize=11)
    axes[0].legend(frameon=False)
    methods = [("fixed_report_scale", "固定共同尺度", "#71757D"),
               ("reporting_variance_only", "只计报告方差", "#456CA4"),
               ("propagated_and_reporting_variance", "加入传播方差", "#B56C35")]
    targets = ["null", "volatility_increase", "infection_rate_increase"]
    for offset, (method, label, color) in zip((-.24, 0., .24), methods):
        rows = table[table.method == method].set_index("target").loc[targets]
        error = 100*np.vstack([rows.rate-rows.ci_low, rows.ci_high-rows.rate])
        axes[1].bar(np.arange(3)+offset, 100*rows.rate, width=.22, color=color, label=label)
        axes[1].errorbar(np.arange(3)+offset, 100*rows.rate, yerr=error, fmt="none", color="#333333", capsize=3)
    axes[1].set_xticks(np.arange(3), ["参数不变", "波动强度增加 25%", "感染率增加 15%"], fontsize=9)
    axes[1].set_ylabel("拒绝比例（%）")
    axes[1].set_title("参数已知：同一病例路径与能量特征", fontsize=11)
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.grid(axis="y", alpha=.13)
        ax.set_axisbelow(True)
    fig.suptitle("短段 SIR 预测 → 周病例报告 → 与数据相同的平滑和重构\n左：256 条示例路径的中位数及四分位范围；右：5000 次独立比较的 95% 区间", fontsize=12)
    fig.savefig(OUT/"report_propagation.png", dpi=170)
    fig.savefig(OUT/"report_propagation.pdf")
    plt.close(fig)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()

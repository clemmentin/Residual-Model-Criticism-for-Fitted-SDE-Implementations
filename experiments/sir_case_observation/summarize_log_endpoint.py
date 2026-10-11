"""Display the coordinate effect without hiding the direction of transfer."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent/"results/log_endpoint_weighting"


def main():
    table = pd.read_csv(OUT/"comparison.csv", keep_default_na=False)
    table["tau"] = table.tau.astype(str)
    taus = ["28", "112", "448", "1792", "no_decay"]
    labels = ["28", "112", "448", "1792", "不衰减"]
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), constrained_layout=True)
    styles = [("direct_report_energy", "直接周病例能量", "#30343B", "-"),
              ("log_covariance_mapped_mean", "参考协方差／映射均值", "#B56C35", "-"),
              ("log_covariance_expected_center", "参考协方差／状态期望", "#B56C35", "--"),
              ("log_tangent_mapped_mean", "切线协方差／映射均值", "#456CA4", "-"),
              ("log_tangent_expected_center", "切线协方差／状态期望", "#456CA4", "--")]
    for ax, target, title in zip(axes, ("later_week_transfer", "earlier_week_transfer"),
                                  ("把部分病例后移一周", "把部分病例前移一周")):
        for method, label, color, style in styles:
            rows = table[(table.target == target)&(table.method == method)].set_index("tau").loc[taus]
            ax.errorbar(np.arange(5), 100*rows.rate,
                        yerr=100*np.vstack([rows.rate-rows.ci_low, rows.ci_high-rows.rate]),
                        color=color, ls=style, marker="o", capsize=3, lw=1.7, ms=4, label=label)
        ax.axhline(5., color="#777777", lw=1., ls="--")
        ax.set_xticks(np.arange(5), labels)
        ax.set_xlabel("重构衰减常数（天）")
        ax.set_ylabel("检出比例（%）")
        ax.set_ylim(0, 95)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("每对周报告的总数相同，对数协方差评分却可能遗漏分配变化\n有限衰减下，直接周病例能量等于物理 (S,I) 联合白化；不衰减端点只保留总数", fontsize=12)
    fig.savefig(OUT/"log_coordinate_contrast.png", dpi=170)
    fig.savefig(OUT/"log_coordinate_contrast.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

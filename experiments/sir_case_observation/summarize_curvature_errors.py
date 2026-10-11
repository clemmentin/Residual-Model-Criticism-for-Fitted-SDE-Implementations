"""Show how a common reconstruction differs from a translated log state."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from curvature_errors import MEAN, RATIOS, moments, ERROR_FACTOR

OUT = Path(__file__).resolve().parent/"results/curvature_errors"


def main():
    table = pd.read_csv(OUT/"comparison.csv", keep_default_na=False)
    geometry = pd.read_csv(OUT/"error_geometry.csv")
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)
    c = moments(MEAN, 28*MEAN/7.)
    z = np.linspace(-2.5, 3., 300)
    q = c["mean_q"]+np.sqrt(c["variance_q"])*z
    weak = (np.log1p((q-c["mean_q"])/(c["B"]+c["mean_q"]))-c["slope"]*z)/np.sqrt(c["remaining_variance"])
    shift = ERROR_FACTOR*c["log_noise_scale"]/np.sqrt(c["remaining_variance"])
    axes[0].plot(z, weak, color="#30343B", lw=2, label="病例决定的重构关系")
    axes[0].plot(z, weak+shift, color="#B56C35", lw=1.7, label="只将对数状态向上偏移")
    axes[0].plot(z, weak-shift, color="#785E9A", lw=1.7, label="只将对数状态向下偏移")
    axes[0].scatter([0, 0, 0], [0, shift, -shift], color=["#30343B", "#B56C35", "#785E9A"], s=30, zorder=3)
    axes[0].set_xlabel("标准化病例报告")
    axes[0].set_ylabel("剩余对数方向（以其标准差为单位）")
    axes[0].set_title("同一病例同时决定两个坐标：B/Eq = 28", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9, loc="lower center")
    lines = [("changed_report_mean", "full_covariance_energy", "改变报告均值，完整白化", "#30343B", "-"),
             ("positive_log_translation", "full_covariance_energy", "对数向上偏移，完整白化", "#B56C35", "-"),
             ("negative_log_translation", "full_covariance_energy", "对数向下偏移，完整白化", "#785E9A", "-"),
             ("positive_log_translation", "regularized_weak_direction", "对数向上偏移，减弱剩余方向", "#456CA4", "--")]
    for error, method, label, color, style in lines:
        rows = table[(table.target == "unchanged_reports")&(table.reference_error == error)&(table.method == method)]
        rows = rows.set_index("previous_I_to_mean_daily_cases").loc[list(RATIOS)]
        axes[1].errorbar(np.arange(3), 100*rows.rate,
                         yerr=100*np.vstack([rows.rate-rows.ci_low, rows.ci_high-rows.rate]),
                         marker="o", color=color, ls=style, lw=1.6, capsize=3, label=label)
    labels = [f"B/Eq = {ratio:g}\n误差 {epsilon:.1e}" for ratio, epsilon in zip(RATIOS, geometry.error_norm)]
    axes[1].set_xticks(np.arange(3), labels, fontsize=9)
    axes[1].set_ylabel("拒绝比例（%）")
    axes[1].set_title("真实报告法则不变：更小的参考误差也可能更显眼", fontsize=11)
    axes[1].legend(frameon=False, fontsize=8.5, loc="center left")
    for ax in axes:
        ax.grid(alpha=.12)
    fig.suptitle("误差大小相同，还要看它是否遵守病例重构关系\n右图改变了参考状态法则，不能作为共同零假设下的误报率", fontsize=12)
    fig.savefig(OUT/"reference_error_directions.png", dpi=170)
    fig.savefig(OUT/"reference_error_directions.pdf")
    plt.close(fig)
    print(table.query("target == 'same_variance_mixture' and reference_error == 'matched_reference'").to_string(index=False))


if __name__ == "__main__":
    main()

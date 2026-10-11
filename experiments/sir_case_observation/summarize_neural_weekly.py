"""Show the actual reports and the unchanged neural SIR's weekly forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = Path(__file__).resolve().parent/"results/neural_weekly_forecast"
COUNTRIES = ("CZE", "GRC", "MDA", "FIN", "NOR", "SWE")


def main():
    predictions = pd.read_csv(OUT/"predictions.csv", parse_dates=["report_date"])
    ranks = pd.read_csv(OUT/"global_comparison.csv")
    summary = predictions.groupby("country").agg(
        reports=("observed_count", "size"), coverage_95=("inside_95", "mean"),
        min_total_to_reporting_variance=("total_to_reporting_variance", "min"),
        max_total_to_reporting_variance=("total_to_reporting_variance", "max"),
        min_tangent_to_mc_latent_variance=("tangent_to_mc_latent_variance", "min"),
        max_tangent_to_mc_latent_variance=("tangent_to_mc_latent_variance", "max"),
        reporting_only_energy=("reporting_only_energy", "mean"),
        mc_total_energy=("total_variance_energy", "mean"), tangent_total_energy=("tangent_total_energy", "mean"),
        latent_clipped_paths=("clipped_reference_paths", "sum"),
        reconstructed_clipped_paths=("reconstructed_clipped_paths", "sum"))
    primary = ranks[ranks.auxiliary_randomization.eq(0)].set_index("country")
    summary = summary.join(primary[["tail_global_reference_rank", "dominant_feature", "mean", "energy", "energy_lag1"]])
    ranges = ranks.groupby("country").agg(min_auxiliary_global_rank=("tail_global_reference_rank", "min"),
                                           max_auxiliary_global_rank=("tail_global_reference_rank", "max"))
    summary = summary.join(ranges).loc[list(COUNTRIES)]
    summary.to_csv(OUT/"summary.csv")
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8), constrained_layout=True)
    for ax, country in zip(axes.flat, COUNTRIES):
        rows = predictions[predictions.country.eq(country)]
        x = rows.report_date
        ax.fill_between(x, rows.lower_95/1000, rows.upper_95/1000, color="#456CA4", alpha=.17,
                        label="报告预测中央 95% 区间")
        ax.plot(x, rows.reference_mean/1000, color="#456CA4", marker="o", ms=3.5, label="报告预测均值")
        ax.plot(x, rows.observed_count/1000, color="#30343B", marker="o", ms=3.5, label="归档周病例")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=6, interval=2))
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(f"{country}  /  {x.dt.year.iloc[0]}", fontsize=11)
        ax.set_ylabel("周病例（千例）")
        ax.grid(axis="y", alpha=.13)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("固定神经 SIR：从上一周日历史预测下一份病例报告\n区间内模拟原 SDE，再按易感者减少量生成泊松报告；这是新观测模型，未重新拟合", fontsize=12)
    fig.savefig(OUT/"weekly_neural_predictions.png", dpi=170)
    fig.savefig(OUT/"weekly_neural_predictions.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)
    colors = ["#30343B", "#B56C35", "#9A4970", "#456CA4", "#5C8C65", "#8776AA"]
    for country, color in zip(COUNTRIES, colors):
        rows = predictions[predictions.country.eq(country)]
        x = np.arange(len(rows))+1
        axes[0].plot(x, rows.total_to_reporting_variance, color=color, marker="o", ms=3, label=country)
        axes[1].plot(x, rows.tangent_to_mc_latent_variance, color=color, marker="o", ms=3)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("总报告方差 / 只计泊松方差")
    axes[0].set_title("传播修正随历史变化", fontsize=11)
    axes[1].axhline(1., color="#777777", ls="--", lw=1.)
    axes[1].set_ylabel("切传播方差 / 条件模拟传播方差")
    axes[1].set_title("一阶传播与直接条件模拟的核对", fontsize=11)
    for ax in axes:
        ax.set_xlabel("原窗口中的周报告次序")
        ax.grid(axis="y", alpha=.13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False, fontsize=9)
    fig.suptitle("同一已拟合模型，病例报告中的传播方差不再接近零\n每份报告使用 9,999 次条件模拟；右图包含完整七日控制更新的导数", fontsize=12)
    fig.savefig(OUT/"weekly_neural_propagation.png", dpi=170)
    fig.savefig(OUT/"weekly_neural_propagation.pdf")
    plt.close(fig)
    print(summary.to_string())


if __name__ == "__main__":
    main()

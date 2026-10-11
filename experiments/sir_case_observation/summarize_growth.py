"""Summarize the fixed trend and training-period comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/weekly_growth"


def main():
    validation = pd.read_csv(OUT/"country_validation.csv")
    predictive = pd.read_csv(OUT/"predictive_reports.csv", parse_dates=["date"])
    validation_summary = validation.groupby(["period", "model"]).agg(reports=("reports", "sum"), total_nll=("total_nll", "sum"))
    validation_summary["mean_nll"] = validation_summary.total_nll/validation_summary.reports
    validation_summary.to_csv(OUT/"country_validation_overall.csv")
    differences = validation.pivot(index=["period", "country"], columns="model", values="mean_nll")
    differences["growth_minus_persistence"] = differences.recent_growth-differences.persistence
    differences.to_csv(OUT/"country_validation_difference.csv")
    target_summary = predictive.groupby(["period", "model", "country"]).agg(reports=("cases", "size"),
                    mean_nll=("negative_log_probability", "mean"),
                    energy=("standardized_residual", lambda x: np.mean(x*x)),
                    mean_residual=("standardized_residual", "mean"))
    target_summary.to_csv(OUT/"predictive_by_country.csv")
    print(validation_summary.to_string())
    print(differences.to_string())
    print(target_summary.to_string())

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), sharex=False, constrained_layout=True)
    colors = {"persistence": "#456CA4", "recent_growth": "#B56C35"}
    names = {"persistence": "上周报告基准", "recent_growth": "加入前期增长"}
    for ax, country in zip(axes.flat, ["CZE", "GRC", "MDA", "FIN", "NOR", "SWE"]):
        for model in colors:
            rows = predictive[(predictive.country == country)&(predictive.period == "before_first_window")&(predictive.model == model)]
            x = np.arange(len(rows))+1
            ax.fill_between(x, rows.lower_95/1000., rows.upper_95/1000., color=colors[model], alpha=.12)
            ax.plot(x, rows.predicted_mean/1000., color=colors[model], lw=1.6, label=names[model])
        ax.plot(x, rows.cases/1000., "o-", color="#30343B", lw=1, ms=4, label="实际报告")
        ax.set_title(country, loc="left", weight="bold")
        ax.set_xlabel("窗口内的周报告次序")
        ax.set_ylabel("报告病例（千）")
        ax.grid(axis="y", alpha=.15)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("只用首个窗口之前的训练资料：按实际历史计算的下一周预测\n色带表示各模型的条件 95% 预测区间", fontsize=13)
    fig.savefig(OUT/"earlier_training_predictions.png", dpi=170)
    fig.savefig(OUT/"earlier_training_predictions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

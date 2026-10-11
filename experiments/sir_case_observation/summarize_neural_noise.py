"""Summarize report-noise fits and identify sensitive mixture integrations."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import betaln, logsumexp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent/"results"
COUNTRIES = ("CZE", "GRC", "MDA", "FIN", "NOR", "SWE")


def log_probabilities(counts, rates, amplitude, phi):
    c, mean, r = counts[:, None], amplitude*rates, 1/phi
    with np.errstate(divide="ignore", invalid="ignore"):
        count_term = np.where(c == 0, 0., c*np.log1p(r/mean))
    return -betaln(r, c+1)-np.log(c+r)-r*np.log1p(mean/r)-count_term


def main(args):
    out = args.directory
    fits = json.loads((out/"fits.json").read_text())
    training = pd.read_csv(out/"training_forecasts.csv", parse_dates=["date"])
    with np.load(out/"training_intensities.npz") as saved:
        rates = saved["intensity"]
    diagnostics = []
    for period, fit in fits.items():
        selected = (np.ones(len(training), dtype=bool) if period == "all_training_dates" else
                    training.date < pd.Timestamp("2021-01-01"))
        frame, bank = training[selected], rates[selected]
        lp = log_probabilities(frame.cases.to_numpy(), bank, fit["amplitude"], fit["phi"])
        log_total = logsumexp(lp, axis=1)
        weights = np.exp(lp-log_total[:, None])
        log_half = [logsumexp(part, axis=1)-np.log(part.shape[1]) for part in np.array_split(lp, 2, axis=1)]
        for j, (_, row) in enumerate(frame.iterrows()):
            diagnostics.append(dict(period=period, country=row.country, date=str(row.date.date()), cases=int(row.cases),
                                    mean_latent_intensity=float(bank[j].mean()),
                                    log_mixture_probability=float(log_total[j]-np.log(bank.shape[1])),
                                    inverse_sum_squared_mixture_weights=float(1/np.sum(weights[j]**2)),
                                    largest_mixture_weight=float(weights[j].max()),
                                    half_1_minus_half_2_log_probability=float(log_half[0][j]-log_half[1][j])))
    diagnostic = pd.DataFrame(diagnostics)
    diagnostic.to_csv(out/"mixture_integration_by_report.csv", index=False)
    predictions = pd.read_csv(out/"predictions.csv")
    ranks = pd.read_csv(out/"global_comparison.csv")
    summary = predictions.groupby(["period", "country"]).agg(
        reports=("observed_count", "size"), coverage_95=("inside_95", "mean"),
        min_propagation_fraction=("propagation_fraction", "min"), median_propagation_fraction=("propagation_fraction", "median"),
        max_propagation_fraction=("propagation_fraction", "max"),
        min_total_to_reporting_variance=("total_to_reporting_variance", "min"),
        median_total_to_reporting_variance=("total_to_reporting_variance", "median"),
        max_total_to_reporting_variance=("total_to_reporting_variance", "max"))
    primary = ranks[ranks.auxiliary_randomization.eq(0)].set_index(["period", "country"])
    summary = summary.join(primary[["tail_global_reference_rank", "dominant_feature", "mean", "energy", "energy_lag1"]])
    auxiliary = ranks.groupby(["period", "country"]).agg(min_auxiliary_rank=("tail_global_reference_rank", "min"),
                                                           max_auxiliary_rank=("tail_global_reference_rank", "max"))
    summary = summary.join(auxiliary)
    summary.to_csv(out/"summary.csv")
    poisson = pd.read_csv(RESULTS/"neural_weekly_forecast/predictions.csv")
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10., 5.), constrained_layout=True)
    sources = [(poisson, "泊松报告", "#30343B", -.20),
               (predictions[predictions.period.eq("all_training_dates")], "额外报告波动：全日期（积分敏感）", "#B56C35", 0.),
               (predictions[predictions.period.eq("observation_fit_before_first_window")], "额外报告波动：早期资料估计", "#456CA4", .20)]
    for frame, label, color, offset in sources:
        for j, country in enumerate(COUNTRIES):
            values = frame[frame.country.eq(country)].total_to_reporting_variance
            center = float(values.median())
            ax.errorbar(center, j+offset, xerr=np.array([[center-values.min()], [values.max()-center]]),
                        fmt="o", ms=5, capsize=3, color=color, label=label if j == 0 else None)
    ax.set_xscale("log")
    ax.set_yticks(np.arange(6), COUNTRIES)
    ax.invert_yaxis()
    ax.set_xlabel("总报告方差 / 条件平均报告噪声方差（中位数与周次范围，对数轴）")
    ax.axvline(1., color="#888888", lw=1., ls="--")
    ax.grid(axis="x", alpha=.13)
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle("同一神经 SIR：报告噪声假设大幅改变传播贡献\n额外波动只用原训练国家估计；早期资料仅指报告层参数，神经检查点保持原训练范围", fontsize=12)
    fig.savefig(out/"report_noise_variance_comparison.png", dpi=170)
    fig.savefig(out/"report_noise_variance_comparison.pdf")
    plt.close(fig)
    print(summary.to_string())
    print("Largest differences between simulation halves at the same fitted coefficients:")
    print(diagnostic.loc[diagnostic.half_1_minus_half_2_log_probability.abs().nlargest(8).index].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=RESULTS/"neural_report_noise")
    main(parser.parse_args())

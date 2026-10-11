"""Compare the same daily I features under different observation laws.

Also give a separate exact illustration: independent weekly innovations,
held constant for seven days, have lag-one squared-value correlation 6/7
after randomizing calendar phase. These are repeated weekly errors, not new
daily innovations conditional on the already recorded weekly report.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from weekly_reference import WINDOWS, ROOT, joint
from observation_intervals import COUNT_MEAN, PHI, rounded_report_moments

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/report_dependence"


def correlation(values, lag):
    left, right = values[..., :-lag], values[..., lag:]
    left = left-left.mean(axis=-1, keepdims=True)
    right = right-right.mean(axis=-1, keepdims=True)
    denominator = np.sqrt(np.sum(left*left, axis=-1)*np.sum(right*right, axis=-1))
    return np.divide(np.sum(left*right, axis=-1), denominator, out=np.zeros_like(denominator), where=denominator > 1e-20)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    weekly_dir = HERE/"results/weekly_reference"
    stored = pd.read_csv(weekly_dir/"feature_comparison.csv")
    rows, checks, arrays, energy_rows = [], [], {}, []
    for country in WINDOWS:
        with np.load(ROOT/f"experiments/sir_joint_residuals/results/{country}.npz") as saved:
            reference = joint.directions(saved["null_residual"], saved["null_covariance"])[0]
            observed = joint.directions(saved["observed_residual"], saved["observed_covariance"])[0]
            dates = pd.DatetimeIndex(saved["dates"][1:])
        report_mask = dates.weekday == 6
        contribution = 0.
        for label, selected in [("all_dates", np.ones(len(observed), dtype=bool)),
                                 ("report_dates", report_mask), ("other_dates", ~report_mask)]:
            target_energy = float(np.mean(observed[selected]**2))
            energy_values = np.mean(reference[:, selected]**2, axis=1)
            pilot, comparison = energy_values[::2], energy_values[1::2]
            median = float(np.median(pilot))
            energy_rows.append(dict(country=country, date_group=label, days=int(selected.sum()),
                                    observed_energy=target_energy,
                                    contribution_to_all_date_energy=target_energy*selected.sum()/len(observed),
                                    reference_q025=float(np.quantile(comparison, .025)),
                                    reference_median=float(np.median(comparison)),
                                    reference_q975=float(np.quantile(comparison, .975)),
                                    lower_reference_rank=joint.rank(-target_energy, -comparison),
                                    upper_reference_rank=joint.rank(target_energy, comparison),
                                    centered_reference_rank=joint.rank(abs(target_energy-median), abs(comparison-median))))
            if label != "all_dates":
                contribution += target_energy*selected.sum()/len(observed)
        if not np.isclose(contribution, np.mean(observed**2), rtol=1e-14, atol=1e-15):
            raise AssertionError("Weekday contributions do not sum to the original energy.")
        bank = {"original_SDE": reference}
        for model in ("persistence", "sir"):
            with np.load(weekly_dir/f"{country}_{model}.npz") as saved:
                if not np.array_equal(observed, saved["observed_old_I_z"]):
                    raise AssertionError("The observed daily I residuals changed between reference laws.")
                bank[f"weekly_{model}"] = saved["reference_old_I_z"].copy()
            with np.load(HERE/f"results/quantile_residuals/{country}_weekly_reference_{model}.npz") as saved:
                z = saved["randomized_quantile_reference"]
                centered_energy = z*z-1
                cross_products = (centered_energy[:, :-1]*centered_energy[:, 1:]).mean(axis=1)
                checks.append(dict(country=country, reference_law=f"weekly_{model}",
                                   mean_weekly_quantile_energy_cross_product=float(cross_products.mean()),
                                   mc_se=float(cross_products.std(ddof=1)/np.sqrt(len(cross_products))),
                                   expected_cross_product_under_report_model=0.))
        for law, residuals in bank.items():
            for lag in (1, 7):
                actual = float(correlation(observed[None]**2, lag)[0])
                values = correlation(residuals**2, lag)
                pilot, reference = values[::2], values[1::2]
                median = float(np.median(pilot))
                row = dict(country=country, reference_law=law, lag_days=lag, observed=actual,
                           reference_q025=float(np.quantile(reference, .025)), reference_median=float(np.median(reference)),
                           reference_q975=float(np.quantile(reference, .975)),
                           upper_reference_rank=joint.rank(actual, reference),
                           centered_reference_rank=joint.rank(abs(actual-median), abs(reference-median)))
                rows.append(row)
                arrays[f"{country}_{law}_lag{lag}"] = reference
                if law.startswith("weekly_"):
                    model = law.removeprefix("weekly_")
                    saved_row = stored[(stored.country == country)&(stored.model == model)&
                                       (stored.feature == f"bracket_I_energy_acf{lag}")].iloc[0]
                    for key in ("observed", "reference_q025", "reference_median", "reference_q975"):
                        if not np.isclose(row[key], saved_row[key], rtol=1e-10, atol=1e-12):
                            raise AssertionError("Correlation recomputation disagrees with the saved feature.")
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"daily_feature_reference_comparison.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT/"weekly_innovation_check.csv", index=False)
    pd.DataFrame(energy_rows).to_csv(OUT/"energy_by_report_day.csv", index=False)
    np.savez_compressed(OUT/"daily_feature_reference_values.npz", **arrays)

    seed = 2026100823
    rng = np.random.default_rng(seed)
    count = rng.negative_binomial(1/PHI, 1/(1+PHI*COUNT_MEAN), size=200_000)
    mean_q, variance_q = rounded_report_moments()
    weekly_z = (np.round(count/7., 2)-mean_q)/np.sqrt(variance_q)
    daily_z = np.repeat(weekly_z, 7)
    illustration = dict(seed=seed, independent_weeks=len(count), daily_points=len(daily_z),
                        weekly_energy_lag1=float(correlation(weekly_z**2, 1)),
                        repeated_daily_energy_lag1=float(correlation(daily_z**2, 1)),
                        stationarized_population_daily_lag1=6/7.,
                        explanation="With an independent uniformly random weekday phase, adjacent daily errors are from the same report with probability 6/7 and independent reports with probability 1/7. Their squared-value correlation is therefore 6/7. Once a report is known, repeating its error does not create fresh daily innovations.")
    (OUT/"held_report_illustration.json").write_text(json.dumps(illustration, indent=2)+"\n", encoding="utf-8")
    (OUT/"settings.json").write_text(json.dumps(dict(
        unchanged="Observed daily I residuals, lag definitions, component score and even/odd pilot/reference split.",
        changed="Reference law: original state-space SDE paths, or already saved weekly-report paths after the archived-data reconstruction.",
        scope="A descriptive reference-law comparison, not an isolated causal effect of smoothing and not a repeated-fit calibration claim. The weekly-innovation check uses an independent grid of report times; its finite-window sample correlation is not equated with a daily lag correlation.",
        separate_illustration="The held-report construction is deliberately elementary and is not asserted to equal the old neural daily residual formula.",
        weekday_energy="Partition the same original I residuals and original SDE references by the archived Sunday report dates. Component reference ranks are descriptive and not adjusted over countries or date groups; no new global test is defined."
    ), indent=2)+"\n", encoding="utf-8")
    print(result[result.lag_days.eq(1)].to_string(index=False))
    print(json.dumps(illustration))

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.2), constrained_layout=True)
    styles = [("original_SDE", "原状态空间 SDE 参考", "#71757D"),
              ("weekly_persistence", "周报告基准经重构", "#456CA4"),
              ("weekly_sir", "SIR 均值周报告经重构", "#B56C35")]
    countries = list(WINDOWS)
    for lag, ax in zip((1, 7), axes):
        part = result[result.lag_days.eq(lag)]
        for offset, (law, label, color) in zip((-.22, 0., .22), styles):
            rows = part[part.reference_law.eq(law)].set_index("country").loc[countries]
            values = rows.reference_median.to_numpy()
            ax.errorbar(np.arange(6)+offset, values,
                        yerr=np.vstack([values-rows.reference_q025, rows.reference_q975-values]),
                        fmt="o", color=color, capsize=3, ms=4, label=label)
        observed = part[part.reference_law.eq("original_SDE")].set_index("country").loc[countries].observed
        ax.plot(np.arange(6), observed, "x", ms=8, mew=1.7, color="#111111", label="同一实际日残差")
        ax.set_xticks(np.arange(6), countries)
        ax.set_ylabel("日感染者残差的能量相关")
        ax.set_title(f"滞后 {lag} 天", fontsize=11)
        ax.grid(axis="y", alpha=.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("固定实际残差，只更换参考生成方式\n点与竖线为参考中位数及中央 95% 区间，不是参数置信区间", fontsize=12)
    fig.savefig(OUT/"daily_dependence_reference.png", dpi=170)
    fig.savefig(OUT/"daily_dependence_reference.pdf")
    plt.close(fig)

    energy = pd.DataFrame(energy_rows)
    fig, ax = plt.subplots(figsize=(10., 4.5), constrained_layout=True)
    for offset, group, label, color in [(-.24, "all_dates", "原 60 日平均", "#71757D"),
                                        (0., "report_dates", "有新周报告的日期", "#B56C35"),
                                        (.24, "other_dates", "其他日期", "#456CA4")]:
        rows = energy[energy.date_group.eq(group)].set_index("country").loc[countries]
        ax.bar(np.arange(6)+offset, rows.observed_energy, width=.22, color=color, label=label)
    ax.axhline(1., color="#333333", ls="--", lw=1., label="参考平均能量约为 1")
    ax.set_xticks(np.arange(6), countries)
    ax.set_ylabel("原感染者残差的平均能量")
    ax.set_title("同一份总体低能量，可以包含报告日的较大偏离\n按归档日期分组；中心、尺度与原 SDE 参考不变", fontsize=12)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    fig.savefig(OUT/"energy_by_report_day.png", dpi=170)
    fig.savefig(OUT/"energy_by_report_day.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

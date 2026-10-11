"""Summarize saved full-path power comparisons without further simulation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neural_path_power import group_interval

OUT = Path(__file__).resolve().parent/"results/neural_path_power"
PRIMARY = ("report_only_floor_1", "tangent_floor_1")
PAIRS = (("tangent_floor_1", "report_only_floor_1"),
         ("tangent_floor_100", "report_only_floor_100"),
         ("tangent_floor_100", "tangent_floor_1"))


def main():
    settings = json.loads((OUT/"settings.json").read_text())
    groups = pd.read_csv(OUT/"group_rates.csv", keep_default_na=False)
    countries = settings["countries"]
    if set(groups.country) != set(countries):
        raise ValueError("Wait for all requested countries before making the final summary.")
    expected = (len(countries)*len(settings["targets"])*len(settings["methods"])
                *len(settings["statistics"])*settings["reference_groups"])
    if len(groups) != expected:
        raise ValueError("Saved group results are incomplete.")
    for country in countries:
        with np.load(OUT/f"{country}_ranks.npz") as saved:
            ranks = saved["ranks"]
        expected_shape = (len(settings["targets"]), settings["reference_groups"],
                          settings["targets_per_group"], len(settings["methods"]),
                          len(settings["statistics"]))
        if ranks.shape != expected_shape or not np.isfinite(ranks).all() or np.any((ranks <= 0.)|(ranks > 1.)):
            raise ValueError("Saved ranks are incomplete or invalid.")
        stored_rates = (ranks <= .05).mean(axis=2)
        for t, target in enumerate(settings["targets"]):
            for m, method in enumerate(settings["methods"]):
                for s, statistic in enumerate(settings["statistics"]):
                    part = groups[groups.country.eq(country)&groups.target.eq(target)&
                                  groups.method.eq(method)&groups.statistic.eq(statistic)].sort_values("group")
                    if not np.allclose(part.rate, stored_rates[t, :, m, s], rtol=0., atol=1e-14):
                        raise ValueError("Saved group rates disagree with their path ranks.")

    # Regenerate intervals from saved decisions. This includes the conservative
    # nonzero interval for identical group means; no simulated paths change.
    rows, paired = [], []
    for (country, target, statistic), part in groups.groupby(["country", "target", "statistic"], sort=False):
        table = part.pivot(index="group", columns="method", values="rate")
        if table.shape != (settings["reference_groups"], len(settings["methods"])) or table.isna().any().any():
            raise ValueError("Missing or repeated group/method results.")
        for method in settings["methods"]:
            rows.append(dict(country=country, target=target, method=method, statistic=statistic,
                             reference_groups=settings["reference_groups"],
                             targets=settings["independent_target_paths"],
                             **group_interval(table[method], probability=True)))
        for first, second in PAIRS:
            interval = group_interval(table[first]-table[second])
            paired.append(dict(country=country, target=target, first_method=first, second_method=second,
                               statistic=statistic, difference=interval.pop("rate"), **interval))
    comparison, paired = pd.DataFrame(rows), pd.DataFrame(paired)
    comparison.to_csv(OUT/"comparison.csv", index=False)
    paired.to_csv(OUT/"paired.csv", index=False)
    primary = comparison[comparison.method.isin(PRIMARY)].pivot(
        index=["country", "target", "statistic"], columns="method", values="rate")
    primary.to_csv(OUT/"primary_comparison.csv")

    # These are six specified histories, not a random sample of countries.
    # Keep the equal-country averages descriptive; country-specific paired
    # intervals use independent reference groups as their sampling units.
    average = comparison.groupby(["target", "statistic", "method"], sort=False).rate.mean().unstack("method")
    average.to_csv(OUT/"six_history_descriptive_averages.csv")
    checks = pd.read_csv(OUT/"checks.csv", keep_default_na=False)
    check_summary = checks.groupby(["law", "method"], sort=False)[
        ["reports_using_floor_fraction", "paths_using_floor_fraction",
         "latent_forecasts_with_clipping", "reconstructed_sundays_with_clipping"]].max()
    check_summary.to_csv(OUT/"maximum_checks_across_countries.csv")

    statistics = settings["statistics"]
    targets = settings["targets"]
    titles = ["Mean energy (upper tail)", "Five features: median / SD", "Five features: equal tails"]
    labels = ["Null", r"SIR $\sigma\times1.25$", r"SIR $\beta+0.001$",
              r"SIR $\beta+0.005$", r"Report $\phi\times1.5625$"]
    colors = ("#456CA4", "#BB713B", "#4D876A", "#8B63A3", "#B55862", "#647E88")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), constrained_layout=True, sharey=True)
    selected = paired[paired.first_method.eq(PRIMARY[1])&paired.second_method.eq(PRIMARY[0])]
    for ax, statistic, title in zip(axes, statistics, titles):
        for i, (country, color) in enumerate(zip(countries, colors)):
            part = selected[selected.country.eq(country)&selected.statistic.eq(statistic)].set_index("target").loc[targets]
            ax.errorbar(100*part.difference, np.arange(len(targets))+(i-2.5)*.10,
                        xerr=100*np.vstack([part.difference-part.ci_low, part.ci_high-part.difference]),
                        fmt="o", ms=4, capsize=2, color=color, label=country)
        ax.axvline(0., color="#777777", lw=1., ls="--")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Tangent minus report-only scale (percentage points)", fontsize=9)
        ax.set_yticks(np.arange(len(targets)), labels)
        ax.grid(axis="x", alpha=.13)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncol=6, frameon=False)
    fig.suptitle("Complete weekly report paths: benefits depend on the departure and statistic\n"
                 "Fixed neural SIR and NB reporting; variance floor 1; paired approximate 95% group intervals", fontsize=12)
    fig.savefig(OUT/"complete_path_scale_benefit.png", dpi=180)
    fig.savefig(OUT/"complete_path_scale_benefit.pdf")
    plt.close(fig)
    (OUT/"figure_scope.txt").write_text(
        "All six specified initial histories and all five targets are shown. Each country uses 100 independent groups, "
        "499 reference paths and 50 target paths per law per group. Paired intervals condition on the independent fixed "
        "feature pilot, include reference-threshold variability, and have no simultaneous adjustment. Group-t intervals "
        "are approximate; identical group means use a conservative nonzero bounded-event interval conditional on the "
        "first group value. The descriptive country averages are not estimates for a population of countries. The "
        "network and reporting coefficients are fixed; model refitting uncertainty is not measured.\n", encoding="utf-8")
    print("Six-history descriptive averages (%):")
    print((100*average[list(PRIMARY)]).round(3).to_string())
    print("Null range (%), primary methods and all statistics:",
          (100*comparison[comparison.target.eq("null")&comparison.method.isin(PRIMARY)].rate).agg(["min", "max"]).to_dict())
    print("Maximum state clipping counts:", checks[["latent_forecasts_with_clipping", "reconstructed_sundays_with_clipping"]].max().to_dict())


if __name__ == "__main__":
    main()

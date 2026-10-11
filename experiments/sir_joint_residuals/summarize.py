"""Summarize saved joint SIR residual results and draw the two figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
COUNTRIES = ["CZE", "GRC", "MDA", "FIN", "NOR", "SWE"]
NAMES = ["Czechia", "Greece", "Moldova", "Finland", "Norway", "Sweden"]
BLUE, RED, GREY = "#236192", "#BA4A24", "#B9C4CC"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 180,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def main():
    energy = pd.read_csv(OUT / "energy_comparison.csv").set_index(["country", "method"])
    features = pd.read_csv(OUT / "feature_comparison.csv").set_index(["country", "method"])
    anchors = pd.read_csv(OUT / "conditional_reconstruction_comparison.csv")
    direct = pd.read_csv(OUT / "direct_checks.csv")
    geometry = pd.read_csv(OUT / "geometry.csv").set_index("country")
    rows = []
    inverse_errors = []
    for country in COUNTRIES:
        a = anchors[anchors.country.eq(country)]
        c = direct[direct.country.eq(country)]
        i = energy.loc[country, "I_tangent"]
        w = energy.loc[country, "weak_tangent"]
        row = dict(country=country, I_mean_energy=i.observed,
                   weak_mean_energy=w.observed, weak_reference_median=w.reference_median,
                   fixed_both_energy_rank=energy.loc[(country, "fixed_both"), "centered_rank"],
                   diagonal_energy_rank=energy.loc[(country, "diagonal_tangent"), "centered_rank"],
                   full_energy_rank=energy.loc[(country, "full_tangent"), "centered_rank"],
                   I_six_feature_rank=features.loc[(country, "I_six_features"), "reference_rank"],
                   joint_feature_rank=features.loc[(country, "joint_twelve_features"), "reference_rank"],
                   weak_covariance_mc_ratio_min=c.tangent_to_mc_weak_variance.min(),
                   weak_covariance_mc_ratio_max=c.tangent_to_mc_weak_variance.max(),
                   observed_in_original_pointwise_95=int(((a.observed_weak_z >= a.original_q025) &
                                                         (a.observed_weak_z <= a.original_q975)).sum()),
                   observed_in_reconstructed_pointwise_95=int(((a.observed_weak_z >= a.reconstructed_q025) &
                                                              (a.observed_weak_z <= a.reconstructed_q975)).sum()),
                   original_conditional_mean_energy=a.original_reference_energy.mean(),
                   reconstructed_conditional_mean_energy=a.reconstructed_reference_energy.mean(),
                   max_reconstruction_identity_error=geometry.loc[country, "reconstruction_observed_max_abs"])
        rows.append(row)
        with np.load(OUT/f"{country}.npz") as saved:
            r, cov = saved["observed_residual"], saved["observed_covariance"]
            full = np.einsum("ki,ki->k", r, np.linalg.solve(cov, r[..., None])[..., 0])/2
            inverse_errors.append(abs(full.mean()-energy.loc[(country, "full_tangent"), "observed"])/full.mean())
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv", index=False)
    checks = dict(observed_covariance_inverse_relative_error_max=max(inverse_errors),
                  tangent_to_mc_weak_variance_min=direct.tangent_to_mc_weak_variance.min(),
                  tangent_to_mc_weak_variance_max=direct.tangent_to_mc_weak_variance.max(),
                  zero_noise_center_bias_max_in_weak_mc_sd=abs(direct.zero_noise_bias_in_weak_mc_sd).max(),
                  observed_reconstruction_identity_max_abs=geometry.reconstruction_observed_max_abs.max(),
                  pointwise_original_covered=int(summary.observed_in_original_pointwise_95.sum()),
                  pointwise_reconstructed_covered=int(summary.observed_in_reconstructed_pointwise_95.sum()),
                  pointwise_comparisons=len(anchors),
                  local_reconstruction_negative_incidence_fraction_max=anchors.negative_implied_incidence_fraction.max(),
                  local_reconstruction_S_outside_bounds_max=anchors.reconstructed_S_outside_bounds.max())
    if checks["observed_covariance_inverse_relative_error_max"] > 1e-8:
        raise AssertionError("The ordered whitening and direct matrix inverse disagree.")
    (OUT/"numerical_checks.json").write_text(json.dumps(checks, indent=2)+"\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.1), gridspec_kw={"width_ratios": [1.03, 1]})
    ax = axes[0]
    x = np.arange(len(COUNTRIES))
    for method, offset, color, label in (("I_tangent", -.12, BLUE, "Observed infection direction"),
                                         ("weak_tangent", .12, RED, "Observed remaining S direction")):
        values = energy.xs(method, level="method").reindex(COUNTRIES)
        median = values.reference_median.to_numpy()
        errors = np.vstack([median-values.reference_q025, values.reference_q975-median])
        ax.errorbar(x+offset, median, yerr=errors, fmt="_", color=color, alpha=.35,
                    capsize=3, linewidth=2)
        ax.scatter(x+offset, values.observed, color=color, s=48, label=label, zorder=4)
    ax.axhline(1, color="#777777", linestyle=":", linewidth=1)
    ax.set(yscale="log", ylim=(.035, 22000), xticks=x, xticklabels=COUNTRIES,
           ylabel="Mean squared standardized residual",
           title="A. Small infection residuals, large joint discrepancies")
    ax.legend(loc="upper left", bbox_to_anchor=(-.02, -.13), frameon=False, fontsize=10)
    ax.text(0, -.36, "Faint bars: central 95% of original reference energies",
            transform=ax.transAxes, fontsize=9, color="#666666")

    ax = axes[1]
    a = anchors[anchors.country.eq("CZE")]
    midpoint = (a.reconstructed_q025+a.reconstructed_q975)/2
    ax.errorbar(a.offset, midpoint,
                yerr=np.vstack([midpoint-a.reconstructed_q025, a.reconstructed_q975-midpoint]),
                fmt="none", ecolor=GREY, elinewidth=7, capsize=5,
                label="Reconstructed S: pointwise 95%")
    midpoint = (a.original_q025+a.original_q975)/2
    ax.errorbar(a.offset, midpoint,
                yerr=np.vstack([midpoint-a.original_q025, a.original_q975-midpoint]),
                fmt="_", color=BLUE, elinewidth=2, capsize=4,
                label="Original simulator: pointwise 95%")
    ax.scatter(a.offset, a.observed_weak_z, color=RED, s=46, zorder=5, label="Observed")
    ax.axhline(0, color="#777777", linestyle=":", linewidth=1)
    ax.set(xlabel="Transition index in the Czech window", ylabel="Standardized remaining S residual",
           title="B. Reconstructing S changes the reference range")
    ax.legend(loc="upper left", bbox_to_anchor=(-.02, -.13), frameon=False, fontsize=9, ncol=1)
    fig.subplots_adjust(left=.075, right=.99, top=.9, bottom=.25, wspace=.27)
    fig.savefig(OUT/"joint_residual_findings.png", bbox_inches="tight")
    fig.savefig(OUT/"joint_residual_findings.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13.3, 7.1), sharex=True)
    for ax, country, name in zip(axes.flat, COUNTRIES, NAMES):
        a = anchors[anchors.country.eq(country)]
        midpoint = (a.reconstructed_q025+a.reconstructed_q975)/2
        ax.errorbar(a.offset, midpoint,
                    yerr=np.vstack([midpoint-a.reconstructed_q025, a.reconstructed_q975-midpoint]),
                    fmt="none", ecolor=GREY, elinewidth=6, capsize=4)
        midpoint = (a.original_q025+a.original_q975)/2
        ax.errorbar(a.offset, midpoint,
                    yerr=np.vstack([midpoint-a.original_q025, a.original_q975-midpoint]),
                    fmt="_", color=BLUE, elinewidth=2, capsize=3)
        ax.scatter(a.offset, a.observed_weak_z, color=RED, s=33, zorder=5)
        ax.axhline(0, color="#888888", linestyle=":", linewidth=.8)
        row = summary[summary.country.eq(country)].iloc[0]
        ax.set_title(f"{name}: {row.observed_in_original_pointwise_95}/8 to {row.observed_in_reconstructed_pointwise_95}/8 inside intervals")
    for ax in axes[-1]:
        ax.set_xlabel("Transition index")
    fig.supylabel("Remaining S residual (standardized)", x=.008)
    handles = [Line2D([0], [0], color=GREY, linewidth=6, label="S reconstructed from the same simulated I: pointwise 95%"),
               Line2D([0], [0], color=BLUE, linewidth=2, label="Original simulator: pointwise 95%"),
               Line2D([0], [0], marker="o", color=RED, linestyle="none", label="Observed")]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False)
    fig.suptitle("Fixed starting states, histories, I draws, residual centers and covariance weights", y=.985)
    fig.tight_layout(rect=(.015, .13, 1, .95))
    fig.savefig(OUT/"conditional_reconstruction.png", bbox_inches="tight")
    fig.savefig(OUT/"conditional_reconstruction.pdf", bbox_inches="tight")
    plt.close(fig)
    print(summary.to_string(index=False))
    print(json.dumps(checks))

    mechanism_path = OUT/"self_generated_comparison.csv"
    if mechanism_path.exists():
        own = pd.read_csv(mechanism_path)
        full = own[own.method.eq("full_tangent")]
        scalar = own[own.method.eq("I_tangent")]
        total = int(full.independent_targets.sum())
        before = int(full.original_upper_exceedances.sum())
        after = int(full.reconstructed_upper_exceedances.sum())
        flow = pd.read_csv(OUT/"flow_reference_comparison.csv")
        flow = flow[flow.method.eq("I_tangent")].set_index("country")
        followup_rows = []
        for country in COUNTRIES:
            old = energy.loc[(country, "I_tangent")]
            new = flow.loc[country]
            followup_rows.append(dict(country=country, observed_I_energy=old.observed,
                                      original_reference_median=old.reference_median,
                                      flow_reconstructed_reference_median=new.reference_median,
                                      flow_reconstructed_reference_q025=new.reference_q025,
                                      flow_reconstructed_reference_q975=new.reference_q975,
                                      descriptive_centered_rank=new.centered_rank))
        pd.DataFrame(followup_rows).to_csv(OUT/"processing_sensitivity_summary.csv", index=False)
        mechanism_summary = dict(total_simulated_targets=total,
                                 original_joint_exceedances=before,
                                 reconstructed_joint_exceedances=after,
                                 original_I_exceedances=int(scalar.original_upper_exceedances.sum()),
                                 reconstructed_I_exceedances=int(scalar.reconstructed_upper_exceedances.sum()),
                                 targets_with_nonnegative_implied_cases=int(full.targets_with_nonnegative_implied_cases.sum()),
                                 reconstructed_valid_exceedances=int(full.reconstructed_valid_exceedances.sum()),
                                 scope="Descriptive paired comparison with fixed, shared reference banks; no repeated-fit calibration claim.")
        (OUT/"mechanism_summary.json").write_text(json.dumps(mechanism_summary, indent=2)+"\n", encoding="utf-8")
        # This explanatory figure is for the Chinese research discussion.
        with plt.rc_context({"font.family": "Microsoft YaHei", "axes.unicode_minus": False}):
            fig, ax = plt.subplots(figsize=(8.3, 5.2))
            bars = ax.bar([0, 1], [100*before/total, 100*after/total],
                          color=[BLUE, RED], width=.48)
            for i, (bar, count) in enumerate(zip(bars, (before, after))):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2.5,
                        f"{100*count/total:.2f}%\n{count:,} / {total:,}",
                        ha="center", va="bottom", fontsize=12)
            ax.axhline(5, linestyle=":", linewidth=1, color="#888888")
            ax.set(ylim=(0, 118), xlim=(-.65, 1.65),
                   xticks=[0, 1], xticklabels=["原模型生成的两个状态", "保留感染者，按数据公式重算易感者"],
                   ylabel="联合能量超过原参考阈值的路径比例（%）",
                   title="仅改变重构关系，就足以触发联合异常")
            fig.text(.1, .025, "六个既有窗口，每个窗口 2,500 条目标路径；参考路径与目标路径独立。\n感染者路径和评分规则保持不变。本图不表示重构后程序的误报率。",
                     fontsize=10, color="#555555")
            fig.subplots_adjust(left=.12, right=.98, bottom=.2, top=.88)
            fig.savefig(OUT/"self_generated_check.png", bbox_inches="tight")
            fig.savefig(OUT/"self_generated_check.pdf", bbox_inches="tight")
            plt.close(fig)
        print(json.dumps(mechanism_summary))


if __name__ == "__main__":
    main()

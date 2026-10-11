"""Display the direct conditional comparison without hiding unfavorable targets."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent/"results"
OUT = RESULTS/"neural_conditional_direct"


def main():
    paired = pd.read_csv(OUT/"paired.csv", keep_default_na=False)
    profiles = pd.read_csv(RESULTS/"neural_conditional_weights/scale_profiles.csv")
    comparison = pd.read_csv(OUT/"comparison.csv", keep_default_na=False)
    primary = comparison[comparison.phi.eq(.096)].pivot(index="target", columns="method", values="rate")
    primary.to_csv(OUT/"primary_comparison.csv")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1.35]})
    profile = profiles[profiles.phi.eq(.096)]
    axes[0].bar(np.arange(len(profile)), profile.full_to_simple, color="#456CA4", width=.65)
    axes[0].axhline(1., color="#777777", lw=1., ls="--")
    axes[0].set_xticks(np.arange(len(profile)), profile.country)
    axes[0].set_ylabel("Full variance / report variance at the mean")
    axes[0].set_title("Different weights at six initial histories\nNB reporting dispersion = 0.096", fontsize=10)
    targets = ["null", "SIR_sigma_times_1.25", "SIR_beta_plus_0.005", "common_report_variance_times_1.5625"]
    labels = ["Null", r"SIR $\sigma\times1.25$", r"SIR $\beta+0.005$", "Common variance\nincrease"]
    for phi, offset, color in ((.096, -.09, "#456CA4"), (.164, .09, "#B56C35")):
        rows = paired[paired.phi.eq(phi)&paired.first_method.eq("tangent_report_variance")&
                      paired.second_method.eq("report_variance_at_mean")].set_index("target").loc[targets]
        axes[1].errorbar(np.arange(len(targets))+offset, 100*rows.difference,
                         yerr=100*np.vstack([rows.difference-rows.ci_low, rows.ci_high-rows.difference]),
                         fmt="o", capsize=3, ms=5, color=color, label=f"Reporting dispersion {phi:g}")
    axes[1].axhline(0., color="#777777", lw=1., ls="--")
    axes[1].set_xticks(np.arange(len(targets)), labels, fontsize=9)
    axes[1].set_ylabel("Tangent minus simple scale (percentage points)")
    axes[1].set_title("The benefit depends on the departure\nDirect SIR simulation; paired 95% intervals", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes:
        ax.grid(axis="y", alpha=.13)
        ax.set_axisbelow(True)
    fig.suptitle("One next-report forecast at each of six recorded histories\nFixed network and observation coefficients; 10,000 comparisons, 499 fresh references per comparison", fontsize=11)
    fig.savefig(OUT/"conditional_scale_benefit.png", dpi=180)
    fig.savefig(OUT/"conditional_scale_benefit.pdf")
    plt.close(fig)
    print(primary.to_string())


if __name__ == "__main__":
    main()

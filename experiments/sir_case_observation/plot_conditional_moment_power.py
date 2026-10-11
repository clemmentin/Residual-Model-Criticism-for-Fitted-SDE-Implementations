r"""Plot the saved conditional-moment comparison; no simulations are run.

Run from the repository root:
    .\.venv\Scripts\python.exe -B experiments/sir_case_observation/plot_conditional_moment_power.py

Top: CE_IQR rejection rates and the saved pointwise group-based 95% intervals.
Bottom: empirical upper tails of the same 2500 pilot paths under each residual
rule. These selected-country results condition on the pilots and Gaussian bank.
Only countries with completed ranks files are plotted. Writes PDF and PNG into
the selected result directory; --out-dir can select the small smoke-run output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
COLORS = ("#21618C", "#C65D21")
METHOD_LABELS = ("Zero-input centre + local variance", "Simulation mean + variance")
COUNTRY_LABELS = {"CZE": "Czechia", "GRC": "Greece", "MDA": "Moldova",
                  "FIN": "Finland", "NOR": "Norway", "SWE": "Sweden"}
TARGET_LABELS = {"sigma_times_1.25": "Latent noise × 1.25",
                 "beta_plus_0.001": "Infection rate + 0.001/day",
                 "beta_plus_0.005": "Infection rate + 0.005/day",
                 "report_phi_times_1.5625": "Report dispersion × 1.5625"}


def main(out):
    settings = json.loads((out/"settings.json").read_text(encoding="utf-8"))
    countries = [c for c in settings["countries"] if (out/f"{c}_ranks.npz").exists()]
    if not countries:
        raise ValueError("No completed country ranks are available yet.")
    if len(settings["methods"]) != 2:
        raise ValueError("This figure expects the two saved residual rules.")
    alternatives = [law for law in settings["targets"] if law != "null"]
    rates = pd.read_csv(out/"rates.csv")
    energy_index = settings["features"].index("energy_mean")
    with plt.rc_context({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, axes = plt.subplots(2, len(countries), figsize=(6.1*len(countries), 8.6), squeeze=False)
        for column, country in enumerate(countries):
            ax = axes[0, column]
            for m, method in enumerate(settings["methods"]):
                selected = rates.loc[(rates.country == country) & (rates.method == method)
                                     & (rates.statistic == "CE_IQR")].set_index("target").loc[alternatives]
                estimate = selected.rate.to_numpy()*100
                low, high = selected.ci_low.to_numpy()*100, selected.ci_high.to_numpy()*100
                y = np.arange(len(alternatives)) + (-.12 if m == 0 else .12)
                ax.errorbar(estimate, y, xerr=np.stack((estimate-low, high-estimate)),
                            fmt="o" if m == 0 else "s", color=COLORS[m], ms=5.5,
                            capsize=3, elinewidth=1.3, zorder=3)
            ax.set_yticks(np.arange(len(alternatives)), [TARGET_LABELS.get(t, t) for t in alternatives])
            ax.invert_yaxis()
            ax.set_xlim(-2, 102)
            ax.set_xticks(np.arange(0, 101, 20))
            ax.set_xlabel("Detection rate (%)")
            ax.set_title(f"{COUNTRY_LABELS.get(country, country)}: five-feature IQR score", pad=12)
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)

            ax = axes[1, column]
            zero_notes = []
            with np.load(out/f"{country}_pilot.npz") as saved:
                pilot = saved["features"][:, :, energy_index]
            for m, method in enumerate(settings["methods"]):
                energy = pilot[:, m]
                if np.any(~np.isfinite(energy)) or np.any(energy < 0):
                    raise ValueError(f"{country} {method}: invalid pilot energy.")
                ordered, first_indices = np.unique(np.sort(energy), return_index=True)
                positive = ordered > 0
                survival = (len(energy)-first_indices)/len(energy)
                ax.step(ordered[positive], survival[positive], where="pre", color=COLORS[m], lw=1.7)
                if np.any(energy == 0):
                    zero_notes.append(f"{METHOD_LABELS[m]}: {np.sum(energy == 0)} zero values")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(.7/len(pilot), 1.05)
            ax.set_xlabel("Mean residual energy E (log scale)")
            ax.set_ylabel("Fraction of pilot paths with energy ≥ E")
            ax.set_title(f"{COUNTRY_LABELS.get(country, country)}: pilot energy tails", pad=12)
            ax.grid(which="major", alpha=.2)
            if zero_notes:
                ax.text(.02, .04, "\n".join(zero_notes), transform=ax.transAxes, fontsize=8)

        handles = [Line2D([0], [0], color=COLORS[m], marker="o" if m == 0 else "s", lw=1.5,
                          label=METHOD_LABELS[m]) for m in range(2)]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .975),
                   ncol=2 if len(countries) > 1 else 1, frameon=False, fontsize=10)
        fig.suptitle("Residual rule comparison", y=.998, fontsize=15)
        footer = (f"{settings['reference_groups']} reference groups; {settings['references_per_group']} references and "
                  f"{settings['targets_per_group']} targets per group; {settings['inner_draws']} shared inner draws.\n"
                  "Bars: pointwise 95% group intervals, conditional on the fixed pilots and Gaussian bank. "
                  "Pilot tails are descriptive.")
        fig.text(.5, .018, footer, ha="center", va="bottom", fontsize=8.5)
        fig.tight_layout(rect=(.01, .085, .99, .92), h_pad=2.5, w_pad=2.5)
        stem = out/"conditional_moment_comparison"
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)
    print(f"Plotted {', '.join(countries)} to {stem}.pdf and .png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/conditional_moment_power_20261010")
    main(parser.parse_args().out_dir)

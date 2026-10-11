"""Show cumulative report residuals under complete matched reference paths."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from neural_report_paths import standardized

HERE = Path(__file__).resolve().parent
OUT = HERE/"results/neural_report_paths"
MODEL = "NB_early_observation_fit"


def main(out_dir=None):
    destination = OUT if out_dir is None else Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(OUT/"global_comparison.csv")
    table[table.model.eq(MODEL)&table.method.isin(["report_only_floor_1", "tangent_floor_1"])].to_csv(destination/"main_weight_comparison.csv", index=False)
    settings = json.loads((OUT/"settings.json").read_text())
    amplitude, phi = settings["models"][MODEL]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 6.7), constrained_layout=True)
    for row, country in enumerate(("CZE", "FIN")):
        with np.load(OUT/f"{country}_{MODEL}.npz") as saved:
            observed, _ = standardized(saved["observed_counts"], saved["observed_latent_centers"],
                                       saved["observed_tangent_variances"], amplitude, phi, "tangent", 1.)
            reference, _ = standardized(saved["reference_counts"][1::2], saved["reference_latent_centers"][1::2],
                                        saved["reference_tangent_variances"][1::2], amplitude, phi, "tangent", 1.)
        n, root = len(observed), np.sqrt(len(observed))
        for column, (target, bank, label) in enumerate((
            (np.cumsum(observed)/root, np.cumsum(reference, axis=1)/root, "Cumulative signed residual"),
            (np.cumsum(observed**2-1)/root, np.cumsum(reference**2-1, axis=1)/root, r"$C_E(n)=K^{-1/2}\sum_{k<n}(z_k^2-1)$"))):
            ax, x = axes[row, column], np.arange(1, n+1)
            ax.fill_between(x, np.quantile(bank, .025, axis=0), np.quantile(bank, .975, axis=0),
                            color="#BFCBDD", alpha=.65, label="Pointwise 95% reference interval")
            ax.plot(x, np.median(bank, axis=0), color="#777777", ls="--", lw=1.1, label="Reference median")
            ax.plot(x, target, color="#30343B", marker="o", ms=4, lw=1.8, label="Observed reports")
            ax.axhline(0., color="#999999", lw=.8)
            ax.set_title(f"{country}: {label}", fontsize=11)
            ax.set_xlabel("New weekly report")
            ax.set_xticks(x)
            ax.grid(axis="y", alpha=.13)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Residual curves for weekly reports\nFixed neural and report parameters; propagated scale, variance floor 1", fontsize=12)
    fig.savefig(destination/"matched_report_cumulative_curves.png", dpi=180)
    fig.savefig(destination/"matched_report_cumulative_curves.pdf")
    plt.close(fig)
    (destination/"figure_scope.txt").write_text("CZE and FIN were chosen for illustration after examining all six original windows. The shaded regions are pointwise fixed-model reference intervals, not simultaneous bands or intervals for fitted-parameter uncertainty. All six windows, all weighting variants and both feature-score transformations remain in the tables.\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    main(parser.parse_args().out_dir)

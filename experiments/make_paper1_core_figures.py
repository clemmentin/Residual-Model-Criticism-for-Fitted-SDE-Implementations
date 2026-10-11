"""Rebuild the core figures for the paper.

The script uses only deterministic synthetic constructions and frozen CSV
artifacts already cited by the paper.  Run it from any working directory with

    python experiments/make_paper1_core_figures.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "output" / "figures"
TEMPORAL_NORDIC_DIR = (
    ROOT
    / "cache"
    / "summaries"
    / "sde_native_temporal_audit"
    / "nordic_four_block_B5000_frozen"
    / "temporal_windows"
)
SHORT_NORDIC_DIR = (
    ROOT
    / "cache"
    / "summaries"
    / "sde_native_short_window_audit"
    / "nordic_split30_B5000_frozen"
    / "short_windows"
)

BLUE = "#31688e"
RED = "#bd2732"
GREY = "#555555"
MID_GREY = "#8a8a8a"
LIGHT_GREY = "#d7d7d7"
COUNTRY_COLORS = ["#3b6fb6", "#7b5ba7", "#c4423f"]
COUNTRY_MARKERS = ["o", "s", "^"]
REFERENCE_BLUE = BLUE


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{stem}.pdf")
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=220)
    plt.close(fig)


def lag_correlation(values: np.ndarray) -> float:
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def audit_metrics(values: np.ndarray) -> np.ndarray:
    return np.array(
        [
            abs(np.std(values, ddof=1) - 1.0),
            abs(lag_correlation(values)),
            abs(lag_correlation(values**2)),
        ]
    )


def make_motivation_figure() -> None:
    # A paired Gaussian construction gives standard-normal marginals and
    # near-zero signed lag correlation while retaining moderate dependence in
    # adjacent squared coordinates.  The fixed seed gives a non-boundary
    # illustrative rejection (p=0.033 with 999 evaluation paths).
    rng = np.random.default_rng(1001)
    shocks = rng.normal(size=30)
    independent = rng.normal(size=30)
    signs = rng.choice([-1.0, 1.0], size=30)
    rho = 0.5
    observed = np.empty(60)
    observed[0::2] = shocks
    observed[1::2] = signs * (
        rho * shocks + np.sqrt(1.0 - rho**2) * independent
    )

    pilot_rng = np.random.default_rng(20260717)
    pilot = np.array([audit_metrics(pilot_rng.normal(size=60)) for _ in range(500)])
    centres = np.median(pilot, axis=0)
    scales = np.std(pilot, axis=0, ddof=1)

    evaluation_rng = np.random.default_rng(1)
    evaluation = np.array(
        [audit_metrics(evaluation_rng.normal(size=60)) for _ in range(999)]
    )
    evaluation_scores = np.max((evaluation - centres) / scales, axis=1)
    observed_score = float(np.max((audit_metrics(observed) - centres) / scales))
    rank_p = (1 + np.sum(evaluation_scores >= observed_score)) / 1000

    ordered = np.sort(observed)
    probabilities = (np.arange(1, len(ordered) + 1) - 0.5) / len(ordered)
    normal = NormalDist()
    gaussian_quantiles = np.array([normal.inv_cdf(float(p)) for p in probabilities])
    acf = lag_correlation(observed)
    squared_acf = lag_correlation(observed**2)
    scale = np.std(observed, ddof=1)

    # Integrating the same paired-sign coordinates gives a path-level view.
    # Choose its scale so that the descriptive path R-squared rounds to 0.94.
    time = np.arange(61)
    mean_path = (
        0.95 * np.sin(time / 4.7)
        + 0.45 * np.sin(time / 9.2)
        + 0.018 * time
    )
    cumulative_coordinates = np.concatenate([[0.0], np.cumsum(observed)])

    def path_r_squared(noise_scale: float) -> float:
        path = mean_path + noise_scale * cumulative_coordinates
        return 1.0 - np.sum((path - mean_path) ** 2) / np.sum(
            (path - np.mean(path)) ** 2
        )

    lower, upper = 0.0, 1.0
    while path_r_squared(upper) > 0.94:
        upper *= 2.0
    for _ in range(80):
        midpoint = (lower + upper) / 2.0
        if path_r_squared(midpoint) > 0.94:
            lower = midpoint
        else:
            upper = midpoint
    path = mean_path + ((lower + upper) / 2.0) * cumulative_coordinates
    r_squared = path_r_squared((lower + upper) / 2.0)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.0), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(time, path, color=RED, linewidth=2.0, label="observed path")
    ax.plot(time, mean_path, color=BLUE, linestyle="--", linewidth=1.7, label="reference mean path")
    ax.set(xlabel="observation index", ylabel="state")
    ax.set_title("(a) Mean evolution\nfit looks acceptable", loc="left")
    ax.text(
        0.04,
        0.90,
        rf"path fit $R^2={r_squared:.2f}$",
        transform=ax.transAxes,
        color=GREY,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": MID_GREY},
    )
    ax.legend(frameon=False, loc="lower right")

    ax = axes[0, 1]
    ax.scatter(gaussian_quantiles, ordered, s=23, color=MID_GREY, alpha=0.85)
    limits = (-2.55, 2.55)
    ax.plot(limits, limits, linestyle="--", color=GREY, linewidth=1.2)
    ax.set(xlim=limits, ylim=limits, xlabel="reference Gaussian quantiles", ylabel="standardized-residual quantiles")
    ax.set_title("(b) Marginal variation\none-dimensional fit looks acceptable", loc="left")
    ax.text(0.04, 0.93, f"sample scale = {scale:.2f}", transform=ax.transAxes, va="top", color=GREY)

    ax = axes[1, 0]
    previous_energy = observed[:-1] ** 2
    current_energy = observed[1:] ** 2
    within_pair = np.arange(len(previous_energy)) % 2 == 0
    ax.scatter(
        previous_energy[~within_pair],
        current_energy[~within_pair],
        s=25,
        facecolors="none",
        edgecolors=MID_GREY,
        label="between pairs",
    )
    ax.scatter(
        previous_energy[within_pair],
        current_energy[within_pair],
        s=25,
        color=RED,
        alpha=0.7,
        label="within pair",
    )
    energy_limit = max(float(np.max(previous_energy)), float(np.max(current_energy))) * 1.05
    ax.plot([0, energy_limit], [0, energy_limit], linestyle="--", color=MID_GREY, linewidth=1.0)
    ax.set(xlim=(0, energy_limit), ylim=(0, energy_limit), xlabel=r"previous squared residual $Z_{k-1}^2$", ylabel=r"current squared residual $Z_k^2$")
    ax.set_title("(c) Joint path law\nresidual energy is serially dependent", loc="left")
    ax.text(
        0.04,
        0.91,
        rf"$\mathrm{{ACF}}(Z,1)={acf:+.2f}$" + "\n" + rf"$\mathrm{{ACF}}(Z^2,1)={squared_acf:+.2f}$",
        transform=ax.transAxes,
        va="top",
        color=RED,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": LIGHT_GREY},
    )
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1, 1]
    ax.hist(evaluation_scores, bins=22, color=LIGHT_GREY, edgecolor="white")
    ax.axvline(observed_score, color=RED, linewidth=2.0)
    ax.set_xlabel(r"global score $S_{\mathrm{ill}}$")
    ax.set_ylabel("reference paths")
    ax.set_title("(d) Matched simulation\nthe selected feature is atypical", loc="left")
    ax.text(
        0.95,
        0.82,
        f"rank $p={rank_p:.3f}$",
        transform=ax.transAxes,
        ha="right",
        color=RED,
        fontsize=12,
    )
    ax.text(
        0.95,
        0.70,
        "one score map\nfor held-out and reference paths",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=GREY,
    )

    fig.suptitle(
        "A fitted SDE specifies a joint path law, not only a mean path",
        fontsize=14,
        color=GREY,
    )
    save_figure(fig, "paper1_intro_audit_motivation")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def make_nordic_window_sensitivity_figure() -> None:
    """Summarize the frozen post-hoc temporal and horizon extensions."""
    countries = ["FIN", "NOR", "SWE"]
    window_order = [
        "m2_a",
        "m2_b",
        "m1_a",
        "m1_b",
        "anchor_a",
        "anchor_b",
        "p1_a",
        "p1_b",
    ]
    short_rows = read_csv(SHORT_NORDIC_DIR / "window_scores.csv")
    temporal_rows = read_csv(TEMPORAL_NORDIC_DIR / "window_scores.csv")
    short_components = read_csv(SHORT_NORDIC_DIR / "component_summaries.csv")
    temporal_components = read_csv(
        TEMPORAL_NORDIC_DIR / "component_summaries.csv"
    )
    short_by_key = {
        (row["country"], row["window_label"]): row for row in short_rows
    }
    temporal_by_key = {
        (row["country"], row["window_label"]): row for row in temporal_rows
    }
    short_component_by_key = {
        (row["country"], row["window_label"], row["metric"]): row
        for row in short_components
    }
    temporal_component_by_key = {
        (row["country"], row["window_label"], row["metric"]): row
        for row in temporal_components
    }

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.8, 5.15),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.34, 1.0]},
    )

    ax = axes[0]
    positions = np.arange(len(window_order), dtype=float)
    lower_limit = 3.0e-4
    ax.axhspan(lower_limit, 0.05, color="#fbefef", zorder=0)
    for country, color, marker in zip(countries, COUNTRY_COLORS, COUNTRY_MARKERS):
        values = np.array(
            [
                float(short_by_key[(country, label)]["global_rank_pvalue"])
                for label in window_order
            ]
        )
        ax.plot(
            positions,
            values,
            color=color,
            linewidth=1.0,
            alpha=0.48,
            zorder=1,
        )
        ax.scatter(
            positions,
            values,
            color=color,
            marker=marker,
            s=44,
            label=f"{country}: 8 windows",
            zorder=3,
        )

    representative = float(
        short_by_key[("NOR", "m2_a")]["global_rank_pvalue"]
    )
    ax.scatter(
        [0],
        [representative],
        facecolors="white",
        edgecolors=RED,
        marker="D",
        linewidths=1.8,
        s=105,
        zorder=5,
    )
    ax.annotate(
        r"NOR m2/a: rank $=0.444$",
        xy=(0, representative),
        xytext=(0.30, 0.27),
        textcoords="data",
        color=RED,
        fontsize=9.2,
        arrowprops={"arrowstyle": "-", "color": MID_GREY, "lw": 0.9},
    )
    ax.axhline(0.05, color=GREY, linestyle="--", linewidth=1.15)
    ax.text(
        7.05,
        0.038,
        "0.05 marker",
        color=RED,
        ha="right",
        va="top",
        fontsize=8.8,
    )
    ax.set_yscale("log")
    ax.set_ylim(lower_limit, 0.8)
    ax.set_yticks(
        [4e-4, 1e-3, 1e-2, 5e-2, 1e-1, 5e-1],
        ["0.0004", "0.001", "0.01", "0.05", "0.1", "0.5"],
    )
    ax.set_xlim(-0.42, 7.42)
    ax.set_xticks(positions, ["a", "b", "a", "b", "a", "b", "a", "b"])
    for center, label in zip([0.5, 2.5, 4.5, 6.5], ["m2", "m1", "anchor", "p1"]):
        ax.text(
            center,
            -0.16,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9.5,
            color=GREY,
        )
    ax.set_ylabel("global Monte Carlo reference rank")
    ax.set_title(
        "(a) Reference ranks across 24\nnon-overlapping 30-increment windows",
        loc="left",
        x=0.02,
    )
    ax.legend(
        frameon=False,
        ncol=1,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.96),
        fontsize=8.5,
    )

    comparison = [
        (
            "Parent: 60 inc.",
            temporal_component_by_key[("NOR", "m2", "bracket_I_mean_z2")],
            temporal_by_key[("NOR", "m2")],
            False,
            TEMPORAL_NORDIC_DIR / "NOR" / "m2" / "null_metric_draws.csv",
        ),
        (
            "First half: 30 inc.",
            short_component_by_key[("NOR", "m2_a", "bracket_I_mean_z2")],
            short_by_key[("NOR", "m2_a")],
            True,
            SHORT_NORDIC_DIR / "NOR" / "m2_a" / "null_metric_draws.csv",
        ),
        (
            "Second half: 30 inc.",
            short_component_by_key[("NOR", "m2_b", "bracket_I_mean_z2")],
            short_by_key[("NOR", "m2_b")],
            False,
            SHORT_NORDIC_DIR / "NOR" / "m2_b" / "null_metric_draws.csv",
        ),
    ]

    ax = axes[1]
    row_positions = np.array([2.0, 1.0, 0.0])
    ax.axvline(1.0, color=MID_GREY, linestyle="--", linewidth=1.05)
    for y, (label, component, score, compatible, null_draw_path) in zip(
        row_positions, comparison
    ):
        observed = float(component["observed"])
        global_p = float(score["global_rank_pvalue"])
        evaluation_rows = [
            row
            for row in read_csv(null_draw_path)
            if int(row["bootstrap_id"]) % 2 == 1
        ]
        bootstrap_ids = np.array(
            [int(row["bootstrap_id"]) for row in evaluation_rows], dtype=float
        )
        null_energy = np.array(
            [float(row["bracket_I_mean_z2"]) for row in evaluation_rows]
        )
        jitter = (
            np.mod(bootstrap_ids * 0.6180339887498949, 1.0) - 0.5
        ) * 0.30
        ax.scatter(
            null_energy,
            y + jitter,
            s=7,
            color=REFERENCE_BLUE,
            alpha=0.14,
            edgecolors="none",
            rasterized=True,
            zorder=1,
        )
        ax.scatter(
            [observed],
            [y],
            marker="D",
            s=58,
            color="white" if compatible else RED,
            edgecolor=RED,
            linewidth=1.7,
            zorder=3,
        )
        ax.text(
            observed + 0.045,
            y + 0.13,
            f"{observed:.3f}",
            color=RED,
            fontsize=8.8,
        )
        ax.text(
            2.24,
            y,
            f"{global_p:.3f}",
            ha="right",
            va="center",
            color=GREY,
            fontsize=9.0,
        )

    ax.set_yticks(row_positions, [item[0] for item in comparison])
    ax.set_xlim(0.15, 2.28)
    ax.set_ylim(-0.45, 2.72)
    ax.set_xticks([0.25, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel(r"mean squared standardized residual $\mathbb{E}[z^2]$")
    ax.set_title(
        "(b) NOR m2: reference values\nfor the parent and its halves",
        loc="left",
    )
    ax.scatter([], [], marker="D", s=50, color=RED, label="held-out value")
    ax.scatter(
        [],
        [],
        s=18,
        color=REFERENCE_BLUE,
        alpha=0.40,
        label="2,500 evaluation references",
    )
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.99),
        ncol=2,
        fontsize=8.0,
    )
    ax.text(2.24, 2.34, "global rank", color=GREY, ha="right", fontsize=8.8)
    ax.text(
        1.03,
        2.34,
        r"reference value $=1$",
        color=GREY,
        ha="left",
        fontsize=8.4,
    )
    fig.suptitle(
        r"Split the 12 parent windows $\longrightarrow$ 23 of 24 ranks remain below 0.05",
        fontsize=13.5,
        color=GREY,
    )
    save_figure(fig, "paper1_nordic_window_sensitivity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=FIGURE_DIR,
        help="Directory for generated PDF and PNG files.",
    )
    return parser.parse_args()


def main(out_dir: Path | None = None) -> None:
    global FIGURE_DIR
    if out_dir is not None:
        FIGURE_DIR = out_dir.resolve()
    configure_style()
    make_motivation_figure()
    make_nordic_window_sensitivity_figure()


if __name__ == "__main__":
    main(parse_args().out_dir)

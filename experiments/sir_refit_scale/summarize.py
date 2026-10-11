"""Make tables and figures from the repeated-fit SIR results."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METHODS = ("fixed", "whitening", "regularised", "I_only")
LABELS = {"fixed": "固定双分量权重", "whitening": "完整白化", "regularised": "考虑训练误差的减权",
          "I_only": "只看感染者分量"}
COLORS = {"fixed": "#475569", "whitening": "#c2410c", "regularised": "#15803d", "I_only": "#0284c7"}


def check_scalar_control(folder, table):
    """An analytic control independent of the SIR path-score implementation."""
    from scipy.integrate import quad
    from scipy.stats import beta, chi2, ncx2
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    k, m, alpha = settings["horizon"], settings["references"], settings["alpha"]
    order = int(np.floor(alpha * (m + 1)))
    ratio = settings["volatility_multiplier"]**2
    shift = -.5 * settings["model"]["sigma"] * np.sqrt(settings["model"]["observation_step"]) * (ratio - 1)
    power, error = quad(lambda u: beta.pdf(u, m-order+1, order)
                        * ncx2.sf(chi2.ppf(u, k)/ratio, k, k*shift**2/ratio),
                        0, 1, epsabs=1e-11)
    with np.load(folder / "n0_replicates.npz") as stored:
        values = stored["target_scores"]
    difference = float(np.max(np.abs(values[:, 0, 3] - values[:, 2, 3])))
    if difference > 1e-11:
        raise ValueError("With known beta, S-only added noise should not change the scalar innovation energy.")
    checks = dict(exact_scalar_finite_reference_power=power, quadrature_error=error,
                  known_scalar_null_vs_weak_score_max_difference=difference)
    old = folder / "three_weight_comparison.csv"
    if old.is_file():
        original = pd.read_csv(old, keep_default_na=False)
        common = table[table.method.isin(original.method.unique())].reset_index(drop=True)
        pd.testing.assert_frame_equal(original, common)
        checks["all_original_three_weight_counts_reproduce"] = True
    (folder / "independent_checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    table = pd.read_csv(args.input_dir / "comparison.csv", keep_default_na=False)
    check_scalar_control(args.input_dir, table)
    training = sorted(table.training_n.unique())
    summary = []
    for n in training:
        for method in METHODS:
            part = table[(table.training_n == n) & (table.method == method)]
            row = dict(training_n=n, method=method)
            for calibration in ("fitted_reference", "true_null_reference"):
                for target in ("null", "volatility", "weak_noise"):
                    result = part[(part.calibration == calibration) & (part.target == target)].iloc[0]
                    row[f"{calibration}_{target}"] = result.rate
            summary.append(row)
    compact = pd.DataFrame(summary)
    compact.to_csv(args.input_dir / "summary.csv", index=False)

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    x = np.arange(len(training))
    labels = ["参数已知" if n == 0 else f"训练 {n:,}" for n in training]
    for row, calibration in enumerate(("fitted_reference", "true_null_reference")):
        for col, target in enumerate(("null", "volatility", "weak_noise")):
            ax = axes[row, col]
            for index, method in enumerate(METHODS):
                cells = [table[(table.training_n == n) & (table.method == method)
                               & (table.calibration == calibration) & (table.target == target)].iloc[0]
                         for n in training]
                rates = np.array([cell.rate for cell in cells]) * 100
                lower = rates - np.array([cell.ci_low for cell in cells]) * 100
                upper = np.array([cell.ci_high for cell in cells]) * 100 - rates
                ax.errorbar(x + (index-1)*.035, rates, yerr=[lower, upper],
                            color=COLORS[method], label=LABELS[method], marker=("s", "o", "^", "D")[index],
                            markersize=5, capsize=3, linewidth=1.4)
            ax.set_xticks(x, labels, fontsize=9)
            if target == "null":
                ax.axhline(5, color="#94a3b8", ls="--", lw=.9)
                ax.set_title("拟合参考：误报率" if row == 0 else "真实参数参考：误报率核对")
                ax.set_ylim(0, 100 if row == 0 else 10)
            else:
                title = "波动强度增大" if target == "volatility" else "弱方向增加噪声"
                ax.set_title(("拟合参考：" if row == 0 else "相同水平下：") + title)
                ax.set_ylim(0, 100)
            ax.set_ylabel("拒绝率（%）" if row == 0 or target == "null" else "检出率（%）")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.savefig(args.input_dir / "refit_comparison.png", dpi=180)
    fig.savefig(args.input_dir / "refit_comparison.pdf")
    plt.close(fig)
    print(compact.to_string(index=False))
    print(pd.read_csv(args.input_dir / "fitting.csv").to_string(index=False))
    print(f"Tables and figures: {args.input_dir}")


if __name__ == "__main__":
    main()

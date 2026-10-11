"""Reveal S endpoints on the same training paths and refit beta jointly.

The original infection increments, future innovations, model and scores are
retained. Only the information observed in training and its exact likelihood
change. This follow-up reports the scalar and whitened energy scores.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.sir_refit_scale import run as base
from experiments.audit_statistics import wilson_interval

METHODS = ("I_only", "whitening")
SELECT = [base.METHODS.index(method) for method in METHODS]
N = 64


def inverse_innovations(beta, susceptible_end, log_increment):
    m = base.MODEL
    s, i, h = m["susceptible"], m["infectious"], m["observation_step"] / 2
    first = s - h * beta * s * i
    q = first - susceptible_end
    if np.any(q <= 0):
        raise ValueError("Candidate beta is outside the support of the training observations.")
    log_a = np.log(h * beta * first * i) + h * (beta * s - m["gamma"] - m["sigma"]**2 / 2)
    t = m["sigma"] * np.sqrt(h)
    epsilon1 = (np.log(q) - log_a) / t
    epsilon2 = (log_increment - base.training_mean(beta)) / t - epsilon1
    return epsilon1, epsilon2, q


def joint_nll(beta, susceptible_end, log_increment, derivatives=False):
    """Exact transformed-normal likelihood, including the Jacobian.

    The absolute inverse Jacobian is 1/(t^2*q). Terms independent of beta
    are omitted. The support q=S_first(beta)-S_end must be positive.
    """
    m = base.MODEL
    s, i, h = m["susceptible"], m["infectious"], m["observation_step"] / 2
    first = s - h * beta * s * i
    if beta <= 0 or first <= 0 or np.any(first - susceptible_end <= 0):
        return (np.inf, np.nan, np.nan) if derivatives else np.inf
    e1, e2, q = inverse_innovations(beta, susceptible_end, log_increment)
    value = float(np.sum((e1*e1 + e2*e2)/2 + np.log(q)))
    if not derivatives:
        return value
    t = m["sigma"] * np.sqrt(h)
    first_d = -h * s * i
    log_a_d = 1/beta + first_d/first + h*s
    log_a_dd = -1/beta**2 - first_d**2/first**2
    e1_d = (first_d/q - log_a_d)/t
    e1_dd = (-first_d**2/q**2 - log_a_dd)/t
    mean_d = 2*h*s + 2*h*beta*first_d
    mean_dd = 2*h*first_d
    e2_d = -mean_d/t - e1_d
    e2_dd = -mean_dd/t - e1_dd
    score = float(np.sum(e1*e1_d + e2*e2_d + first_d/q))
    information = float(np.sum(e1_d**2 + e1*e1_dd + e2_d**2 + e2*e2_dd - first_d**2/q**2))
    return value, score, information


def fit_joint(susceptible_end, log_increment):
    m = base.MODEL
    h = m["observation_step"] / 2
    support_limit = float(np.min((m["susceptible"] - susceptible_end)
                                 / (h*m["susceptible"]*m["infectious"])))
    upper = min(1.0, float(np.nextafter(support_limit, 0)))
    if upper <= .001:
        raise ValueError("No supported beta in the stated parameter interval.")
    fit = minimize_scalar(joint_nll, args=(susceptible_end, log_increment),
                          bounds=(.001, upper), method="bounded", options={"xatol": 1e-12})
    value, score, information = joint_nll(fit.x, susceptible_end, log_increment, True)
    if not fit.success or not np.isfinite(value) or information <= 0:
        raise ValueError("Joint likelihood fitting failed; no fit is discarded.")
    stationarity = abs(score) / np.sqrt(information)
    if stationarity > 1e-3:
        raise ValueError("The fitted likelihood score is not sufficiently close to zero.")
    return float(fit.x), 1/information, stationarity, int(fit.nfev)


def paired_training(args, start, batch):
    m = base.MODEL
    total = base.rng_for(args.seed, N, start, 0).standard_normal((batch, N))
    increment = base.training_mean(m["beta"]) + m["sigma"] * np.sqrt(m["observation_step"]) * total
    additional = base.rng_for(args.seed, N, start, 40).standard_normal((batch, N))
    first = (total + additional)/np.sqrt(2)
    second = (total - additional)/np.sqrt(2)
    noise = np.stack((first, second, np.zeros_like(first)), axis=-1)
    s_end, z_end = base.next_state(m["susceptible"], np.log(m["infectious"]),
                                   m["beta"], m["sigma"], noise)
    discrepancy = float(np.max(np.abs(z_end - np.log(m["infectious"]) - increment)))
    if discrepancy > 1e-12:
        raise ValueError("Joint training does not preserve the original log-infection observations.")
    return s_end, increment, first, second


def likelihood_checks(args):
    s, dz, e1, e2 = paired_training(args, 900_000, 4)
    recovered1, recovered2, q = inverse_innovations(base.MODEL["beta"], s, dz)
    inverse_error = max(float(np.max(np.abs(recovered1-e1))), float(np.max(np.abs(recovered2-e2))))
    derivative_errors = []
    eps = 1e-6
    for beta in (.195, .205):
        value, score, information = joint_nll(beta, s[0], dz[0], True)
        plus = joint_nll(beta+eps, s[0], dz[0], True)
        minus = joint_nll(beta-eps, s[0], dz[0], True)
        derivative_errors.append(dict(beta=beta,
            score_relative_error=abs((plus[0]-minus[0])/(2*eps)-score)/max(1, abs(score)),
            information_relative_error=abs((plus[1]-minus[1])/(2*eps)-information)/information))
    beta = base.MODEL["beta"]
    ds, ddz = 1e-8, 1e-5
    def transform(x, y):
        a, b, _ = inverse_innovations(beta, x, y)
        return np.array([float(a), float(b)])
    column_s = (transform(s[0, 0]+ds, dz[0, 0])-transform(s[0, 0]-ds, dz[0, 0]))/(2*ds)
    column_z = (transform(s[0, 0], dz[0, 0]+ddz)-transform(s[0, 0], dz[0, 0]-ddz))/(2*ddz)
    numerical = abs(np.linalg.det(np.column_stack((column_s, column_z))))
    t2 = base.MODEL["sigma"]**2 * base.MODEL["observation_step"] / 2
    jacobian_error = float(abs(numerical*t2*q[0, 0]-1))
    fits = [fit_joint(s[k], dz[k]) for k in range(4)]
    if inverse_error > 1e-9 or jacobian_error > 1e-5:
        raise ValueError("The joint-density transformation check failed.")
    if any(max(row["score_relative_error"], row["information_relative_error"]) > 1e-5
           for row in derivative_errors):
        raise ValueError("Joint likelihood derivatives disagree with finite differences.")
    return dict(inverse_innovation_max_error=inverse_error,
                jacobian_relative_error=jacobian_error, derivative_checks=derivative_errors,
                checked_fit_stationarity_max=max(fit[2] for fit in fits))


def select_original(data):
    return {**data, "target_scores": data["target_scores"][..., SELECT],
            "exceedances": data["exceedances"][..., SELECT],
            "reference_mean": data["reference_mean"][..., SELECT],
            "reference_q95": data["reference_q95"][..., SELECT],
            "initial_scaled_bias": data["initial_scaled_bias"][:, :2]}


def run_joint(args, original):
    r = args.replicates
    result = dict(fitted_beta=np.empty(r), beta_variance=np.empty(r), training_mean=np.empty(r),
                  fit_clipped=np.zeros(r, dtype=bool), stationarity=np.empty(r), evaluations=np.empty(r, dtype=int),
                  target_scores=np.empty((r, 3, 2)), exceedances=np.empty((r, 2, 3, 2), dtype=np.int32),
                  reference_mean=np.empty((r, 2, 2)), reference_q95=np.empty((r, 2, 2)),
                  initial_scaled_bias=np.empty((r, 2)))
    started = time.perf_counter()
    scalar_difference = 0.0
    for start in range(0, r, args.batch):
        end = min(r, start+args.batch)
        batch = end-start
        s_end, dz, _, _ = paired_training(args, start, batch)
        scalar_beta, _, _ = base.fit_beta(dz.mean(axis=1), N)
        scalar_difference = max(scalar_difference, float(np.max(np.abs(
            scalar_beta-original["fitted_beta"][start:end]))))
        if scalar_difference > 1e-14:
            raise ValueError("The paired original infection-only fit does not reproduce.")
        fitted = [fit_joint(s_end[k], dz[k]) for k in range(batch)]
        beta = np.array([fit[0] for fit in fitted])
        variance = np.array([fit[1] for fit in fitted])
        result["fitted_beta"][start:end] = beta
        result["beta_variance"][start:end] = variance
        result["training_mean"][start:end] = dz.mean(axis=1)
        result["stationarity"][start:end] = [fit[2] for fit in fitted]
        result["evaluations"][start:end] = [fit[3] for fit in fitted]
        for k in range(batch):
            value = joint_nll(beta[k], s_end[k], dz[k])
            comparison = min(joint_nll(scalar_beta[k], s_end[k], dz[k]),
                             joint_nll(base.MODEL["beta"], s_end[k], dz[k]))
            if value > comparison + 1e-7:
                raise ValueError("The optimiser missed a lower checked likelihood value.")
        noise = base.rng_for(args.seed, N, start, 1).standard_normal((batch, 1, args.horizon, 3))
        target = np.stack([
            base.scores(noise, base.MODEL["beta"], beta, variance, args.horizon, args.regularisation)[..., SELECT],
            base.scores(noise, base.MODEL["beta"], beta, variance, args.horizon, args.regularisation,
                        sigma_multiplier=args.volatility_multiplier)[..., SELECT],
            base.scores(noise, base.MODEL["beta"], beta, variance, args.horizon, args.regularisation,
                        weak_loading=args.weak_loading)[..., SELECT]], axis=2)[:, 0]
        result["target_scores"][start:end] = target
        for calibration in range(2):
            ref_noise = base.rng_for(args.seed, N, start, 2+calibration).standard_normal(
                (batch, args.references, args.horizon, 3))
            generating = beta if calibration == 0 else base.MODEL["beta"]
            ref = base.scores(ref_noise, generating, beta, variance, args.horizon,
                              args.regularisation)[..., SELECT]
            result["exceedances"][start:end, calibration] = np.sum(ref[:, :, None] >= target[:, None], axis=1)
            result["reference_mean"][start:end, calibration] = ref.mean(axis=1)
            result["reference_q95"][start:end, calibration] = np.quantile(ref, .95, axis=1)
        initial = (base.MODEL["susceptible"], np.log(base.MODEL["infectious"]))
        true = base.transition_terms(*initial, base.MODEL["beta"], base.MODEL["sigma"])
        ft = base.transition_terms(*initial, beta, base.MODEL["sigma"])
        weak = (true[0]-ft[0])-ft[3]*(true[1]-ft[1])
        result["initial_scaled_bias"][start:end] = np.column_stack((
            (true[1]-ft[1])/np.sqrt(ft[2]), weak/np.sqrt(ft[4])))
        if start == 0 or end == r or end % (16*args.batch) == 0:
            print(f"Joint training: {end}/{r}, {time.perf_counter()-started:.1f}s", flush=True)
    return result, scalar_difference


def reports(cases, args):
    rows, paired, fitting = [], [], []
    reject = {name: (data["exceedances"]+1)/(args.references+1) <= args.alpha for name, data in cases.items()}
    for protocol, data in cases.items():
        for c, calibration in enumerate(base.CALIBRATIONS):
            for t, target in enumerate(base.TARGETS):
                for m, method in enumerate(METHODS):
                    count = int(reject[protocol][:, c, t, m].sum())
                    lo, hi = wilson_interval(count, args.replicates)
                    rows.append(dict(training_protocol=protocol, training_n=0 if protocol == "known" else N,
                                     calibration=calibration, target=target, method=method,
                                     replicates=args.replicates, rejections=count,
                                     rate=count/args.replicates, ci_low=lo, ci_high=hi))
                a, b = reject[protocol][:, c, t, 0], reject[protocol][:, c, t, 1]
                paired.append(pair_row(a, b, protocol, calibration, target, "weight", "I_only", "whitening"))
        bias = data["initial_scaled_bias"]
        fitting.append(dict(training_protocol=protocol,
            beta_rmse=float(np.sqrt(np.mean((data["fitted_beta"]-base.MODEL["beta"])**2))),
            mean_beta_se=float(np.sqrt(data["beta_variance"]).mean()),
            strong_scaled_bias_rms=float(np.sqrt(np.mean(bias[:, 0]**2))),
            weak_scaled_bias_rms=float(np.sqrt(np.mean(bias[:, 1]**2))),
            fits_at_boundary=int(data["fit_clipped"].sum())))
    for c, calibration in enumerate(base.CALIBRATIONS):
        for t, target in enumerate(base.TARGETS):
            for m, method in enumerate(METHODS):
                a, b = reject["I_training"][:, c, t, m], reject["SI_training"][:, c, t, m]
                paired.append(pair_row(a, b, method, calibration, target, "training_information", "I_training", "SI_training"))
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir/"comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(args.out_dir/"paired.csv", index=False)
    pd.DataFrame(fitting).to_csv(args.out_dir/"fitting.csv", index=False)
    plot(frame, args.out_dir)
    return frame


def pair_row(a, b, condition, calibration, target, comparison, first, second):
    delta = b.astype(float)-a
    difference, se = float(delta.mean()), float(delta.std(ddof=1)/np.sqrt(len(delta)))
    return dict(condition=condition, calibration=calibration, target=target, comparison=comparison,
                first=first, second=second, first_only=int(np.sum(a & ~b)), second_only=int(np.sum(b & ~a)),
                difference=difference, mc_se=se, approximate_ci_low=difference-1.959963984540054*se,
                approximate_ci_high=difference+1.959963984540054*se)


def plot(frame, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    protocols = ("known", "I_training", "SI_training")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for row, calibration in enumerate(base.CALIBRATIONS):
        for col, target in enumerate(base.TARGETS):
            ax = axes[row, col]
            for m, method in enumerate(METHODS):
                cells = [frame[(frame.training_protocol == p) & (frame.calibration == calibration)
                               & (frame.target == target) & (frame.method == method)].iloc[0] for p in protocols]
                y = np.array([cell.rate for cell in cells])*100
                err = np.array([[cell.rate-cell.ci_low for cell in cells],
                                [cell.ci_high-cell.rate for cell in cells]])*100
                ax.errorbar(np.arange(3)+(m-.5)*.04, y, yerr=err, marker=("D", "o")[m], capsize=3,
                            color=("#0284c7", "#c2410c")[m],
                            label=("只看感染者分量", "完整白化")[m])
            ax.set_xticks(range(3), ["参数已知", "只观察感染者\n训练 64", "观察两个状态\n训练 64"], fontsize=9)
            label = ("误报率", "波动强度增大", "弱方向增加噪声")[col]
            ax.set_title(("拟合参考：" if row == 0 else "真实零假设参考：")+label)
            ax.set_ylim(0, 10 if row == 1 and col == 0 else 100)
            ax.set_ylabel("拒绝率（%）" if row == 0 or col == 0 else "检出率（%）")
            if col == 0:
                ax.axhline(5, ls="--", color="#94a3b8", lw=.8)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out/"joint_training.png", dpi=180)
    fig.savefig(out/"joint_training.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100702)
    parser.add_argument("--out-dir", type=Path, default=HERE/"joint_training")
    args = parser.parse_args()
    original_settings = json.loads((HERE/"results/settings.json").read_text(encoding="utf-8"))
    for key in ("horizon", "regularisation", "volatility_multiplier", "weak_loading", "alpha"):
        setattr(args, key, original_settings[key])
    same = all(getattr(args, key) == original_settings[key] for key in ("replicates", "references", "batch", "seed"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(training_n=N, model=base.MODEL, methods=METHODS,
                    targets=base.TARGETS, calibrations=base.CALIBRATIONS,
                    source="experiments/sir_refit_scale/results", reuse_original_baselines=same,
                    training="Keep original log-I increments; reveal corresponding S endpoints via an additional independent Gaussian split of the same total innovation. Exact joint transition likelihood fits beta.",
                    likelihood="epsilon1=log((S_first-S_end)/A)/t; epsilon2=(delta_logI-mu)/t-epsilon1; negative log likelihood=sum((epsilon1^2+epsilon2^2)/2+log(S_first-S_end)), up to beta-independent terms.",
                    additional_training_seed_purpose=40, beta_bounds=[.001, 1.0],
                    pairing="Original infection-only beta estimates and all future/reference Gaussian inputs are paired. Reference paths are regenerated at each protocol's fitted beta.",
                    scope="Training-information ablation in the same two-substep SIR model; no neural fitting or reconstruction validation.")
    (args.out_dir/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    checks = likelihood_checks(args)
    if same:
        with np.load(HERE/"results/n64_replicates.npz") as stored:
            original = dict(stored)
        with np.load(HERE/"results/n0_replicates.npz") as stored:
            known = dict(stored)
    else:
        original, known = base.run_case(N, args), base.run_case(0, args)
    joint, difference = run_joint(args, original)
    np.savez_compressed(args.out_dir/"replicates.npz", **joint)
    checks.update(original_scalar_fit_max_difference=difference,
                  all_fit_stationarity_max=float(joint["stationarity"].max()),
                  failed_or_discarded_fits=0)
    (args.out_dir/"likelihood_checks.json").write_text(json.dumps(checks, indent=2)+"\n", encoding="utf-8")
    frame = reports({"known": select_original(known), "I_training": select_original(original),
                     "SI_training": joint}, args)
    print(frame[frame.calibration == "fitted_reference"].pivot(index=["training_protocol", "method"],
          columns="target", values="rate").to_string())
    print(pd.read_csv(args.out_dir/"fitting.csv").to_string(index=False))
    print(f"Results: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

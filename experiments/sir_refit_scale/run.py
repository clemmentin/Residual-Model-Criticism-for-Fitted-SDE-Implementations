"""Repeated infection-rate fits in a two-substep SIR implementation.

Training observes independent one-day log-infection increments. Future
diagnostics use both S and log I. Exact finite-step covariances separate
coefficient-estimation error from covariance-approximation error.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.audit_statistics import wilson_interval

METHODS = ("fixed", "whitening", "regularised", "I_only")
TARGETS = ("null", "volatility", "weak_noise")
CALIBRATIONS = ("fitted_reference", "true_null_reference")
MODEL = dict(beta=0.2, gamma=0.1, sigma=0.05, susceptible=0.99,
             infectious=0.001, observation_step=1.0, substeps=2)


def transition_terms(s, z, beta, sigma, model=MODEL):
    """Zero-noise endpoint and exact covariance after two Euler substeps.

    Conditional on (s,z), the first-half S is deterministic. The second
    loss of S is A exp(t epsilon_1), whereas log-I noise is
    t(epsilon_1+epsilon_2). This gives the covariance without linearisation.
    """
    h = model["observation_step"] / 2
    infectious = np.exp(z)
    s_first = s - h * beta * s * infectious
    exponent = h * (beta * s - model["gamma"] - sigma**2 / 2)
    a = h * beta * s_first * infectious * np.exp(exponent)
    pred_s = s_first - a
    pred_z = z + h * beta * (s + s_first) - 2 * h * model["gamma"] - h * sigma**2
    t2 = sigma**2 * h
    var_z = 2 * t2
    slope = -a * np.exp(t2 / 2) / 2
    # This is the variance after linear regression, not the conditional
    # variance given log I: the joint transition is not Gaussian.
    remaining_var = a**2 * np.exp(t2) * (np.expm1(t2) - t2 / 2)
    first_derivative = -h * s * infectious
    a_derivative = h * infectious * np.exp(exponent) * (
        s_first + beta * first_derivative + h * s * beta * s_first)
    mean_s_derivative = first_derivative - a_derivative
    mean_z_derivative = h * (s + s_first) + h * beta * first_derivative
    adjusted_derivative = mean_s_derivative - slope * mean_z_derivative
    return pred_s, pred_z, var_z, slope, remaining_var, adjusted_derivative


def next_state(s, z, beta, sigma, noise, weak_loading=0.0, model=MODEL):
    h = model["observation_step"] / 2
    s_first = s - h * beta * s * np.exp(z)
    z_first = z + h * (beta * s - model["gamma"] - sigma**2 / 2) + sigma * np.sqrt(h) * noise[..., 0]
    next_s = s_first - h * beta * s_first * np.exp(z_first)
    next_z = z_first + h * (beta * s_first - model["gamma"] - sigma**2 / 2) + sigma * np.sqrt(h) * noise[..., 1]
    if weak_loading:
        v = transition_terms(s, z, beta, sigma, model)[4]
        next_s = next_s + weak_loading * np.sqrt(v) * noise[..., 2]
    return next_s, next_z


def training_mean(beta, model=MODEL):
    s, i, h = model["susceptible"], model["infectious"], model["observation_step"] / 2
    return 2 * h * beta * s - h**2 * beta**2 * s * i - 2 * h * model["gamma"] - h * model["sigma"]**2


def fit_beta(mean_increment, n, model=MODEL):
    """Exact Gaussian MLE using only the observed log-I training increments.

    The parameter is restricted to [0.001,1]. The delta-method variance is
    used only to define a common regularisation rule, not as a guarantee.
    """
    s, i, h = model["susceptible"], model["infectious"], model["observation_step"] / 2
    low, high = training_mean(0.001, model), training_mean(1.0, model)
    clipped = (mean_increment < low) | (mean_increment > high)
    bounded = np.clip(mean_increment, low, high)
    signal = bounded + 2 * h * model["gamma"] + h * model["sigma"]**2
    fitted = signal / (h * s * (1 + np.sqrt(1 - i * signal / s)))
    derivative = 2 * h * s * (1 - h * fitted * i)
    variance = model["sigma"]**2 * 2 * h / (n * derivative**2)
    return fitted, variance, clipped


def scores(innovations, generating_beta, fitted_beta, beta_variance, horizon,
           regularisation, sigma_multiplier=1.0, weak_loading=0.0, model=MODEL):
    batch, paths = innovations.shape[:2]
    s = np.full((batch, paths), model["susceptible"], dtype=np.float64)
    z = np.full_like(s, np.log(model["infectious"]))
    fitted = fitted_beta[:, None]
    beta_var = beta_variance[:, None]
    generating = np.asarray(generating_beta)
    if generating.ndim:
        generating = generating[:, None]
    total = np.zeros((batch, paths, len(METHODS)))
    for k in range(horizon):
        pred_s, pred_z, var_z, slope, remaining_var, derivative = transition_terms(
            s, z, fitted, model["sigma"], model)
        new_s, new_z = next_state(s, z, generating, model["sigma"] * sigma_multiplier,
                                  innovations[:, :, k], weak_loading, model)
        rs, rz = new_s - pred_s, new_z - pred_z
        adjusted = rs - slope * rz
        if np.any(remaining_var <= 0):
            raise ValueError("A fitted covariance is not positive definite; no path is discarded.")
        strong = rz**2 / var_z
        total[..., 0] += (rz**2 + (rs / model["infectious"])**2) / var_z
        total[..., 1] += strong + adjusted**2 / remaining_var
        extra = regularisation * horizon * beta_var * derivative**2
        total[..., 2] += strong + adjusted**2 / (remaining_var + extra)
        total[..., 3] += strong
        s, z = new_s, new_z
        if np.any((s <= 0) | (s >= 1) | (z >= 0)):
            raise ValueError("A path left the stated state range; no clipping or exclusion is applied.")
    result = total / (2 * horizon)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite path scores.")
    return result


def rng_for(seed, training_n, offset, purpose):
    return np.random.default_rng(np.random.SeedSequence([seed, training_n, offset, purpose]))


def numerical_checks(seed):
    beta = np.array([MODEL["beta"]])
    fitted, _, clipped = fit_beta(training_mean(beta), 64)
    if clipped.any() or not np.allclose(fitted, beta, rtol=1e-12, atol=1e-14):
        raise ValueError("The exact training mean does not recover beta.")
    s, z = MODEL["susceptible"], np.log(MODEL["infectious"])
    rows = []
    rng = rng_for(seed, 0, 0, 99)
    for day in (0, 10, 20):
        ss, zz = s, z
        for _ in range(day):
            ss, zz = transition_terms(ss, zz, MODEL["beta"], MODEL["sigma"])[:2]
        ps, pz, vz, c, v, derivative = transition_terms(ss, zz, MODEL["beta"], MODEL["sigma"])
        covariance = np.array([[v + c*c*vz, c*vz], [c*vz, vz]])
        noise = rng.standard_normal((200_000, 3))
        ns, nz = next_state(ss, zz, MODEL["beta"], MODEL["sigma"], noise)
        residual = np.column_stack((ns - ps, nz - pz))
        empirical = np.cov(residual, rowvar=False, ddof=1)
        empirical_v = empirical[0, 0] - empirical[0, 1]**2 / empirical[1, 1]
        whitened = residual[:, 1]**2/vz + (residual[:, 0] - c*residual[:, 1])**2/v
        direct = np.einsum("ni,ni->n", residual, np.linalg.solve(covariance, residual.T).T)
        inverse_error = float(np.max(np.abs(whitened - direct) / np.maximum(1, direct)))
        eps = 1e-5
        plus = transition_terms(ss, zz, MODEL["beta"] + eps, MODEL["sigma"])
        minus = transition_terms(ss, zz, MODEL["beta"] - eps, MODEL["sigma"])
        fd = ((plus[0] - minus[0]) - c*(plus[1] - minus[1])) / (2*eps)
        derivative_error = float(abs(fd - derivative) / abs(derivative))
        ratio = float(empirical_v / v)
        if inverse_error > 1e-10 or derivative_error > 1e-6 or abs(ratio-1) > .03:
            raise ValueError(f"Covariance or derivative check failed at day {day}.")
        rows.append(dict(day=day, exact_remaining_variance=float(v),
                         mc_to_exact_remaining_variance=ratio,
                         mc_to_exact_logI_variance=float(empirical[1, 1]/vz),
                         inverse_energy_relative_error=inverse_error,
                         centring_derivative_relative_error=derivative_error))
    return rows


def run_case(training_n, args):
    r = args.replicates
    result = dict(fitted_beta=np.empty(r), beta_variance=np.empty(r), training_mean=np.empty(r),
                  fit_clipped=np.empty(r, dtype=bool),
                  target_scores=np.empty((r, len(TARGETS), len(METHODS))),
                  exceedances=np.empty((r, len(CALIBRATIONS), len(TARGETS), len(METHODS)), dtype=np.int32),
                  reference_mean=np.empty((r, len(CALIBRATIONS), len(METHODS))),
                  reference_q95=np.empty((r, len(CALIBRATIONS), len(METHODS))),
                  initial_scaled_bias=np.empty((r, 3)))
    started = time.perf_counter()
    for start in range(0, r, args.batch):
        end = min(r, start + args.batch)
        batch = end - start
        if training_n:
            noise = rng_for(args.seed, training_n, start, 0).standard_normal((batch, training_n))
            observations = training_mean(MODEL["beta"]) + MODEL["sigma"] * np.sqrt(MODEL["observation_step"]) * noise
            observed_mean = observations.mean(axis=1)
            fitted, variance, clipped = fit_beta(observed_mean, training_n)
        else:
            observed_mean = np.full(batch, training_mean(MODEL["beta"]))
            fitted = np.full(batch, MODEL["beta"])
            variance, clipped = np.zeros(batch), np.zeros(batch, dtype=bool)
        result["fitted_beta"][start:end] = fitted
        result["beta_variance"][start:end] = variance
        result["training_mean"][start:end] = observed_mean
        result["fit_clipped"][start:end] = clipped

        target_noise = rng_for(args.seed, training_n, start, 1).standard_normal((batch, 1, args.horizon, 3))
        target_scores = np.stack([
            scores(target_noise, MODEL["beta"], fitted, variance, args.horizon, args.regularisation),
            scores(target_noise, MODEL["beta"], fitted, variance, args.horizon, args.regularisation,
                   sigma_multiplier=args.volatility_multiplier),
            scores(target_noise, MODEL["beta"], fitted, variance, args.horizon, args.regularisation,
                   weak_loading=args.weak_loading)], axis=2)[:, 0]
        result["target_scores"][start:end] = target_scores
        for calibration in range(len(CALIBRATIONS)):
            reference_noise = rng_for(args.seed, training_n, start, 2 + calibration).standard_normal(
                (batch, args.references, args.horizon, 3))
            ref_beta = fitted if calibration == 0 else MODEL["beta"]
            ref = scores(reference_noise, ref_beta, fitted, variance, args.horizon, args.regularisation)
            count = np.sum(ref[:, :, None, :] >= target_scores[:, None, :, :], axis=1)
            result["exceedances"][start:end, calibration] = count
            result["reference_mean"][start:end, calibration] = ref.mean(axis=1)
            result["reference_q95"][start:end, calibration] = np.quantile(ref, .95, axis=1)

        initial = (MODEL["susceptible"], np.log(MODEL["infectious"]))
        true = transition_terms(*initial, MODEL["beta"], MODEL["sigma"])
        ft = transition_terms(*initial, fitted, MODEL["sigma"])
        strong_bias = (true[1] - ft[1]) / np.sqrt(ft[2])
        weak_bias = (true[0] - ft[0]) - ft[3] * (true[1] - ft[1])
        result["initial_scaled_bias"][start:end] = np.column_stack((
            strong_bias, weak_bias / np.sqrt(ft[4]),
            weak_bias / np.sqrt(ft[4] + args.regularisation * args.horizon * variance * ft[5]**2)))
        if not training_n:
            if not np.array_equal(target_scores[..., 1], target_scores[..., 2]):
                raise ValueError("With known beta, regularised weights must equal whitening.")
            if not np.array_equal(result["exceedances"][start:end, ..., 1],
                                  result["exceedances"][start:end, ..., 2]):
                raise ValueError("With known beta, corresponding ranks must be identical.")
        if start == 0 or end == r or end % (16 * args.batch) == 0:
            print(f"n={training_n or 'known'}: {end}/{r}, {time.perf_counter()-started:.1f}s", flush=True)
    return result


def write_summaries(cases, args):
    rows, paired, fitting = [], [], []
    for training_n, data in cases.items():
        reject = (data["exceedances"] + 1) / (args.references + 1) <= args.alpha
        for c, calibration in enumerate(CALIBRATIONS):
            for t, target in enumerate(TARGETS):
                for m, method in enumerate(METHODS):
                    count = int(reject[:, c, t, m].sum())
                    lo, hi = wilson_interval(count, args.replicates)
                    rows.append(dict(training_n=training_n, calibration=calibration, target=target,
                                     method=method, replicates=args.replicates, rejections=count,
                                     rate=count / args.replicates, ci_low=lo, ci_high=hi))
                for first, second in ((0, 1), (0, 2), (1, 2), (3, 1), (3, 2)):
                    a, b = reject[:, c, t, first], reject[:, c, t, second]
                    difference = b.astype(float) - a
                    mean = float(difference.mean())
                    se = float(difference.std(ddof=1) / np.sqrt(args.replicates))
                    paired.append(dict(training_n=training_n, calibration=calibration, target=target,
                                       first=METHODS[first], second=METHODS[second],
                                       first_only=int(np.sum(a & ~b)), second_only=int(np.sum(b & ~a)),
                                       difference=mean, mc_se=se,
                                       approximate_ci_low=mean-1.959963984540054*se,
                                       approximate_ci_high=mean+1.959963984540054*se))
        bias = data["initial_scaled_bias"]
        fitting.append(dict(training_n=training_n, fitted_beta_mean=float(data["fitted_beta"].mean()),
                            beta_rmse=float(np.sqrt(np.mean((data["fitted_beta"]-MODEL["beta"])**2))),
                            mean_reported_beta_se=float(np.sqrt(data["beta_variance"]).mean()),
                            fits_at_boundary=int(data["fit_clipped"].sum()),
                            strong_scaled_bias_rms=float(np.sqrt(np.mean(bias[:, 0]**2))),
                            weak_scaled_bias_rms=float(np.sqrt(np.mean(bias[:, 1]**2))),
                            regularised_weak_bias_rms=float(np.sqrt(np.mean(bias[:, 2]**2)))))
    pd.DataFrame(rows).to_csv(args.out_dir / "comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(args.out_dir / "paired.csv", index=False)
    pd.DataFrame(fitting).to_csv(args.out_dir / "fitting.csv", index=False)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--training", type=int, nargs="+", default=[64, 16384])
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--regularisation", type=float, default=4.0)
    parser.add_argument("--volatility-multiplier", type=float, default=1.2)
    parser.add_argument("--weak-loading", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100702)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.replicates < 2 or min(args.training) < 1 or args.references < 19 or args.horizon < 1:
        raise ValueError("Need positive training sizes/horizon, >=2 repetitions and >=19 references.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    settings.update(training_sizes=args.training, model=MODEL, methods=METHODS, targets=TARGETS, calibrations=CALIBRATIONS,
                    numpy_version=np.__version__, analysis_date="2026-10-07",
                    training="Independent one-day log-I increments at the stated fixed starting state; S endpoints are not observed in training. Only beta is fitted.",
                    fixed_weights="diag(I_initial^-2,1)/(sigma^2 H), fixed before training.",
                    regularised_weights="Use the fitted exact covariance regression, adding c*K*estimated_Var(beta_hat)*(derivative of the adjusted zero-noise centre)^2 to its weak linear-regression remaining variance; c=regularisation. Same rule on target and reference paths.",
                    scalar_comparator="I_only uses only the squared standardised log-I residual. Added after the original three-weight formal batch to connect to the manuscript's scalar diagnostic, without changing its model, fits, targets or random inputs. Original three-weight aggregate results/settings are retained as three_weight_comparison.csv and three_weight_settings.json.",
                    target_volatility="Only future target sigma is multiplied; recompute the Ito drift correction with that sigma.",
                    target_weak_noise="Add independent zero-mean S noise after each full observation step, with SD weak_loading times the generating null covariance's linear-regression remaining S SD at that path's current state. This is a specified discrete-kernel departure.",
                    repetition="Regenerate training data, beta fit, fitted reference paths, independent true-null calibration paths and a future target per repetition. Targets/methods are paired within each repetition.",
                    scope="Controlled SIR mechanism experiment, not the full neural fitting pipeline, weekly reconstruction law or real-data validation.")
    (args.out_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(numerical_checks(args.seed)).to_csv(args.out_dir / "numerical_checks.csv", index=False)
    cases = {}
    for training_n in (0, *args.training):
        cases[training_n] = run_case(training_n, args)
        np.savez_compressed(args.out_dir / f"n{training_n}_replicates.npz", **cases[training_n])
    frame = write_summaries(cases, args)
    print(frame[frame.calibration == "fitted_reference"].pivot(index=["training_n", "method"],
          columns="target", values="rate").to_string())
    print(f"Results: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

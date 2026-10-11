"""Separate the reconstruction constraint from infection-only discrepancies.

Use the saved paired paths. Also take the simulator's nonnegative S losses as
daily case inputs and apply the same exponential reconstruction to I. This is
a processing sensitivity check, not a fitted observation model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as joint
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pandas as pd

DECAY = np.exp(-1/28.)


def upper_ranks(targets, reference):
    sorted_reference = np.sort(reference)
    return (1+len(reference)-np.searchsorted(sorted_reference, targets, side="left"))/(len(reference)+1.)


def algebra(country, saved):
    states = saved["observed_states"]
    residual = saved["observed_residual"]
    covariance = saved["observed_covariance"]
    scale, mean = saved["norm_std"]+1e-8, saved["norm_mean"]
    predicted = states[1:]-residual
    previous = states[:-1]*scale+mean
    predicted_physical = predicted*scale+mean
    predicted_I = np.exp(predicted_physical[:, 1])
    zi, zs, _, variance, vi, slope = joint.directions(residual, covariance)
    denominator = np.sqrt(np.maximum(variance, joint.FLOOR*vi))
    center = (previous[:, 0]+DECAY*np.exp(previous[:, 1])-
              predicted_physical[:, 0]-predicted_I)/scale[0]/denominator
    coefficient = -(predicted_I*scale[1]/scale[0]+slope)*np.sqrt(vi)/denominator
    linear = coefficient*zi
    dz = scale[1]*residual[:, 1]
    nonlinear = -predicted_I/scale[0]*(np.expm1(dz)-dz)/denominator
    identity = saved["observed_reconstruction_error"]/scale[0]/denominator
    error = zs-center-linear-nonlinear-identity
    if np.max(abs(error)) > 1e-6:
        raise AssertionError("Exact reconstruction decomposition failed.")
    rms = lambda x: float(np.sqrt(np.mean(x*x)))
    return dict(country=country, max_decomposition_error=float(np.max(abs(error))),
                I_residual_rms=rms(zi), weak_residual_rms=rms(zs),
                center_term_rms=rms(center), scaled_I_term_rms=rms(linear),
                nonlinear_remainder_rms=rms(nonlinear), constraint_error_term_rms=rms(identity),
                median_absolute_multiplier=float(np.median(abs(coefficient))),
                min_absolute_multiplier=float(np.min(abs(coefficient))),
                max_absolute_multiplier=float(np.max(abs(coefficient))),
                weak_linear_approximation_relative_rms=rms(nonlinear+identity)/max(rms(zs), 1e-30),
                weak_vs_scaled_I_correlation=float(np.corrcoef(zs, linear)[0, 1]))


def self_comparison(country, saved, edited):
    raw_energy = joint.energies(saved["null_residual"], saved["null_covariance"], saved["null_plugin"])
    states = saved["null_states"]
    scale, mean = saved["norm_std"]+1e-8, saved["norm_mean"]
    I = np.exp(states[..., 1]*scale[1]+mean[1])
    valid = np.all(I[:, 1:]-DECAY*I[:, :-1] >= 0, axis=1)[::2]
    rows = []
    for name, key in (("I_tangent", "reference_I_z"), ("full_tangent", "reference_joint_energy")):
        original_scores = raw_energy[name].mean(axis=1)
        changed_scores = np.mean(edited[key]**2, axis=1) if name == "I_tangent" else edited[key]
        reference = original_scores[1::2]
        before = upper_ranks(original_scores[::2], reference) <= .05
        after = upper_ranks(changed_scores[::2], reference) <= .05
        rows.append(dict(country=country, method=name, independent_targets=len(before), reference_n=len(reference),
                         original_upper_exceedances=int(before.sum()), original_upper_exceedance_rate=float(before.mean()),
                         reconstructed_upper_exceedances=int(after.sum()), reconstructed_upper_exceedance_rate=float(after.mean()),
                         targets_with_nonnegative_implied_cases=int(valid.sum()),
                         reconstructed_valid_exceedances=int(after[valid].sum()),
                         reconstructed_valid_exceedance_rate=float(after[valid].mean())))
    return rows


def reconstruct_I_from_S(states, mean, scale):
    physical = states*scale+mean
    cases = physical[..., :-1, 0]-physical[..., 1:, 0]
    if float(cases.min()) < -1e-12:
        raise ValueError("The original S paths have material upward increments.")
    # The simulator's projection roundoff can produce tiny negative S losses.
    cases = np.maximum(cases, 0.)
    rebuilt = np.exp(physical[..., 0, 1])
    result = states.copy()
    for step in range(joint.HORIZON):
        rebuilt = DECAY*rebuilt+cases[..., step]
        result[..., step+1, 1] = (np.log(rebuilt)-mean[1])/scale[1]
    return result, cases


def conditional_flow(country, data, saved, context, one_day, control, n_mc, seed):
    scale, mean = saved["norm_std"]+1e-8, saved["norm_mean"]
    start = data.val_features_df.index.get_loc(pd.Timestamp(joint.WINDOWS[country]))
    rng = np.random.default_rng(seed)
    rows = []
    for offset in np.unique(np.linspace(0, joint.HORIZON-1, 8, dtype=int)):
        pos = start+int(offset)
        history = jnp.asarray(data.val_features_df.iloc[pos-context["raw_lookback"]+1:pos+1].values)
        weekday = jnp.asarray(data.val_features_df.index[pos].weekday(), dtype=jnp.int32)
        ctl = control(history, weekday)
        noise = jnp.asarray(rng.standard_normal((n_mc, context["n_substeps"])))
        future, _ = one_day(history[-1], ctl, noise)
        future = np.asarray(future)
        initial_physical = np.asarray(history[-1])*scale+mean
        future_physical = future*scale+mean
        cases = initial_physical[0]-future_physical[:, 0]
        if cases.min() < -1e-12:
            raise ValueError("Unexpected upward susceptible transition.")
        cases = np.maximum(cases, 0.)
        rebuilt = future.copy()
        rebuilt[:, 1] = (np.log(DECAY*np.exp(initial_physical[1])+cases)-mean[1])/scale[1]
        pred = saved["observed_states"][offset+1]-saved["observed_residual"][offset]
        variance_i = saved["observed_covariance"][offset, 1, 1]
        original_z = (future[:, 1]-pred[1])/np.sqrt(variance_i)
        reconstructed_z = (rebuilt[:, 1]-pred[1])/np.sqrt(variance_i)
        observed_z = saved["observed_residual"][offset, 1]/np.sqrt(variance_i)
        rows.append(dict(country=country, offset=int(offset), n_mc=n_mc,
                         original_I_energy=float(np.mean(original_z**2)),
                         reconstructed_I_energy=float(np.mean(reconstructed_z**2)),
                         original_I_sd=float(np.std(original_z, ddof=1)),
                         reconstructed_I_sd=float(np.std(reconstructed_z, ddof=1)),
                         observed_I_z=float(observed_z),
                         reconstructed_I_mean=float(np.mean(reconstructed_z)),
                         reconstructed_I_q025=float(np.quantile(reconstructed_z, .025)),
                         reconstructed_I_q975=float(np.quantile(reconstructed_z, .975)),
                         mean_case_fraction=float(cases.mean()), min_case_fraction=float(cases.min())))
    return rows


def main(args):
    settings = json.loads((args.results/"settings.json").read_text())
    raw = joint.holdout._read_raw()
    cfg, data = joint.make_data(raw, settings["countries"][0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    model = joint.native._load_common_original9_model(cfg, data)
    jax.config.update("jax_enable_x64", True)
    context = joint.native._make_context(model, data, cfg)
    _, _, one_day, control = joint.make_functions(context)

    @eqx.filter_jit
    def evaluate(history, futures, weekday):
        out = jax.vmap(lambda x: context["evaluate_future"](history, x, weekday))(futures)
        return out[2], out[3], out[4]

    algebra_rows, self_rows, flow_rows, flow_checks, local_rows = [], [], [], [], []
    for country in settings["countries"]:
        _, data = joint.make_data(raw, country)
        with np.load(args.results/f"{country}.npz") as file:
            saved = {key: file[key] for key in file.files}
        algebra_rows.append(algebra(country, saved))
        with np.load(args.results/f"{country}_reconstructed.npz") as edited:
            self_rows.extend(self_comparison(country, saved, edited))
        mean, scale = saved["norm_mean"], saved["norm_std"]+1e-8
        states, cases = reconstruct_I_from_S(saved["null_states"], mean, scale)
        start = data.val_features_df.index.get_loc(pd.Timestamp(joint.WINDOWS[country]))
        history = jnp.asarray(data.val_features_df.iloc[start-context["raw_lookback"]+1:start+1].values)
        weekday = jnp.asarray(data.val_features_df.index[start].weekday(), dtype=jnp.int32)
        predictions, covariances, plugins = [], [], []
        for begin in range(0, len(states), args.batch):
            out = evaluate(history, jnp.asarray(states[begin:begin+args.batch, 1:]), weekday)
            predictions.append(np.asarray(out[0])); covariances.append(np.asarray(out[1])); plugins.append(np.asarray(out[2]))
        residual = states[:, 1:]-np.concatenate(predictions)
        covariance = np.concatenate(covariances)
        plugin = np.concatenate(plugins)
        energy = joint.energies(residual, covariance, plugin)
        observed = joint.energies(saved["observed_residual"], saved["observed_covariance"], saved["observed_plugin"])
        comparison = joint.compare_energy(country, observed, energy)
        for row in comparison:
            row["comparison"] = "I reconstructed from simulated S losses; processing sensitivity only"
        flow_rows.extend(comparison)
        identity = joint.reconstruction_error(states, mean, scale-1e-8)
        physical = states*scale+mean
        check = dict(country=country, min_daily_case_fraction=float(cases.min()),
                     max_daily_case_fraction=float(cases.max()),
                     max_reconstruction_identity_error=float(abs(identity).max()),
                     I_proxy_min=float(np.exp(physical[..., 1]).min()),
                     I_proxy_max=float(np.exp(physical[..., 1]).max()))
        flow_checks.append(check)
        zi, zw = joint.directions(residual, covariance)[:2]
        np.savez_compressed(args.results/f"{country}_flow_reconstructed.npz",
                            reference_I_z=zi, reference_weak_z=zw,
                            reference_joint_energy=energy["full_tangent"].mean(axis=1))
        seed = joint.native._country_seed(settings["seed"], country, "joint-residuals")+1
        local_rows.extend(conditional_flow(country, data, saved, context, one_day, control, settings["direct_mc"], seed))
        for name, rows in (("reconstruction_decomposition", algebra_rows), ("self_generated_comparison", self_rows),
                           ("flow_reference_comparison", flow_rows), ("flow_reconstruction_checks", flow_checks),
                           ("conditional_flow_comparison", local_rows)):
            pd.DataFrame(rows).to_csv(args.results/f"{name}.csv", index=False)
        print(json.dumps(dict(country=country, algebra=algebra_rows[-1], self_comparison=self_rows[-2:],
                              flow_I=[r for r in comparison if r["method"] == "I_tangent"][0], flow_check=check)), flush=True)
    (args.results/"mechanism_settings.json").write_text(json.dumps(dict(
        source="Existing six-country path banks and the same 48 one-day anchor seeds.",
        self_comparison="Even-index paths as targets; odd original paths as independent references; upper mean-energy ranks at 0.05. Shared reference bank; no repeated fits.",
        algebra="Exact decomposition of remaining S residual into center mismatch, scaled log-I residual, exponential remainder and reconstruction-identity error.",
        forward_reconstruction="Daily nonnegative S loss as case fraction; I_next=exp(-1/28)*I_current+case_fraction. Preserve S. Recompute controls and scores on transformed histories.",
        omitted="No reporting noise, delay, seven-day smoothing, refit, or observation-model calibration.",
        scope="Separate consequences of the reconstruction relation from the unspecified law of daily cases; do not interpret either transformed bank as a validated replacement null law."
    ), indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--batch", type=int, default=250)
    main(parser.parse_args())

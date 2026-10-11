"""Explore joint residuals on the six SIR windows already used in the paper.

Reuse the fitted network, projected simulator and tangent recursion. No refits,
new window selection, or claims of repeated-fit calibration are made here.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import pandas as pd

import sir_data
from experiments import run_fixed_calendar_holdout as holdout
from experiments import run_sir_sde_native_country_audit as native

logging.getLogger().setLevel(logging.WARNING)

HERE = Path(__file__).resolve().parent
# The existing bundles use two directory names for the same retained fit.
MODEL = native.COMMON_MODEL_PATH
if not MODEL.is_file():
    MODEL = ROOT / "models/country_cv/corrected_20260714_fixednorm_matchedsolver/neural_sde_sir_valFIN_baseline_recov28_frzgamma.eqx"
WINDOWS = {"CZE": "2021-01-01", "GRC": "2021-01-01", "MDA": "2022-08-08",
           "FIN": "2022-04-02", "NOR": "2022-06-04", "SWE": "2022-06-04"}
HORIZON = 60
RIDGES = (1e-8, 1e-6, 1e-4, 1e-2)
FLOOR = 1e-12


def make_data(raw, country):
    cfg = holdout._config(country)
    data = holdout._build_lightweight_data(raw, cfg, country)
    if country not in ("CZE", "GRC"):
        physical = sir_data.prepare_sir_countries(
            raw, [country], cfg.TRAINING_START_DATE,
            recovery_days=cfg.SIR_RECOVERY_DAYS,
            active_threshold=cfg.SIR_ACTIVE_THRESHOLD,
            incidence_source=cfg.SIR_INCIDENCE_SOURCE,
            incidence_blend_weight=cfg.SIR_INCIDENCE_BLEND_WEIGHT)[country]
        logged = physical.copy()
        logged["I"] = np.log(logged["I"])
        normalized = (logged - data.norm_mean) / (data.norm_std + 1e-8)
        data = data._replace(val_features_df=normalized)
    return cfg, data


def make_functions(context):
    @eqx.filter_jit
    def evaluate(history, future, weekday):
        out = context["evaluate_future"](history, future, weekday)
        return out[0], out[2], out[3], out[4]

    @eqx.filter_jit
    def simulate(history, noise, weekday):
        future, clips = jax.vmap(lambda x: context["simulate_one"](history, x, weekday))(noise)
        out = jax.vmap(lambda x: context["evaluate_future"](history, x, weekday))(future)
        return future, out[2], out[3], out[4], clips

    @eqx.filter_jit
    def one_day(state, control, noise):
        return jax.vmap(lambda x: context["simulate_one_day"](state, control, x))(noise)

    @eqx.filter_jit
    def control(history, weekday):
        return context["control_vector"](history, weekday)

    return evaluate, simulate, one_day, control


def directions(residual, cov):
    vi = np.maximum(cov[..., 1, 1], 1e-12)  # Same I floor as the paper.
    slope = cov[..., 0, 1] / vi
    weak = residual[..., 0] - slope * residual[..., 1]
    variance = cov[..., 0, 0] - cov[..., 0, 1] ** 2 / vi
    if np.min(variance / vi) < -1e-10:
        raise ValueError("Tangent covariance is not positive semidefinite.")
    variance = np.maximum(variance, 0.)
    zi = residual[..., 1] / np.sqrt(vi)
    zw = weak / np.sqrt(np.maximum(variance, FLOOR * vi))
    return zi, zw, weak, variance, vi, slope


def energies(residual, cov, plugin):
    zi, zw, weak, variance, vi, _ = directions(residual, cov)
    out = {
        "I_plugin": residual[..., 1] ** 2 / np.maximum(plugin[..., 1], 1e-12),
        "I_tangent": zi ** 2,
        "fixed_both": np.sum(residual ** 2, axis=-1) / 2.,
        "diagonal_tangent": (zi ** 2 + residual[..., 0] ** 2 /
                             np.maximum(cov[..., 0, 0], FLOOR * vi)) / 2.,
        "full_tangent": (zi ** 2 + zw ** 2) / 2.,
        "weak_tangent": zw ** 2,
        "full_retained": (zi ** 2 + np.where(variance > FLOOR * vi, zw ** 2, 0.)) / 2.,
    }
    for ridge in RIDGES:
        out[f"ridge_{ridge:g}"] = (zi ** 2 + weak ** 2 / (variance + ridge * vi)) / 2.
    return out


def rank(value, reference):
    return float((1 + np.count_nonzero(reference >= value)) / (len(reference) + 1))


def compare_energy(country, obs, null):
    rows = []
    for method in obs:
        target = float(obs[method].mean())
        values = null[method].mean(axis=1)
        center = float(np.median(values[::2]))
        reference = values[1::2]
        rows.append(dict(country=country, method=method, observed=target,
                         reference_q025=float(np.quantile(reference, .025)),
                         reference_median=float(np.median(reference)),
                         reference_q975=float(np.quantile(reference, .975)),
                         observed_to_reference_median=target / np.median(reference),
                         upper_rank=rank(target, reference),
                         lower_rank=rank(-target, -reference),
                         centered_rank=rank(abs(target-center), np.abs(reference-center)),
                         reference_n=len(reference)))
    return rows


def ce_features(z):
    zeros = np.zeros((HORIZON, 1))
    return np.array([list(native.compute_path_metrics(row, zeros).values())[:6]
                     for row in z])


def compare_features(country, observed_z, null_z):
    obs_features = np.concatenate([ce_features(z[None])[0] for z in observed_z])
    features = np.column_stack([ce_features(z) for z in null_z])
    names = [f"{direction}_{metric}" for direction in ("I", "weak")
             for metric in native.PRIMARY_COMPONENTS]
    centers = np.median(features[::2], axis=0)
    scales = np.std(features[::2], axis=0, ddof=1)
    scales = np.maximum(scales, 1e-12)
    tails_upper = np.tile([False, True, False, True, False, False], 2)
    target = np.where(tails_upper, np.maximum(obs_features-centers, 0), abs(obs_features-centers)) / scales
    refs = np.where(tails_upper, np.maximum(features[1::2]-centers, 0), abs(features[1::2]-centers)) / scales
    rows = []
    for method, indices in (("I_six_features", np.arange(6)),
                            ("weak_six_features", np.arange(6, 12)),
                            ("joint_twelve_features", np.arange(12))):
        j = indices[np.argmax(target[indices])]
        rows.append(dict(country=country, method=method, observed_score=float(target[j]),
                         reference_rank=rank(target[j], refs[:, indices].max(axis=1)),
                         dominant_feature=names[j]))
    return rows


def reconstruction_error(states, norm_mean, norm_std):
    # This is the inverse of the reconstruction's normalization, including its
    # existing 1e-8 denominator offset, applied equally to target and references.
    physical = states * (np.asarray(norm_std) + 1e-8) + np.asarray(norm_mean)
    susceptible = physical[..., 0]
    infectious = np.exp(physical[..., 1])
    return np.diff(susceptible, axis=-1) + infectious[..., 1:] - np.exp(-1/28.) * infectious[..., :-1]


def direct_checks(country, states, history, weekday, obs_cov, obs_residual, context,
                  one_day, control, n_mc, seed):
    offsets = np.unique(np.linspace(0, HORIZON-1, 8, dtype=int))
    rows = []
    rng = np.random.default_rng(seed)
    for offset in offsets:
        full = np.concatenate([np.asarray(history), states[1:offset+1]], axis=0)
        hist = jnp.asarray(full[-len(history):])
        ctl = control(hist, jnp.asarray((int(weekday)+int(offset)) % 7))
        noise = jnp.asarray(rng.standard_normal((n_mc, context["n_substeps"])))
        future, clips = one_day(hist[-1], ctl, noise)
        future = np.asarray(future)
        covariance = np.cov(future, rowvar=False)
        ci = obs_cov[offset, 1, 1]
        slope = obs_cov[offset, 0, 1] / max(ci, 1e-12)
        vector = np.array([1., -slope])
        tangent_v = max(float(vector @ obs_cov[offset] @ vector), 0.)
        mc_v = float(vector @ covariance @ vector)
        pred = states[offset+1] - obs_residual[offset]
        mean_error = float(vector @ (future.mean(axis=0)-pred))
        weak_obs = float(vector @ obs_residual[offset])
        weak_mc = (future-pred) @ vector
        rows.append(dict(country=country, offset=int(offset), n_mc=n_mc,
                         tangent_weak_variance=tangent_v, mc_variance_same_direction=mc_v,
                         tangent_to_mc_weak_variance=tangent_v/mc_v if mc_v>0 else np.nan,
                         tangent_to_mc_I_variance=ci/covariance[1, 1],
                         zero_noise_bias_in_weak_mc_sd=mean_error/np.sqrt(mc_v) if mc_v>0 else np.nan,
                         observed_weak_in_mc_sd=weak_obs/np.sqrt(mc_v) if mc_v>0 else np.nan,
                         observed_weak_percentile=float(np.mean(weak_mc <= weak_obs)),
                         mc_clip_fraction=float(np.mean(np.asarray(clips)) / context["n_substeps"])))
    return rows


def run(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(countries=args.countries, windows={c: WINDOWS[c] for c in args.countries},
                    horizon=HORIZON, paths=args.paths, batch=args.batch, seed=args.seed,
                    direct_mc=args.direct_mc, model=str(MODEL.relative_to(ROOT)),
                    covariance="existing projected tangent recursion, float64 evaluation",
                    weak_direction="r_S - C_SI/C_II * r_I in training-normalized coordinates",
                    numerical_variance_floor=f"{FLOOR} times C_II for the remaining S direction",
                    fixed_weights="identity matrix in the existing training-normalized coordinates",
                    ridge_values=RIDGES,
                    ridge_rule="replace remaining S variance v by v + lambda*C_II; keep I contribution",
                    comparison="paired paths; even pilot, odd reference; centered mean energy and existing six features per direction",
                    status="exploratory reanalysis of existing windows; no repeated-fit calibration",
                    versions={"jax": jax.__version__, "numpy": np.__version__, "equinox": eqx.__version__})
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    raw = holdout._read_raw()
    cfg, first_data = make_data(raw, args.countries[0])
    native.COMMON_MODEL_PATH = MODEL
    # The checkpoint stores float32 parameters. Load with its original dtype,
    # then evaluate states and the small covariance direction in float64.
    jax.config.update("jax_enable_x64", False)
    model = native._load_common_original9_model(cfg, first_data)
    jax.config.update("jax_enable_x64", True)
    context = native._make_context(model, first_data, cfg)
    evaluate, simulate, one_day, control = make_functions(context)
    all_energy, all_features, all_geometry, all_checks = [], [], [], []
    for country in args.countries:
        started = time.monotonic()
        cfg, data = (cfg, first_data) if country == args.countries[0] else make_data(raw, country)
        start = data.val_features_df.index.get_loc(pd.Timestamp(WINDOWS[country]))
        lookback = context["raw_lookback"]
        history = jnp.asarray(data.val_features_df.iloc[start-lookback+1:start+1].values)
        observed_states = np.asarray(data.val_features_df.iloc[start:start+HORIZON+1].values)
        weekday = jnp.asarray(data.val_features_df.index[start].weekday(), dtype=jnp.int32)
        zi, predicted, cov, plugin = [np.asarray(x) for x in evaluate(history, jnp.asarray(observed_states[1:]), weekday)]
        residual = observed_states[1:]-predicted
        np.testing.assert_allclose(zi, directions(residual, cov)[0], rtol=1e-12, atol=1e-12)
        country_seed = native._country_seed(args.seed, country, "joint-residuals")
        rng = np.random.default_rng(country_seed)
        collected = [[] for _ in range(5)]
        print(f"{country}: observed mean I energy={np.mean(zi**2):.6g}; simulating {args.paths} paths", flush=True)
        for start_batch in range(0, args.paths, args.batch):
            n = min(args.batch, args.paths-start_batch)
            noise = jnp.asarray(rng.standard_normal((n, HORIZON, context["n_substeps"])))
            batch = simulate(history, noise, weekday)
            for items, values in zip(collected, batch):
                items.append(np.asarray(values))
        future, null_pred, null_cov, null_plugin, clips = [np.concatenate(x) for x in collected]
        null_residual = future-null_pred
        null_states = np.concatenate([np.broadcast_to(observed_states[0], (args.paths, 1, 2)), future], axis=1)
        obs_energy = energies(residual, cov, plugin)
        null_energy = energies(null_residual, null_cov, null_plugin)
        od = directions(residual, cov)
        nd = directions(null_residual, null_cov)
        energy_rows = compare_energy(country, obs_energy, null_energy)
        feature_rows = compare_features(country, od[:2], nd[:2])
        obs_recon = reconstruction_error(observed_states, data.norm_mean, data.norm_std)
        null_recon = reconstruction_error(null_states, data.norm_mean, data.norm_std)
        geometry = dict(country=country, start=WINDOWS[country],
                        median_remaining_to_I_variance=float(np.median(od[3]/od[4])),
                        min_remaining_to_I_variance=float(np.min(od[3]/od[4])),
                        median_abs_covariance_correlation=float(np.median(np.abs(cov[:, 0, 1]) /
                                                np.sqrt(np.maximum(cov[:, 0, 0]*cov[:, 1, 1], 1e-300)))),
                        observed_weak_mean=float(od[1].mean()),
                        observed_weak_mean_energy=float(np.mean(od[1]**2)),
                        observed_floor_fraction=float(np.mean(od[3] <= FLOOR*od[4])),
                        reference_floor_fraction=float(np.mean(nd[3] <= FLOOR*nd[4])),
                        reference_paths_with_floor=float(np.mean(np.any(nd[3] <= FLOOR*nd[4], axis=1))),
                        reference_clip_fraction=float(np.mean(clips)/(HORIZON*context["n_substeps"])),
                        reconstruction_observed_max_abs=float(np.max(abs(obs_recon))),
                        reconstruction_observed_rms=float(np.sqrt(np.mean(obs_recon**2))),
                        reconstruction_reference_median_rms=float(np.median(np.sqrt(np.mean(null_recon**2, axis=1)))))
        checks = direct_checks(country, observed_states, history, weekday, cov, residual, context,
                               one_day, control, args.direct_mc, country_seed+1)
        np.savez_compressed(out/f"{country}.npz", observed_states=observed_states, null_states=null_states,
                            observed_residual=residual, null_residual=null_residual,
                            observed_covariance=cov, null_covariance=null_cov,
                            observed_plugin=plugin, null_plugin=null_plugin,
                            norm_mean=data.norm_mean, norm_std=data.norm_std,
                            dates=data.val_features_df.index[start:start+HORIZON+1].strftime("%Y-%m-%d").to_numpy(dtype="U10"),
                            observed_reconstruction_error=obs_recon, null_reconstruction_error=null_recon)
        all_energy.extend(energy_rows); all_features.extend(feature_rows)
        all_geometry.append(geometry); all_checks.extend(checks)
        for name, rows in (("energy_comparison", all_energy), ("feature_comparison", all_features),
                           ("geometry", all_geometry), ("direct_checks", all_checks)):
            pd.DataFrame(rows).to_csv(out/f"{name}.csv", index=False)
        print(json.dumps(dict(country=country, seconds=round(time.monotonic()-started, 1),
                              geometry=geometry, features=feature_rows,
                              energy=[x for x in energy_rows if x["method"] in ("I_tangent", "fixed_both", "full_tangent")]), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", nargs="+", choices=WINDOWS, default=list(WINDOWS))
    parser.add_argument("--paths", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=250)
    parser.add_argument("--direct-mc", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026100711)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results")
    args = parser.parse_args()
    if args.paths < 20 or args.paths % 2:
        raise ValueError("Use an even number of paths, at least 20.")
    run(args)

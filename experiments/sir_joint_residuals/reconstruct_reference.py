"""Isolate the daily reconstruction relation by editing saved reference paths.

Keep each simulated I trajectory and its starting S. Reconstruct S from
I_next - exp(-1/28)*I_current, then rescore both coordinates using the original
fitted model. This is an explanatory path transformation, not an observation
model, a replacement null law, or a calibrated test.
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


def conditional_comparison(country, data, saved, context, one_day, control, n_mc, seed):
    start = data.val_features_df.index.get_loc(pd.Timestamp(joint.WINDOWS[country]))
    scale = saved["norm_std"] + 1e-8
    mean = saved["norm_mean"]
    rows = []
    rng = np.random.default_rng(seed)
    for offset in np.unique(np.linspace(0, joint.HORIZON-1, 8, dtype=int)):
        pos = start+int(offset)
        history = jnp.asarray(data.val_features_df.iloc[pos-context["raw_lookback"]+1:pos+1].values)
        weekday = jnp.asarray(data.val_features_df.index[pos].weekday(), dtype=jnp.int32)
        ctl = control(history, weekday)
        noise = jnp.asarray(rng.standard_normal((n_mc, context["n_substeps"])))
        future, _ = one_day(history[-1], ctl, noise)
        future = np.asarray(future)
        physical = future*scale+mean
        initial = np.asarray(history[-1])*scale+mean
        incidence = np.exp(physical[:, 1])-np.exp(-1/28.)*np.exp(initial[1])
        edited = future.copy()
        edited[:, 0] = (initial[0]-incidence-mean[0])/scale[0]
        cov = saved["observed_covariance"][offset]
        pred = saved["observed_states"][offset+1]-saved["observed_residual"][offset]
        vector = np.array([1., -cov[0, 1]/cov[1, 1]])
        variance = float(vector@cov@vector)
        original_z = (future-pred)@vector/np.sqrt(variance)
        edited_z = (edited-pred)@vector/np.sqrt(variance)
        observed_z = float(saved["observed_residual"][offset]@vector/np.sqrt(variance))
        rows.append(dict(country=country, offset=int(offset), n_mc=n_mc,
                         observed_weak_z=observed_z,
                         original_reference_energy=float(np.mean(original_z**2)),
                         reconstructed_reference_energy=float(np.mean(edited_z**2)),
                         original_q025=float(np.quantile(original_z, .025)),
                         original_q975=float(np.quantile(original_z, .975)),
                         reconstructed_q025=float(np.quantile(edited_z, .025)),
                         reconstructed_q975=float(np.quantile(edited_z, .975)),
                         original_observed_percentile=float(np.mean(original_z <= observed_z)),
                         reconstructed_observed_percentile=float(np.mean(edited_z <= observed_z)),
                         negative_implied_incidence_fraction=float(np.mean(incidence < 0)),
                         reconstructed_S_outside_bounds=float(np.mean((initial[0]-incidence < 1e-6) |
                                                                       (initial[0]-incidence > 1-1e-6)))))
    return rows


def main(args):
    settings = json.loads((args.results / "settings.json").read_text())
    raw = joint.holdout._read_raw()
    cfg, data = joint.make_data(raw, settings["countries"][0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    model = joint.native._load_common_original9_model(cfg, data)
    jax.config.update("jax_enable_x64", True)
    context = joint.native._make_context(model, data, cfg)
    _, _, one_day, control = joint.make_functions(context)

    @eqx.filter_jit
    def evaluate_batch(history, futures, weekday):
        out = jax.vmap(lambda x: context["evaluate_future"](history, x, weekday))(futures)
        return out[2], out[3], out[4]

    all_rows, relation_rows = [], []
    for country in settings["countries"]:
        _, data = joint.make_data(raw, country)
        if args.conditional_only:
            with np.load(args.results/f"{country}.npz") as saved:
                seed = joint.native._country_seed(settings["seed"], country, "joint-residuals")+1
                rows = conditional_comparison(country, data, saved, context, one_day, control,
                                              settings["direct_mc"], seed)
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(args.results/"conditional_reconstruction_comparison.csv", index=False)
            print(json.dumps(dict(country=country,
                                  original_mean_energy=float(np.mean([r["original_reference_energy"] for r in rows])),
                                  edited_mean_energy=float(np.mean([r["reconstructed_reference_energy"] for r in rows])),
                                  observed_in_original_95=sum(r["original_q025"] <= r["observed_weak_z"] <= r["original_q975"] for r in rows),
                                  observed_in_edited_95=sum(r["reconstructed_q025"] <= r["observed_weak_z"] <= r["reconstructed_q975"] for r in rows))), flush=True)
            continue
        with np.load(args.results/f"{country}.npz") as saved:
            states = saved["null_states"].copy()
            observed = joint.energies(saved["observed_residual"], saved["observed_covariance"], saved["observed_plugin"])
            original_weak = joint.directions(saved["null_residual"], saved["null_covariance"])[1]
            scale = saved["norm_std"] + 1e-8
            mean = saved["norm_mean"]
        physical = states * scale + mean
        infectious = np.exp(physical[..., 1])
        implied_incidence = infectious[:, 1:] - np.exp(-1/28.) * infectious[:, :-1]
        rebuilt_s = physical[:, :1, 0] - np.cumsum(implied_incidence, axis=1)
        outside = (rebuilt_s < 1e-6) | (rebuilt_s > 1-1e-6)
        rebuilt_s = np.clip(rebuilt_s, 1e-6, 1-1e-6)
        states[:, 1:, 0] = (rebuilt_s-mean[0]) / scale[0]
        start = data.val_features_df.index.get_loc(pd.Timestamp(joint.WINDOWS[country]))
        length = context["raw_lookback"]
        history = jnp.asarray(data.val_features_df.iloc[start-length+1:start+1].values)
        weekday = jnp.asarray(data.val_features_df.index[start].weekday(), dtype=jnp.int32)
        predictions, covariances, plugins = [], [], []
        for begin in range(0, len(states), args.batch):
            arrays = evaluate_batch(history, jnp.asarray(states[begin:begin+args.batch, 1:]), weekday)
            predictions.append(np.asarray(arrays[0]))
            covariances.append(np.asarray(arrays[1]))
            plugins.append(np.asarray(arrays[2]))
        residual = states[:, 1:] - np.concatenate(predictions)
        covariance = np.concatenate(covariances)
        plugin = np.concatenate(plugins)
        energy = joint.energies(residual, covariance, plugin)
        rows = joint.compare_energy(country, observed, energy)
        for row in rows:
            row["comparison"] = "S reconstructed from simulated I; descriptive only"
        weak = joint.directions(residual, covariance)[1]
        relation = dict(country=country, negative_implied_incidence_fraction=float(np.mean(implied_incidence < 0)),
                        negative_incidence_path_fraction=float(np.mean(np.any(implied_incidence < 0, axis=1))),
                        susceptible_clip_fraction=float(np.mean(outside)),
                        reconstruction_max_abs_error=float(np.max(abs(joint.reconstruction_error(states, mean, scale-1e-8)))),
                        original_reference_weak_energy_median=float(np.median(np.mean(original_weak**2, axis=1))),
                        transformed_reference_weak_energy_median=float(np.median(np.mean(weak**2, axis=1))))
        # Save only the rescored curves needed for comparison; all input paths
        # remain in the original result files and the edit is deterministic.
        np.savez_compressed(args.results/f"{country}_reconstructed.npz",
                            reference_weak_z=weak, reference_I_z=joint.directions(residual, covariance)[0],
                            reference_weak_energy=np.mean(weak**2, axis=1),
                            reference_joint_energy=np.mean(energy["full_tangent"], axis=1))
        all_rows.extend(rows)
        relation_rows.append(relation)
        pd.DataFrame(all_rows).to_csv(args.results/"reconstructed_reference_comparison.csv", index=False)
        pd.DataFrame(relation_rows).to_csv(args.results/"reconstructed_reference_checks.csv", index=False)
        print(json.dumps(relation), flush=True)
    if args.conditional_only:
        return
    (args.results/"reconstruction_settings.json").write_text(json.dumps(dict(
        transformation="Keep simulated I and initial S; set S_next=S_current-(I_next-exp(-1/28)*I_current), then clip S to original bounds.",
        scoring="Recompute controls, zero-noise predictions and tangent covariances on each edited path.",
        unchanged="I values, model parameters, pre-window history, score definitions, even/odd split",
        scope="Explanatory transformation of already-saved simulations; not a complete observation model or calibrated replacement reference law.",
        negative_incidence="Counted and reported; no paths are dropped. Negative values would prevent interpreting the inverse map as nonnegative case counts."
    ), indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--batch", type=int, default=250)
    parser.add_argument("--conditional-only", action="store_true",
                        help="At the 48 original anchors, change only the next S; hold history, center and covariance fixed.")
    main(parser.parse_args())

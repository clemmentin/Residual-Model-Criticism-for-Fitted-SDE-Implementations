r"""Replay saved report paths with a second fixed Gaussian moment bank.

Run from the repository root with the existing environment:
    .\.venv\Scripts\python.exe -B experiments/sir_case_observation/conditional_moment_bank_check.py

Default source: results/conditional_moment_power_20261010. The second bank has
256 ordinary Gaussian inputs and seed 2026101005. No outer path is generated.
Every source pilot, reference, target and observed report is retained, together
with its original zero-input centre and tangent variance. All new conditional
moments and the new pilot IQR transform are recomputed from the second bank.

Outputs have the original run's array/table layout, so the existing analysis,
SD follow-up and plotting scripts accept this directory via --out-dir. The two
banks share outer paths: their sample sizes must not be added or their rows
treated as independent outer repetitions. A small interface check may use a
small --source-dir, --inner-draws 4 and a separate --out-dir; each source pilot
must still contain the original 2500 paths. Existing results are not overwritten.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from conditional_moment_power import (FEATURES, METHODS, STATISTICS, UPPER_COLUMNS,
                                     feature_matrix, iqr_parameters, score_iqr, rank_scores)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UNCHANGED_ARRAYS = ("counts", "latent_centers", "tangent_variances")


def read_arrays(path):
    with np.load(path) as saved:
        return {name: saved[name].copy() for name in saved.files}


def main(args):
    import neural_path_power as old

    source_dir, out = args.source_dir.resolve(), args.out_dir.resolve()
    if source_dir == out:
        raise ValueError("The replay output must differ from the source directory.")
    source_settings = json.loads((source_dir/"settings.json").read_text(encoding="utf-8"))
    for key, expected in (("features", FEATURES), ("methods", METHODS), ("statistics", STATISTICS), ("targets", old.TARGETS)):
        if tuple(source_settings[key]) != tuple(expected):
            raise ValueError(f"Source {key} differ from the original conditional-moment comparison.")
    if source_settings["variance_floor"] != 1. or source_settings["nominal_level"] != .05:
        raise ValueError("The source must use variance floor one and nominal level .05.")
    same_bank_seed = args.bank_seed == source_settings["bank_seed"]
    if args.inner_draws < 2:
        raise ValueError("Use at least two inner draws.")
    if same_bank_seed and not args.allow_source_bank_for_check:
        raise ValueError("Use a distinct bank seed, or explicitly allow the source bank for an implementation check.")
    countries, targets = source_settings["countries"], source_settings["targets"]
    groups, references, targets_per_group = (source_settings[k] for k in
                                            ("reference_groups", "references_per_group", "targets_per_group"))
    for country in countries:
        for law in ["pilot", "reference", *targets, "observed", "ranks"]:
            if not (source_dir/f"{country}_{law}.npz").exists():
                raise FileNotFoundError(source_dir/f"{country}_{law}.npz")
    out.mkdir(parents=True, exist_ok=True)
    if (out/"settings.json").exists() or any(out.glob("*.npz")):
        raise FileExistsError(f"Existing results in {out}; choose a new --out-dir.")

    amplitude, phi = source_settings["report_amplitude"], source_settings["report_phi"]
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv",
                      usecols=list(dict.fromkeys(old.joint.holdout.RAW_COLUMNS+["new_cases"])), parse_dates=["date"])
    cfg, first_data = old.joint.make_data(raw, "CZE")
    old.joint.native.COMMON_MODEL_PATH = ROOT/Path(source_settings["model"])
    old.jax.config.update("jax_enable_x64", False)
    network = old.joint.native._load_common_original9_model(cfg, first_data)
    old.jax.config.update("jax_enable_x64", True)
    original = old.joint.native._make_context(network, first_data, cfg)
    substeps = original["n_substeps"]
    location, scale = np.asarray(first_data.norm_mean), np.asarray(first_data.norm_std)+1e-8
    weekday = old.jnp.asarray(6, dtype=old.jnp.int32)
    bank = np.random.default_rng(args.bank_seed).standard_normal((args.inner_draws, 7, substeps))
    fixed_bank = old.jnp.asarray(bank)
    np.savez_compressed(out/"gaussian_bank.npz", gaussian_inputs=bank)

    settings = dict(source_settings)
    settings.update(
        bank_seed=args.bank_seed, inner_draws=args.inner_draws, inner_history_batch=1,
        replay_source=str(source_dir), source_bank_seed=source_settings["bank_seed"],
        source_inner_draws=source_settings["inner_draws"], new_outer_paths=0,
        same_bank_implementation_check=same_bank_seed,
        shared_outer_paths_with_source=True,
        generation="No outer generation in this run. Replay every saved source count path, retaining its original centres, tangent variances, group assignment and initial state. The seed field records the original outer seed; it is not used to draw new outer noise here.",
        source_generation=source_settings["generation"],
        bank="A second ordinary Gaussian bank: default_rng(bank_seed).standard_normal((inner_draws,7,n_substeps)). Shared by both countries and every pilot/reference/target/observed history, independent of the source bank and the original outer generation. Evaluate the common initial history once per country and reuse it.",
        pilot="Replay the same source 2500 original even-index pilot report paths. Preserve the old residual features exactly; recompute finite-bank conditional moments and new residual features, then recompute each method's pilot median/IQR. Only the new method's transform can change.",
        intervals="Pointwise approximate group-t intervals and paired method differences within this bank, conditional on the fixed source pilot paths and this bank. The original group assignment is unchanged. This run and its source share every outer path, so do not pool them as additional independent targets or groups. Two banks do not estimate general bank-to-bank uncertainty.",
        observed="Rescore the identical source actual reports against the identical pooled source reference paths under the second bank. The resulting ranks remain retrospective and are not used to select a rule or a bank.",
        unchanged_checks="For every saved dataset, counts, original centres, tangent variances and old-method features are checked against the source with exact array equality. Old-method scores and all old-method target ranks must also match exactly. New conditional means/variances and features must be finite, with nonnegative variance.",
        scope="Second independent inner-bank sensitivity check on the same outer experiment. All source target laws and both countries are retained by default. No refitting, new outer sample, manuscript change, or claim that finite-bank conditional moments are exact.")
    if same_bank_seed:
        settings["bank"] = "Explicit same-seed implementation check against the source bank. This is not the independent second-bank experiment. The requested draw count is recorded in inner_draws."
        settings["scope"] = "Same-bank replay check of histories, moments and scoring, using the source outer paths. No new outer observations or independent-bank evidence are produced."
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")

    @old.eqx.filter_jit
    def moment(history, population):
        def one(noise):
            future, _ = original["simulate_one"](history, noise, weekday)
            return population*old.jnp.maximum((history[-1, 0]-future[-1, 0])*network.norm_std[0], 0.)
        u = amplitude*old.jax.vmap(one)(fixed_bank)
        mean = old.jnp.mean(u)
        variance = old.jnp.mean(u+phi*u*u)+old.jnp.mean((u-mean)**2)
        return mean, variance

    rows, paired, group_rows, floor_rows, scale_rows, observed_rows, checks = [], [], [], [], [], [], []
    for country in countries:
        began_country = time.monotonic()
        source = raw[raw.iso_code.eq(country)].sort_values("date")
        population = float(source.population.dropna().iloc[0])
        source_pilot = read_arrays(source_dir/f"{country}_pilot.npz")
        if len(source_pilot["counts"]) != 2500:
            raise ValueError(f"{country}: the source pilot must contain the original 2500 paths.")
        initial_history = source_pilot["initial_history"].copy()
        initial_raw = source_pilot["initial_raw_state"].copy()
        initial_report = float(source_pilot["initial_report"])
        first_mean, first_variance = [float(x) for x in moment(old.jnp.asarray(initial_history), old.jnp.asarray(population))]
        weeks = source_pilot["counts"].shape[1]

        def replay(law, pilots=None):
            began = time.monotonic()
            source_path = source_dir/f"{country}_{law}.npz"
            payload = read_arrays(source_path)
            counts = payload["counts"]
            if counts.shape[1] != weeks:
                raise ValueError(f"{country} {law}: report count differs from the source pilot.")
            history = np.repeat(initial_history[None], len(counts), axis=0)
            raw_state = np.repeat(initial_raw[None], len(counts), axis=0)
            previous = np.full(len(counts), initial_report)
            mean, variance = np.empty_like(counts, dtype=float), np.empty_like(counts, dtype=float)
            for j in range(weeks):
                if j == 0:
                    mean[:, j], variance[:, j] = first_mean, first_variance
                    print(f"{country} {law}: reused initial-history moments for {len(counts)} paths", flush=True)
                else:
                    began_report = time.monotonic()
                    for i, h in enumerate(history):
                        m, v = moment(old.jnp.asarray(h), old.jnp.asarray(population))
                        mean[i, j], variance[i, j] = float(m), float(v)
                        if (i+1) % 1000 == 0 or i+1 == len(counts):
                            print(f"{country} {law} report {j+1}/{weeks}: {i+1}/{len(counts)} histories, "
                                  f"{time.monotonic()-began_report:.1f}s", flush=True)
                if j+1 < weeks:
                    generated = counts[:, j]
                    history, raw_state, _ = old.advance(history, raw_state, previous, generated, population, location, scale)
                    previous = generated
            if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)) or np.any(variance < 0):
                raise ValueError(f"{country} {law}: invalid second-bank conditional moments.")

            centers, tangent = payload["latent_centers"], payload["tangent_variances"]
            old_z, old_floor = old.standardized(counts, centers, tangent, amplitude, phi, "tangent", 1.)
            new_z = (counts-mean)/np.sqrt(np.maximum(variance, 1.))
            matrix = np.stack([feature_matrix(old.features(z)) for z in (old_z, new_z)], axis=1)
            if not np.all(np.isfinite(matrix)):
                raise ValueError(f"{country} {law}: nonfinite second-bank features.")
            np.testing.assert_array_equal(matrix[:, 0], payload["features"][:, 0])
            payload.update(conditional_mean=mean, conditional_variance=variance, features=matrix)
            old_score_equal = None
            if pilots is not None:
                scores = np.stack([score_iqr(matrix[:, m], pilots[:, m]) for m in range(2)], axis=1)
                np.testing.assert_array_equal(scores[:, 0], payload["scores"][:, 0])
                payload["scores"] = scores
                old_score_equal = True

            old_center = amplitude*centers
            old_variance = old_center+phi*old_center**2+(1+phi)*amplitude**2*tangent
            for method, floored, raw_variance in zip(METHODS, (old_floor, variance < 1.), (old_variance, variance)):
                zero = raw_variance == 0
                floor_rows.append(dict(country=country, law=law, method=method, paths=len(counts), reports=counts.size,
                                       reports_using_floor=int(floored.sum()), reports_using_floor_fraction=float(floored.mean()),
                                       paths_using_floor=int(np.any(floored, axis=1).sum()),
                                       paths_using_floor_fraction=float(np.mean(np.any(floored, axis=1))),
                                       reports_with_zero_variance=int(zero.sum()), reports_with_zero_variance_fraction=float(zero.mean()),
                                       paths_with_zero_variance=int(np.any(zero, axis=1).sum()),
                                       paths_with_zero_variance_fraction=float(np.mean(np.any(zero, axis=1)))))
            # Re-read the source for an exact check after replay; no source array was modified.
            with np.load(source_path) as original_file:
                for key in UNCHANGED_ARRAYS:
                    np.testing.assert_array_equal(payload[key], original_file[key])
            np.savez_compressed(out/f"{country}_{law}.npz", **payload)
            checks.append(dict(country=country, law=law, paths=len(counts), counts_equal_to_source=True,
                               latent_centers_equal_to_source=True, tangent_variances_equal_to_source=True,
                               old_features_equal_to_source=True, old_scores_equal_to_source=old_score_equal,
                               new_moments_finite=True, new_variances_nonnegative=True,
                               elapsed_seconds=time.monotonic()-began))
            pd.DataFrame(checks).to_csv(out/"checks.csv", index=False)
            pd.DataFrame(floor_rows).to_csv(out/"floors.csv", index=False)
            return payload

        pilot_data = replay("pilot")
        pilots = pilot_data["features"]
        for m, method in enumerate(METHODS):
            center, spread = iqr_parameters(pilots[:, m], f"{country} {method}")
            for j, feature in enumerate(FEATURES):
                scale_rows.append(dict(country=country, method=method, feature=feature, median=float(center[j]), IQR=float(spread[j])))
        pd.DataFrame(scale_rows).to_csv(out/"pilot_scales.csv", index=False)

        reference_data = replay("reference", pilots)
        reference_flat = reference_data["scores"]
        reference = reference_flat.reshape(groups, references, 2, 2)
        with np.load(source_dir/f"{country}_ranks.npz") as saved:
            source_ranks = saved["ranks"]
        country_ranks = []
        for law_index, law in enumerate(targets):
            data = replay(law, pilots)
            target_scores = data["scores"].reshape(groups, targets_per_group, 2, 2)
            ranks = rank_scores(reference, target_scores)
            np.testing.assert_array_equal(ranks[:, :, 0], source_ranks[law_index, :, :, 0])
            checks[-1]["old_ranks_equal_to_source"] = True
            country_ranks.append(ranks)
            decisions = ranks <= source_settings["nominal_level"]
            group_rates = decisions.mean(axis=1)
            for m, method in enumerate(METHODS):
                for j, statistic in enumerate(STATISTICS):
                    rows.append(dict(country=country, target=law, method=method, statistic=statistic,
                                     reference_groups=groups, targets=groups*targets_per_group,
                                     rejections=int(decisions[:, :, m, j].sum()),
                                     **old.group_interval(group_rates[:, m, j], probability=True)))
                    for group, rate in enumerate(group_rates[:, m, j]):
                        group_rows.append(dict(country=country, target=law, method=method, statistic=statistic, group=group, rate=float(rate)))
            for j, statistic in enumerate(STATISTICS):
                interval = old.group_interval(group_rates[:, 1, j]-group_rates[:, 0, j])
                paired.append(dict(country=country, target=law, statistic=statistic, first_method=METHODS[1], second_method=METHODS[0],
                                   difference=interval.pop("rate"), **interval))
            for name, values in (("rates", rows), ("paired", paired), ("group_rates", group_rows), ("checks", checks)):
                pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
        all_ranks = np.stack(country_ranks, axis=0)
        np.testing.assert_array_equal(all_ranks[:, :, :, 0], source_ranks[:, :, :, 0])
        np.savez_compressed(out/f"{country}_ranks.npz", ranks=all_ranks)

        observed = replay("observed", pilots)
        for m, method in enumerate(METHODS):
            for j, statistic in enumerate(STATISTICS):
                value = float(observed["scores"][0, m, j])
                observed_rows.append(dict(country=country, method=method, statistic=statistic, score=value,
                                          pooled_reference_paths=len(reference_flat),
                                          retrospective_reference_rank=float((1+np.sum(reference_flat[:, m, j] >= value))/(len(reference_flat)+1.))))
        pd.DataFrame(observed_rows).to_csv(out/"observed_comparison.csv", index=False)
        print(f"{country}: second-bank replay complete in {time.monotonic()-began_country:.1f}s; old features, scores and ranks unchanged.", flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=HERE/"results/conditional_moment_power_20261010")
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/conditional_moment_bank_check_20261010")
    parser.add_argument("--inner-draws", type=int, default=256)
    parser.add_argument("--bank-seed", type=int, default=2026101005)
    parser.add_argument("--allow-source-bank-for-check", action="store_true",
                        help="Permit a same-seed replay only as an explicitly labelled implementation check.")
    main(parser.parse_args())

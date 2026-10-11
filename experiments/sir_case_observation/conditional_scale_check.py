r"""Check conditional report moments at five fixed saved-path histories.

Run from the repository root with the existing environment:
    .\.venv\Scripts\python.exe -B experiments/sir_case_observation/conditional_scale_check.py

Defaults: 32768 single-week latent draws per point, batch 128, seed 2026101002.
For a short reconstruction/output check use --draws 256 and a separate --out-dir.
The three selected unusual histories and two ordinary controls are fixed below.
No model is refitted, no manuscript is changed, and no full path is resimulated.

Outputs: settings.json, points.csv, reconstruction_checks.csv, summary.csv,
energy_decomposition.csv, block_summaries.csv, cumulative_summaries.csv and one
NPZ per point containing the reconstructed history, latent draws and NB reports.
The saved report being compared is a simulated application-pilot report, not an
actual held-out observation. Tail probabilities are conditional descriptions at
selected histories, not global test p-values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import nbinom


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POINTS = (
    ("CZE_zero", "CZE", 4702, "2021-02-28", "selected_zero_input_flow"),
    ("CZE_nonfloor", "CZE", 264, "2021-01-31", "selected_large_energy_without_floor"),
    ("GRC_zero", "GRC", 2796, "2021-01-31", "selected_zero_input_flow"),
    ("CZE_control", "CZE", 2250, "2021-01-31", "ordinary_pilot_energy_control"),
    ("GRC_control", "GRC", 3454, "2021-01-31", "ordinary_pilot_energy_control"),
)


def summarize_draws(latent, reports, amplitude, phi, center, saved_report):
    """Plug-in empirical-mixture moments; population variances use ddof=0."""
    u = amplitude*latent
    w = u+phi*u*u
    mean = float(u.mean())
    report_noise = float(w.mean())
    latent_mean_variance = float(u.var(ddof=0))
    variance = report_noise+latent_mean_variance
    center_squared = (mean-center)**2
    second_about_center = float(np.mean(w+(u-center)**2))
    if not np.isclose(second_about_center, variance+center_squared, rtol=1e-12, atol=1e-10):
        raise AssertionError("Conditional second-moment decomposition failed.")
    survival = nbinom.sf(saved_report-1, 1/phi, 1/(1+phi*u))
    return dict(
        draws=len(latent), latent_mean=float(latent.mean()), latent_variance=float(latent.var(ddof=0)),
        latent_zero_fraction=float(np.mean(latent == 0)), latent_q50=float(np.quantile(latent, .5)),
        latent_q95=float(np.quantile(latent, .95)), latent_q99=float(np.quantile(latent, .99)),
        latent_q999=float(np.quantile(latent, .999)), latent_max=float(latent.max()),
        report_mean_from_latent=mean, report_variance_from_latent=variance,
        mean_conditional_report_variance=report_noise, variance_conditional_report_mean=latent_mean_variance,
        report_mean_bias_from_zero_input=mean-center, center_squared_contribution=center_squared,
        second_moment_about_zero_input=second_about_center,
        report_draw_mean=float(reports.mean()), report_draw_variance=float(reports.var(ddof=0)),
        report_draw_second_about_zero_input=float(np.mean((reports-center)**2)),
        report_draw_zero_fraction=float(np.mean(reports == 0)),
        report_draw_q99=float(np.quantile(reports, .99)), report_draw_max=int(reports.max()),
        selected_report_tail_probability=float(survival.mean()),
        selected_report_tail_draw_exceedances=int(np.sum(reports >= saved_report)),
        selected_report_tail_probability_from_reports=float(np.mean(reports >= saved_report)))


def histories_before_reports(initial_history, initial_raw, initial_report, counts,
                             report_index, population, location, scale, advance):
    history = initial_history[None].copy()
    raw_state = initial_raw[None].copy()
    previous = np.array([initial_report])
    histories = []
    for j in range(report_index+1):
        histories.append(history[0].copy())
        if j < report_index:
            generated = np.array([counts[j]])
            history, raw_state, _ = advance(history, raw_state, previous, generated, population, location, scale)
            previous = generated
    return histories


def main(args):
    from neural_report_paths import joint, jax, jnp, eqx, advance, standardized, features

    if args.draws < 32 or args.batch < 1:
        raise ValueError("Use at least 32 draws and a positive batch size.")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out/"settings.json").exists() or any(out.glob("*.npz")):
        raise FileExistsError(f"Existing results in {out}; choose a new --out-dir.")
    report_fit = json.loads((HERE/"results/neural_report_noise_4096/fits.json").read_text())["observation_fit_before_first_window"]
    amplitude, phi = report_fit["amplitude"], report_fit["phi"]
    settings = dict(
        seed=args.seed, draws_per_point=args.draws, batch=args.batch, countries=["CZE", "GRC"],
        report_amplitude=amplitude, report_phi=phi, model=str(joint.MODEL.relative_to(ROOT)),
        points=[dict(point_id=k, country=c, global_path_index=i, report_date=d, role=r) for k, c, i, d, r in POINTS],
        path_indices="Zero-based indices in the original 5000-path neural_report_paths NB_early_observation_fit file. All selected indices are even, hence belong to its original feature pilot.",
        controls="Fixed before new draws: CZE path 2250 and GRC path 3454, both at 2021-01-31. Each minimises absolute distance of full-path tangent-floor-1 mean energy from the original 2500-path pilot median (allowing a median-pair tie). Their paths use no variance floor. These two selected histories do not represent all ordinary histories.",
        reconstruction="Start from the original recorded anchor and retain the original initial raw accumulators. Feed only preceding saved simulated reports through the original advance helper. Compare every reconstructed prefix centre and tangent variance with the saved application arrays.",
        sampling="At each fixed report-before history, independently repeat the original seven-day neural forecast. Draw NB reports conditional on these latent intensities with fixed amplitude and dispersion. Separate deterministic country/point seeds are used for latent and report draws.",
        moments="For each latent draw set u=a*L, w=u+phi*u^2. The empirical-mixture report mean is mean(u) and variance is mean(w)+var(u,ddof=0). Its second moment about the original centre m0 equals variance+(mean(u)-m0)^2 and also mean(w+(u-m0)^2). These are Monte Carlo plug-in estimates, not claimed unbiased estimates.",
        tails="Average scipy.stats.nbinom.sf(saved_report-1,1/phi,1/(1+phi*u)); also report the fraction and count of the paired NB draws at or above that saved report. For saved_report=0 both tail estimates equal one.",
        precision="Retain all latent and report draws and max(2,min(32,N//128)) consecutive block summaries (32 blocks of 1024 at the default N), plus summaries from the first N//2 and all N draws. MC standard errors for mean, analytic tail probability and the second moment about m0 use the block means. Report the largest draw and block shares of the analytic second-moment sum. These expose finite-draw variation and tail sensitivity; they do not prove that rarer events were resolved.",
        scope="Post hoc conditional approximation check at three selected unusual simulated histories and two fixed controls, conditional on the network and report fit. Not repeated-fit calibration, a new validation sample, or a proposal to change the main diagnostic.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")

    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv",
                      usecols=list(dict.fromkeys(joint.holdout.RAW_COLUMNS+["new_cases"])), parse_dates=["date"])
    cfg, first_data = joint.make_data(raw, "CZE")
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    network = joint.native._load_common_original9_model(cfg, first_data)
    jax.config.update("jax_enable_x64", True)
    context = joint.native._make_context(network, first_data, cfg)
    lookback, substeps = context["raw_lookback"], context["n_substeps"]
    location, scale = np.asarray(first_data.norm_mean), np.asarray(first_data.norm_std)+1e-8
    weekday = jnp.asarray(6, dtype=jnp.int32)

    def flux(history, noise, population):
        future, clips = context["simulate_one"](history, noise, weekday)
        intensity = population*jnp.maximum((history[-1, 0]-future[-1, 0])*network.norm_std[0], 0.)
        return intensity, clips

    @eqx.filter_jit
    def zero_moments(history, population):
        zero = jnp.zeros((7, substeps))
        (center, clips), derivative = jax.value_and_grad(flux, argnums=1, has_aux=True)(history, zero, population)
        return center, jnp.sum(derivative**2), clips

    @eqx.filter_jit
    def ensemble(history, noise, population):
        return jax.vmap(lambda innovations: flux(history, innovations, population))(noise)

    predictions = pd.read_csv(HERE/"results/neural_weekly_forecast/predictions.csv", parse_dates=["report_date", "anchor"])
    countries = {}
    for country in ("CZE", "GRC"):
        _, data = (cfg, first_data) if country == "CZE" else joint.make_data(raw, country)
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        population = float(source.population.dropna().iloc[0])
        predicted = predictions[predictions.country.eq(country)].sort_values("report_date")
        anchor = predicted.anchor.iloc[0]
        position = data.val_features_df.index.get_loc(anchor)
        initial_history = data.val_features_df.iloc[position-lookback+1:position+1].to_numpy()
        decoded = initial_history[-1]*scale+location
        initial_raw = np.array([decoded[0], np.exp(decoded[1])])
        with np.load(HERE/f"results/neural_report_paths/{country}_NB_early_observation_fit.npz") as saved:
            application = {name: saved[name].copy() for name in saved.files}
        z, floored = standardized(application["reference_counts"], application["reference_latent_centers"],
                                  application["reference_tangent_variances"], amplitude, phi, "tangent", 1.)
        energy = features(z)["energy_mean"]
        countries[country] = dict(population=population, initial_history=initial_history, initial_raw=initial_raw,
                                  initial_report=float(source.at[anchor, "new_cases"]), application=application,
                                  energy=energy, pilot_median=float(np.median(energy[::2])), floored=floored)

    point_rows, checks, rows, energy_rows, blocks, cumulative = [], [], [], [], [], []
    for point_id, country, path_index, report_date, role in POINTS:
        began = time.monotonic()
        item = countries[country]
        application, population = item["application"], item["population"]
        report_index = int(np.flatnonzero(application["report_dates"] == report_date)[0])
        if role == "ordinary_pilot_energy_control":
            distance = abs(item["energy"][path_index]-item["pilot_median"])
            smallest = np.min(abs(item["energy"][::2]-item["pilot_median"]))
            if not np.isclose(distance, smallest, rtol=0, atol=1e-12) or np.any(item["floored"][path_index]):
                raise AssertionError(f"{point_id}: the fixed ordinary control no longer meets its stated selection rule.")
        if role == "selected_large_energy_without_floor" and np.any(item["floored"][path_index]):
            raise AssertionError(f"{point_id}: the specified no-floor path uses the primary variance floor.")
        histories = histories_before_reports(item["initial_history"], item["initial_raw"], item["initial_report"],
                                             application["reference_counts"][path_index], report_index,
                                             population, location, scale, advance)
        for j, history in enumerate(histories):
            center, tangent, clips = [float(x) for x in zero_moments(jnp.asarray(history), jnp.asarray(population))]
            saved_center = float(application["reference_latent_centers"][path_index, j])
            saved_tangent = float(application["reference_tangent_variances"][path_index, j])
            center_error, tangent_error = abs(center-saved_center), abs(tangent-saved_tangent)
            checks.append(dict(point_id=point_id, country=country, global_path_index=path_index, report_index=j,
                               report_date=str(application["report_dates"][j]),
                               saved_latent_center=saved_center, reconstructed_latent_center=center,
                               center_absolute_error=center_error, center_relative_error=center_error/max(abs(saved_center), 1.),
                               saved_tangent_variance=saved_tangent, reconstructed_tangent_variance=tangent,
                               tangent_absolute_error=tangent_error, tangent_relative_error=tangent_error/max(abs(saved_tangent), 1.)))
            if max(center_error/max(abs(saved_center), 1.), tangent_error/max(abs(saved_tangent), 1.)) > 1e-8:
                raise AssertionError(f"{point_id}: reconstructed history changed a saved centre or tangent variance at report {j}.")
        history = histories[-1]
        m0 = amplitude*center
        d_report = m0+phi*m0*m0
        d_prop = d_report+(1+phi)*amplitude*amplitude*tangent
        saved_report = int(application["reference_counts"][path_index, report_index])
        latent_seed = joint.native._country_seed(args.seed, country, point_id+"-latent")
        report_seed = joint.native._country_seed(args.seed, country, point_id+"-reports")
        latent_rng, report_rng = np.random.default_rng(latent_seed), np.random.default_rng(report_seed)
        point = dict(point_id=point_id, country=country, global_path_index=path_index, pilot_path_index=path_index//2,
                     report_index=report_index, report_date=report_date, role=role, selected_simulated_report=saved_report,
                     full_path_energy_tangent_floor_1=float(item["energy"][path_index]),
                     pilot_energy_median=item["pilot_median"],
                     selected_report_uses_floor_1=bool(d_prop < 1.), path_uses_floor_1=bool(item["floored"][path_index].any()),
                     zero_input_latent_center=center, tangent_latent_variance=tangent,
                     zero_input_report_center=m0, report_only_variance=d_report, propagated_variance=d_prop,
                     zero_input_forecast_clipped=bool(clips > 0), latent_seed=latent_seed, report_seed=report_seed)
        point_rows.append(point)
        pd.DataFrame(point_rows).to_csv(out/"points.csv", index=False)
        pd.DataFrame(checks).to_csv(out/"reconstruction_checks.csv", index=False)

        latent, reports = np.empty(args.draws), np.empty(args.draws, dtype=np.int64)
        clipped_latent = 0
        for start in range(0, args.draws, args.batch):
            n = min(args.batch, args.draws-start)
            noise = jnp.asarray(latent_rng.standard_normal((args.batch, 7, substeps)))
            rate, simulated_clips = ensemble(jnp.asarray(history), noise, jnp.asarray(population))
            rate = np.asarray(rate)[:n]
            latent[start:start+n] = rate
            reports[start:start+n] = report_rng.negative_binomial(1/phi, 1/(1+phi*amplitude*rate))
            clipped_latent += int(np.sum(np.asarray(simulated_clips)[:n] > 0))
            if (start+n) % 8192 == 0 or start+n == args.draws:
                print(f"{point_id}: {start+n}/{args.draws} conditional draws, {time.monotonic()-began:.1f}s", flush=True)
        np.savez_compressed(out/f"{point_id}.npz", history=history, latent=latent, reports=reports,
                            previous_saved_reports=application["reference_counts"][path_index, :report_index])
        summary = summarize_draws(latent, reports, amplitude, phi, m0, saved_report)
        point_blocks, block_second_sums = [], []
        for block, indices in enumerate(np.array_split(np.arange(args.draws), max(2, min(32, args.draws//128)))):
            part = dict(point_id=point_id, block=block,
                        **summarize_draws(latent[indices], reports[indices], amplitude, phi, m0, saved_report))
            point_blocks.append(part)
            block_second_sums.append(part["draws"]*part["second_moment_about_zero_input"])
        blocks.extend(point_blocks)
        for key in ("report_mean_from_latent", "selected_report_tail_probability", "second_moment_about_zero_input"):
            means = np.array([part[key] for part in point_blocks])
            summary[key+"_mcse"] = float(means.std(ddof=1)/np.sqrt(len(means)))
        u = amplitude*latent
        h = u+phi*u*u+(u-m0)**2
        summary["largest_draw_second_moment_share"] = float(h.max()/h.sum()) if h.sum() > 0 else 0.
        summary["largest_block_second_moment_share"] = float(max(block_second_sums)/sum(block_second_sums)) if sum(block_second_sums) > 0 else 0.
        summary["precision_blocks"] = len(point_blocks)
        rows.append(dict(**point, **summary, latent_forecasts_with_clipping=clipped_latent,
                         elapsed_seconds=time.monotonic()-began))
        for floor in (1., 100.):
            denominator = max(d_prop, floor)
            energy_rows.append(dict(point_id=point_id, variance_floor=floor, denominator=denominator,
                                    variance_contribution=summary["report_variance_from_latent"]/denominator,
                                    center_contribution=summary["center_squared_contribution"]/denominator,
                                    expected_energy_from_latent=summary["second_moment_about_zero_input"]/denominator,
                                    expected_energy_from_latent_mcse=summary["second_moment_about_zero_input_mcse"]/denominator,
                                    expected_energy_from_report_draws=summary["report_draw_second_about_zero_input"]/denominator,
                                    saved_report_energy=(saved_report-m0)**2/denominator))
        for end in (args.draws//2, args.draws):
            cumulative.append(dict(point_id=point_id,
                                   **summarize_draws(latent[:end], reports[:end], amplitude, phi, m0, saved_report)))
        for name, values in (("summary", rows), ("energy_decomposition", energy_rows),
                             ("block_summaries", blocks), ("cumulative_summaries", cumulative)):
            pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
        print(f"{point_id}: m0={m0:.6g}, propagated variance={d_prop:.6g}, "
              f"mixture mean={summary['report_mean_from_latent']:.6g}, mixture variance={summary['report_variance_from_latent']:.6g}", flush=True)
    print(pd.DataFrame(rows)[["point_id", "draws", "zero_input_report_center", "propagated_variance",
                             "report_mean_from_latent", "report_variance_from_latent",
                             "latent_zero_fraction", "selected_report_tail_probability"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026101002)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/conditional_scale_check_20261010")
    main(parser.parse_args())

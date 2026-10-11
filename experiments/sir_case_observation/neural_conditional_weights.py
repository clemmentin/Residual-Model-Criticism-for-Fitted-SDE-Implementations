"""Weight six independent next-report forecasts at the original initial histories.

Use only the first report of each of the six existing windows, so no future
observed history is frozen within a synthetic trajectory. These are six
independent conditional forecast trials, not six nine-week epidemic paths.
The latent intensity laws are represented by fixed Monte Carlo banks; target
and reference draws use the same empirical null mixture independently.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"experiments/sir_joint_residuals"))
import run as joint
import jax
import jax.numpy as jnp
import equinox as eqx
from neural_sde import _Z_LOG_I_MIN
from propagated_reports import wilson_interval, paired_rejection_interval

DISPERSIONS = (0., .096, .164)
METHODS = ("common_count_scale", "report_variance_at_mean", "full_report_variance", "tangent_report_variance")
TARGETS = ("null", "SIR_sigma_times_1.25", "SIR_beta_plus_0.005", "common_report_variance_times_1.5625")


class TargetModel(eqx.Module):
    base: object
    beta_increment: jax.Array
    sigma_multiplier: jax.Array

    def _calculate_drift(self, y, controls, country_idx=None):
        original = self.base._calculate_drift(y, controls, country_idx=country_idx)
        physical = self.base.norm_dewhiten_matrix@y+self.base.norm_mean
        s = jnp.clip(physical[0], 1e-6, 1-1e-6)
        i = jnp.exp(jnp.clip(physical[1], _Z_LOG_I_MIN, 0.))
        sigma = self.base._scalar_sigma(y, controls, country_idx=country_idx)
        delta = jnp.array([-self.beta_increment*s*i,
                          self.beta_increment*s-.5*(self.sigma_multiplier**2-1)*sigma**2])
        return original+self.base.norm_whiten_matrix@delta

    def _calculate_diffusion(self, y, controls, country_idx=None):
        return self.sigma_multiplier*self.base._calculate_diffusion(y, controls, country_idx=country_idx)


def make_banks(args, out):
    columns = list(dict.fromkeys(joint.holdout.RAW_COLUMNS+["new_cases"]))
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=columns, parse_dates=["date"])
    countries = list(joint.WINDOWS)
    cfg, first_data = joint.make_data(raw, countries[0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    network = joint.native._load_common_original9_model(cfg, first_data)
    jax.config.update("jax_enable_x64", True)
    native_context = joint.native._make_context(network, first_data, cfg)
    lookback, substeps = native_context["raw_lookback"], native_context["n_substeps"]
    weekday = jnp.asarray(6, dtype=jnp.int32)

    @eqx.filter_jit
    def ensemble(history, noise, population, beta_increment, sigma_multiplier):
        target = TargetModel(network, beta_increment, sigma_multiplier)
        context = joint.native._make_context(target, first_data, cfg)
        def one(inputs):
            future, clips = context["simulate_one"](history, inputs, weekday)
            loss = (history[-1, 0]-future[-1, 0])*network.norm_std[0]
            return population*jnp.maximum(loss, 0.), clips
        return jax.vmap(one)(noise)

    prior = pd.read_csv(HERE/"results/neural_weekly_forecast/predictions.csv", parse_dates=["report_date", "anchor"])
    banks = np.empty((len(countries), 3, args.intensity_paths))
    rows = []
    for c, country in enumerate(countries):
        began = time.monotonic()
        _, data = (cfg, first_data) if c == 0 else joint.make_data(raw, country)
        frame = data.val_features_df
        source = raw[raw.iso_code.eq(country)].sort_values("date").set_index("date")
        population = float(source.population.dropna().iloc[0])
        first = prior[prior.country.eq(country)].sort_values("report_date").iloc[0]
        position = frame.index.get_loc(first.anchor)
        history = jnp.asarray(frame.iloc[position-lookback+1:position+1].to_numpy())
        zero, _ = ensemble(history, jnp.zeros((args.batch, 7, substeps)), population, jnp.asarray(0.), jnp.asarray(1.))
        zero_error = abs(float(zero[0])-first.zero_noise_intensity)/max(first.zero_noise_intensity, 1.)
        if zero_error > 1e-10:
            raise AssertionError("The zero-change wrapper altered the original neural forecast.")
        rng = np.random.default_rng(joint.native._country_seed(args.seed, country, "conditional-weight-bank"))
        clipping = np.zeros(3, dtype=np.int64)
        for start in range(0, args.intensity_paths, args.batch):
            n = min(args.batch, args.intensity_paths-start)
            noise = jnp.asarray(rng.standard_normal((args.batch, 7, substeps)))
            for k, (increment, multiplier) in enumerate(((0., 1.), (0., 1.25), (.005, 1.))):
                rates, clips = ensemble(history, noise, population, jnp.asarray(increment), jnp.asarray(multiplier))
                banks[c, k, start:start+n] = np.asarray(rates)[:n]
                clipping[k] += int(np.sum(np.asarray(clips)[:n] > 0))
        mean, variance = banks[c, 0].mean(), banks[c, 0].var()
        half_variances = [part.var() for part in np.array_split(banks[c, 0], 2)]
        rows.append(dict(country=country, anchor=str(first.anchor.date()), report_date=str(first.report_date.date()),
                         population=population, zero_noise_intensity=float(zero[0]),
                         tangent_latent_variance=float(first.tangent_latent_variance),
                         null_mean=float(mean), null_variance=float(variance),
                         sigma_increase_mean=float(banks[c, 1].mean()), sigma_increase_variance=float(banks[c, 1].var()),
                         beta_increase_mean=float(banks[c, 2].mean()), beta_increase_variance=float(banks[c, 2].var()),
                         half_1_to_full_variance=float(half_variances[0]/variance),
                         half_2_to_full_variance=float(half_variances[1]/variance), zero_change_relative_error=zero_error,
                         null_clipped_paths=int(clipping[0]), sigma_clipped_paths=int(clipping[1]), beta_clipped_paths=int(clipping[2])))
        print(f"{country}: conditional banks completed in {time.monotonic()-began:.1f}s", flush=True)
    specification = pd.DataFrame(rows)
    specification.to_csv(out/"conditional_laws.csv", index=False)
    np.savez_compressed(out/"intensity_banks.npz", intensities=banks)
    return specification, banks, float(network.sigma)


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    specification, banks, sigma = make_banks(args, out)
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references,
                    intensity_paths=args.intensity_paths, batch=args.batch, comparison_batch=args.comparison_batch,
                    countries=list(specification.country), report_dispersion=DISPERSIONS,
                    methods=METHODS, targets=TARGETS, fitted_sigma=sigma,
                    contexts="The previous-Sunday history for the first report in each original target window, with six independent future Gaussian/reporting drivers. There is only one future report per country in this experiment.",
                    fitted_objects="Freeze the original neural checkpoint. Report amplitude is one and phi is treated as known; .096 and .164 are the same fixed observation-noise levels as the two-substep sensitivity experiment.",
                    generation="Use the fixed empirical latent intensity banks of the stated intensity_paths size for each context and SIR parameter scenario, then draw conditionally independent Poisson or NB counts. Reference and null-target counts use independent draws from the identical empirical mixture.",
                    approximation="Exact Monte Carlo rank comparisons conditional on the stored empirical intensity banks. These approximate the continuous SIR intensity distributions; the reported binomial intervals do not include this outer approximation or neural fitting uncertainty.",
                    centering="All scores use the original zero-Gaussian-noise latent intensity followed by the reporting mean, fixed across target alternatives.",
                    covariance="For each empirical null intensity bank compute mu=mean(L), v=mean((L-mu)^2) with denominator M, the exact variance of that finite bank. Simple scale mu+phi*mu^2; full scale mu+phi*mu^2+(1+phi)*v; tangent replaces v by the continuous neural forecast derivative variance.",
                    common_scale_alternative="Keep the null latent bank and mean. In each context set report phi_j=(1.5625*V_null-mu-v)/(mu^2+v), so its full count variance is exactly 1.5625*V_null. This is a constructed common-variance alternative, not a change in neural sigma or a general epidemiological claim.",
                    sigma_alternative="Multiply the latent neural sigma by 1.25, including the corresponding Ito drift correction. Keep reporting phi fixed.",
                    beta_alternative="Add .005 per day to the nonnegative neural infection rate in both S and log-I drift, with no change to removal or reporting parameters.",
                    scope="A controlled comparison near six actual initial histories. No future observed histories are frozen within a synthetic trajectory, no repeated neural fitting is performed, and these are not estimated powers on real data.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    means = banks[:, 0].mean(axis=1)
    variances = banks[:, 0].var(axis=1)
    centers = specification.zero_noise_intensity.to_numpy()
    tangent = specification.tangent_latent_variance.to_numpy()
    rows, paired, profile = [], [], []
    ranks = np.empty((args.repetitions, len(DISPERSIONS), len(TARGETS), len(METHODS)), dtype=np.float32)
    for d, phi in enumerate(DISPERSIONS):
        simple = means+phi*means**2
        full = simple+(1+phi)*variances
        tangent_full = simple+(1+phi)*tangent
        scales = np.stack([np.full(len(means), full.mean()), simple, full, tangent_full])
        alternative_phi = (1.5625*full-means-variances)/(means**2+variances)
        if np.any(alternative_phi < 0) or not np.allclose(means+variances+alternative_phi*(means**2+variances), 1.5625*full):
            raise AssertionError("Constructed common-variance alternative has incorrect count moments.")
        for c, country in enumerate(specification.country):
            profile.append(dict(phi=phi, country=country, simple_variance=float(simple[c]), full_variance=float(full[c]),
                                tangent_variance=float(tangent_full[c]), full_to_simple=float(full[c]/simple[c]),
                                common_variance_alternative_report_phi=float(alternative_phi[c])))
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, d, 19]))

        def draw(shape, target):
            law = 1 if target == "SIR_sigma_times_1.25" else 2 if target == "SIR_beta_plus_0.005" else 0
            indices = rng.integers(args.intensity_paths, size=(*shape, len(means)))
            intensity = banks[np.arange(len(means)), law, indices]
            noise_phi = alternative_phi if target == "common_report_variance_times_1.5625" else phi
            if np.all(np.asarray(noise_phi) == 0):
                return rng.poisson(intensity)
            return rng.negative_binomial(1/noise_phi, 1/(1+noise_phi*intensity))

        def score(counts):
            squared = (counts-centers)**2
            return np.einsum("...c,mc->...m", squared, 1/scales)/len(means)

        for start in range(0, args.repetitions, args.comparison_batch):
            n = min(args.comparison_batch, args.repetitions-start)
            reference = score(draw((n, args.references), "null"))
            for a, target in enumerate(TARGETS):
                target_score = score(draw((n,), target))
                ranks[start:start+n, d, a] = (1+np.sum(reference >= target_score[:, None], axis=1))/(args.references+1.)
        decisions = ranks[:, d] <= .05
        for a, target in enumerate(TARGETS):
            for m, method in enumerate(METHODS):
                count = int(decisions[:, a, m].sum())
                low, high = wilson_interval(count, args.repetitions)
                rows.append(dict(phi=phi, target=target, method=method, rejections=count,
                                 repetitions=args.repetitions, rate=count/args.repetitions, ci_low=low, ci_high=high))
            for first, second in ((2, 0), (2, 1), (3, 1), (3, 2)):
                interval = paired_rejection_interval(decisions[:, a, first], decisions[:, a, second])
                paired.append(dict(phi=phi, target=target, first_method=METHODS[first], second_method=METHODS[second], **interval))
        print(f"Report phi={phi}: weight comparison completed", flush=True)
    pd.DataFrame(rows).to_csv(out/"comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv", index=False)
    pd.DataFrame(profile).to_csv(out/"scale_profiles.csv", index=False)
    np.savez_compressed(out/"replicates.npz", ranks=ranks)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intensity-paths", type=int, default=32768)
    parser.add_argument("--repetitions", type=int, default=10000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--comparison-batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100835)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/neural_conditional_weights")
    main(parser.parse_args())

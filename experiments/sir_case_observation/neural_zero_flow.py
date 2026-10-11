"""Explain the training report that makes mixture integration sensitive.

The Netherlands 2023-11-05 report was selected after the integration audit.
This is an implementation/approximation check, not a new holdout analysis.
"""
from pathlib import Path
import json
import sys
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
from audit_data import TRAIN


def main():
    out = HERE/"results/neural_zero_flow"
    out.mkdir(parents=True, exist_ok=True)
    origin = HERE/"results/neural_report_noise_4096"
    training = pd.read_csv(origin/"training_forecasts.csv")
    selected = training.index[training.country.eq("NLD")&training.date.eq("2023-11-05")][0]
    with np.load(origin/"training_intensities.npz") as saved:
        rates = saved["intensity"][selected]
    columns = list(dict.fromkeys(joint.holdout.RAW_COLUMNS+["new_cases"]))
    raw = pd.read_csv(ROOT/"cache/owid_covid_data.csv", usecols=columns, parse_dates=["date"])
    cfg, first = joint.make_data(raw, TRAIN[0])
    joint.native.COMMON_MODEL_PATH = joint.MODEL
    jax.config.update("jax_enable_x64", False)
    model = joint.native._load_common_original9_model(cfg, first)
    jax.config.update("jax_enable_x64", True)
    context = joint.native._make_context(model, first, cfg)
    _, data = joint.make_data(raw, "NLD")
    source = raw[raw.iso_code.eq("NLD")].sort_values("date").set_index("date")
    population = float(source.population.dropna().iloc[0])
    anchor = pd.Timestamp("2023-10-29")
    position = data.val_features_df.index.get_loc(anchor)
    history = jnp.asarray(data.val_features_df.iloc[position-context["raw_lookback"]+1:position+1].to_numpy())
    weekday = jnp.asarray(6, dtype=jnp.int32)

    def intensity(noise):
        future, _ = context["simulate_one"](history, noise, weekday)
        return population*jnp.maximum((history[-1, 0]-future[-1, 0])*model.norm_std[0], 0.)

    one = eqx.filter_jit(intensity)
    many = eqx.filter_jit(jax.vmap(intensity))
    zero = jnp.zeros((7, context["n_substeps"]))
    center = float(one(zero))
    derivative = np.asarray(eqx.filter_jit(jax.grad(intensity))(zero))
    rng = np.random.default_rng(joint.native._country_seed(2026100829, "NLD", "2023-11-05"))
    noise = rng.standard_normal((len(rates), 7, context["n_substeps"]))
    maximum_index = int(np.argmax(rates))
    maximum_path = noise[maximum_index]
    replay = float(one(jnp.asarray(maximum_path)))
    if abs(replay-rates[maximum_index]) > 1e-5:
        raise AssertionError("Selected training intensity did not replay from its stated seed.")
    multipliers = np.linspace(0., 1., 101)
    ray = np.asarray(many(jnp.asarray(multipliers[:, None, None]*maximum_path)))
    pd.DataFrame(dict(multiplier_of_selected_noise=multipliers, forecast_intensity=ray)).to_csv(out/"selected_noise_ray.csv", index=False)
    # Inspect the clipped infection-rate gate along the zero-noise path.
    future, _ = context["simulate_one"](history, zero, weekday)
    current_history = history
    gate_rows = []
    for day in range(7):
        control = context["control_vector"](current_history, jnp.asarray((6+day) % 7, dtype=jnp.int32))
        state = current_history[-1]
        raw_beta = model.beta_base+.25*jnp.tanh(model._raw_drift_params(state, control)[0])
        beta, gamma = model._get_beta_gamma(state, control, country_idx=jnp.asarray(-1))
        gate_rows.append(dict(day=day, raw_beta=float(raw_beta), clipped_beta=float(beta), gamma=float(gamma)))
        current_history = jnp.concatenate([current_history[1:], future[day:day+1]])
    pd.DataFrame(gate_rows).to_csv(out/"zero_path_infection_rate.csv", index=False)
    summary = dict(country="NLD", report_date="2023-11-05", observed_report=920,
                   previous_reports=[int(source.at[pd.Timestamp(date), "new_cases"]) for date in ("2023-10-15", "2023-10-22", "2023-10-29")],
                   zero_noise_intensity=center, tangent_latent_variance=float(np.sum(derivative**2)),
                   simulated_intensity_mean=float(rates.mean()), simulated_intensity_variance=float(rates.var(ddof=1)),
                   zero_intensity_fraction=float(np.mean(rates == 0)), maximum_simulated_intensity=float(rates.max()),
                   maximum_path_replay_absolute_error=abs(replay-rates[maximum_index]),
                   first_positive_selected_ray_multiplier=float(multipliers[np.flatnonzero(ray > 1e-8)[0]]) if np.any(ray > 1e-8) else None,
                   scope="Post-fit numerical explanation of a selected training report. The displayed ray is selected because it produced the largest intensity among 4096 draws; it is not a typical path or a probability calculation. A zero tangent in a clipped neural rate is an approximation issue, not evidence of statistical fitting-error amplification by a small covariance eigenvalue.")
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(gate_rows).to_string(index=False))


if __name__ == "__main__":
    main()

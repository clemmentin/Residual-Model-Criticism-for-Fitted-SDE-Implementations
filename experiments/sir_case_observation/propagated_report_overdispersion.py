"""Does the two-substep SIR weighting gain survive extra report dispersion?

Keep the previous SIR mechanism experiment and replace its Poisson observation
by NB(mean=L, variance=L+phi*L^2). The two nonzero phi values are rounded from
the training-only observation fits, not chosen from target power results.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import propagated_reports as model

HERE = Path(__file__).resolve().parent
DISPERSIONS = (0., .096, .164)


def main(args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(seed=args.seed, repetitions=args.repetitions, references=args.references, weeks=args.weeks,
                    batch=args.batch, report_dispersion=DISPERSIONS, methods=model.METHODS, targets=model.TARGETS,
                    center="Same conditional report mean for all methods; all generating and scoring SIR coefficients known.",
                    law="Given SIR intensity L, draw NB(mean=L, variance=L+phi*L^2), with Poisson as phi=0. Then repeat the identical smoothed-report state reconstruction and weekly reset.",
                    total_moments="If mu=E(L) and v=Var(L), total report variance is mu+phi*mu^2+(1+phi)*v.",
                    comparator="The simple report scale freezes latent intensity at its conditional mean: mu+phi*mu^2. Full weighting adds (1+phi)*v. This simple plug-in scale is not E[Var(C|L)], which would also contain phi*v.",
                    choice="Nonzero dispersions .096 and .164 are rounded from the initial observation-layer fits using original training countries. They are fixed before this power comparison and do not change with later numerical refinements of those fits.",
                    paired_intervals="Conservative 95% bounds from the difference of two 97.5% exact binomial intervals for the discordant-event probabilities. Do not report a zero-width interval when all sampled decisions coincide.",
                    scope="Known-parameter sensitivity of the earlier controlled mechanism experiment to extra observation noise. It is not the neural model, a real-data power estimate, or repeated-fit calibration.")
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf-8")
    rows, paired, moments, path_checks, variance_rows = [], [], [], [], []
    saved_ranks = []
    for d, phi in enumerate(DISPERSIONS):
        check_rng = np.random.default_rng(np.random.SeedSequence([args.seed, d, 151]))
        for state in (model.INITIAL, (.85, .03), (.25, .7)):
            mean, variance, clip = model.report_moments(np.asarray(state), report_phi=phi)
            sample, _ = model.draw_report(check_rng, np.broadcast_to(state, (200_000, 2)),
                                           model.BETA, model.SIGMA, report_phi=phi)
            moments.append(dict(phi=phi, susceptible=state[0], infected=state[1],
                                exact_mean=float(mean), exact_variance=float(variance),
                                mc_mean=float(sample.mean()), mc_variance=float(sample.var(ddof=1)),
                                mean_error_in_mc_se=float((sample.mean()-mean)/np.sqrt(variance/len(sample))),
                                variance_ratio=float(sample.var(ddof=1)/variance), clip_probability=float(clip)))
        examples = model.simulate(check_rng, (1000,), args.weeks, model.BETA, model.SIGMA, report_phi=phi, keep=True)
        simple = examples["means"]+phi*examples["means"]**2
        for j in range(args.weeks):
            ratio = examples["variances"][:, j]/simple[:, j]
            variance_rows.append(dict(phi=phi, week=j+1, median_full_to_simple_variance=float(np.median(ratio)),
                                      lower_025=float(np.quantile(ratio, .025)), upper_975=float(np.quantile(ratio, .975))))
        # The zero-dispersion control uses the exact old random stream.
        rng = np.random.default_rng(args.seed if d == 0 else np.random.SeedSequence([args.seed, d]))
        ranks = np.empty((args.repetitions, len(model.TARGETS), len(model.METHODS)), dtype=np.float32)
        clipping = np.zeros((len(model.TARGETS)+1, 3), dtype=np.int64)
        for start in range(0, args.repetitions, args.batch):
            n = min(args.batch, args.repetitions-start)
            reference = model.simulate(rng, (n, args.references), args.weeks, model.BETA, model.SIGMA, report_phi=phi)
            clipping[0] += [n*args.references, np.sum(reference["latent_clips"] > 0), np.sum(reference["observed_clips"] > 0)]
            for a, target in enumerate(model.TARGETS):
                beta = model.BETA*(1.15 if target == "infection_rate_increase" else 1.)
                sigma = model.SIGMA*(1.25 if target == "volatility_increase" else 1.)
                simulated = model.simulate(rng, (n,), args.weeks, beta, sigma, report_phi=phi)
                ranks[start:start+n, a] = (1+np.sum(reference["energy"] >= simulated["energy"][:, None], axis=1))/(args.references+1.)
                clipping[a+1] += [n, np.sum(simulated["latent_clips"] > 0), np.sum(simulated["observed_clips"] > 0)]
        if d == 0:
            original = HERE/"results/propagated_reports"
            old_settings = json.loads((original/"settings.json").read_text())
            if all(old_settings[key] == settings[key] for key in ("seed", "repetitions", "references", "weeks", "batch")):
                with np.load(original/"replicates.npz") as old:
                    if not np.array_equal(ranks, old["ranks"]):
                        raise AssertionError("Poisson control failed to preserve the original experiment.")
        decisions = ranks <= .05
        for a, target in enumerate(model.TARGETS):
            for m, method in enumerate(model.METHODS):
                count = int(decisions[:, a, m].sum())
                low, high = model.wilson_interval(count, args.repetitions)
                rows.append(dict(phi=phi, target=target, method=method, rejections=count,
                                 repetitions=args.repetitions, rate=count/args.repetitions, ci_low=low, ci_high=high))
            for m in (0, 1):
                interval = model.paired_rejection_interval(decisions[:, a, 2], decisions[:, a, m])
                paired.append(dict(phi=phi, target=target, comparator=model.METHODS[m],
                                   full_minus_comparator=interval.pop("difference"), **interval))
        for law, counts in zip(["reference", *model.TARGETS], clipping):
            path_checks.append(dict(phi=phi, law=law, paths=int(counts[0]),
                                     latent_clip_paths=int(counts[1]), reconstructed_clip_paths=int(counts[2])))
        saved_ranks.append(ranks)
        print(f"Report phi={phi}: comparison finished", flush=True)
    for name, values in (("comparison", rows), ("paired", paired), ("moment_checks", moments),
                          ("clipping", path_checks), ("variance_by_week", variance_rows)):
        pd.DataFrame(values).to_csv(out/f"{name}.csv", index=False)
    np.savez_compressed(out/"replicates.npz", ranks=np.stack(saved_ranks, axis=1))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--references", type=int, default=499)
    parser.add_argument("--weeks", type=int, default=9)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026100815)
    parser.add_argument("--out-dir", type=Path, default=HERE/"results/propagated_report_overdispersion")
    main(parser.parse_args())

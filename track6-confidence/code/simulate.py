"""Synthetic check of the primary analysis (plan.md sections 5 and 9). Reads no model output.

From ai-studies/:  ./track6-confidence/.venv/Scripts/python.exe track6-confidence/code/simulate.py
Writes results/simulation.json, and the part of notes/simulation.md below the marker line.
"""
import os

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"  # other jobs are timed on this PC

import json  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import expit, log_softmax  # noqa: E402
from scipy.stats import norm  # noqa: E402

import analyze  # noqa: E402

REPS, BATCH = 2000, 500              # simulated studies per cell
POPULATION = 200_000                 # simulated questions per scenario and latent mean
SIZES = (200, 300, 400, 600)
MEANS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
LATENT = np.arange(-1, 8) / 10       # grid of mean agreement that the target means are mixed from
DECISIONS = ("supported", "negligible", "negative", "inconclusive")
MARKER = "<!-- Everything below this line is written by code/simulate.py -->"

# spread: SD of agreement between questions. scale, scale_sd: how far stated confidence moves between options, and how much
# that varies between questions. link: correlation of log scale with agreement. E is the expected digit (0 to 9) and is
# not rounded: undefined taus come from the tie limit alone, so `near-constant` has a very small scale.
SCENARIOS = {
    "simple": dict(spread=0.0, scale=1.0, scale_sd=0.0, link=0.0),
    "mixed": dict(spread=0.3, scale=0.3, scale_sd=0.7, link=0.0),
    "wide": dict(spread=0.5, scale=0.3, scale_sd=0.7, link=0.0),
    "near-constant": dict(spread=0.3, scale=0.0029, scale_sd=0.7, link=0.0),
}
SELECTION_SCALES = (0.0095, 0.0047, 0.0029)  # about 6%, 21% and 40% undefined


def plan_tau(e, log_p):
    """tau_b between E and P with the plan's tie limits (section 4)."""
    return analyze.tau_b(e, log_p, analyze.TIE_E, analyze.TIE_P)


def questions(rng, latent, spread, scale, scale_sd, link):
    """E and natural log P, one row per question. `latent` is each question's expected agreement.

    For normal scores with correlation rho, E[tau] = 2/pi arcsin(rho), so with exact ties the mean tau is the mean of `latent`.
    """
    n = len(latent)
    t, z = latent, np.zeros(n)
    if spread:
        k = 1 / spread**2 - 1
        t = 2 * rng.beta(k * (1 + latent) / 2, k * (1 - latent) / 2) - 1
        z = (t - latent) / spread
    rho = np.sin(np.pi * t / 2)[:, None]
    p = rng.normal(size=(n, 4))
    x = rho * p + np.sqrt(1 - rho**2) * rng.normal(size=(n, 4))
    size = scale * np.exp(scale_sd * (link * z + np.sqrt(1 - link**2) * rng.normal(size=n)))
    return 9 * expit(size[:, None] * x), log_softmax(1.5 * p, axis=1)


class Population:
    """Distribution of tau_b over simulated questions, with mixtures that have an exactly known mean."""

    def __init__(self, rng, **settings):
        taus = []
        for m in LATENT:
            taus.append(np.round(plan_tau(*questions(rng, np.full(POPULATION, m), **settings)), 12))
        self.values = np.unique(np.concatenate(taus))  # NaN, if any, is one value at the end
        k = len(self.values)
        self.p = np.array([np.bincount(np.searchsorted(self.values, t), minlength=k) for t in taus]) / POPULATION

    def weights(self, target):
        """Share of questions from each latent mean, so that the mean of the defined taus is `target`."""
        gap = self.p @ np.where(np.isnan(self.values), 0, self.values - target)
        j = np.flatnonzero((gap[:-1] <= 0) & (gap[1:] > 0))[0]
        w = np.zeros(len(LATENT))
        w[j + 1] = gap[j] / (gap[j] - gap[j + 1])
        w[j] = 1 - w[j + 1]
        return w

    def moments(self, target):
        """Mean and SD of the defined taus, and the undefined share."""
        p, ok = self.weights(target) @ self.p, ~np.isnan(self.values)
        v, q = self.values[ok], p[ok] / p[ok].sum()
        return q @ v, np.sqrt(q @ v**2 - (q @ v) ** 2), 1 - p[ok].sum()


def intervals(x):
    """analyze.boot for many studies at once (one per column): estimate, lower and upper ends."""
    w = analyze.resamples(len(x), analyze.DRAWS).astype(np.float32)
    tail = (1 - analyze.PRIMARY_CONF) / 2
    out = []
    for start in range(0, x.shape[1], BATCH):
        part = x[:, start:start + BATCH].astype(np.float32)
        lo, hi = np.quantile(analyze.mean(part, w).T.copy(), [tail, 1 - tail], axis=1)
        out.append([analyze.mean(part, np.ones((1, len(x)), np.float32))[0], lo, hi])
        real = analyze.boot(x[:, start], conf=analyze.PRIMARY_CONF)
        if not np.allclose([real[k] for k in ("estimate", "lo", "hi")], [v[0] for v in out[-1]], atol=1e-5):
            raise AssertionError("the batched bootstrap differs from analyze.boot")
    return np.concatenate(out, axis=1)


def studies(rng, values, p, target, n):
    """Coverage of `target`, and decisions, over REPS simulated studies of n questions."""
    est, lo, hi = intervals(rng.choice(values, (n, REPS), p=p))
    decisions = np.array([analyze.decide(a, b) for a, b in zip(lo, hi)])
    negligible = decisions == "negligible"
    return {"n": n, "true_mean": target, "coverage": np.mean((lo <= target) & (target <= hi)),
            "interval_above_truth": np.mean(lo > target), "interval_below_truth": np.mean(hi < target),
            "half_width": np.mean(hi - lo) / 2, **{d: np.mean(decisions == d) for d in DECISIONS},
            "largest_abs_estimate_negligible": np.abs(est[negligible]).max() if negligible.any() else None,
            "smallest_abs_estimate_not_negligible": np.abs(est[~negligible]).min() if (~negligible).any() else None}


def summarise(cells):
    """Per n: pooled coverage, error rates at the margin, the mean needed for 80% power, and the reach of "negligible"."""
    out = []
    for n in SIZES:
        rows = [c for c in cells if c["n"] == n]
        margin = next(c for c in rows if c["true_mean"] == analyze.MARGIN)
        power = [c["supported"] for c in rows]
        j = next((k for k, v in enumerate(power) if v >= 0.8), None)
        needed = None
        if j:  # linear on the probit scale between the two neighbouring means
            z = norm.ppf(np.clip(power[j - 1:j + 1], 1e-6, 1 - 1e-6))
            needed = MEANS[j - 1] + (norm.ppf(0.8) - z[0]) / (z[1] - z[0]) * (MEANS[j] - MEANS[j - 1])
        inside = [c["largest_abs_estimate_negligible"] for c in rows if c["largest_abs_estimate_negligible"] is not None]
        outside = [c["smallest_abs_estimate_not_negligible"] for c in rows]
        out.append({"n": n, "coverage": np.mean([c["coverage"] for c in rows]),
                    "half_width_at_0.10": margin["half_width"], "false_supported_at_0.10": margin["supported"],
                    "false_negligible_at_0.10": margin["negligible"], "mean_for_80_power": needed,
                    "negligible_at_0": rows[0]["negligible"],
                    "always_negligible_below": min(v for v in outside if v is not None),
                    "never_negligible_above": max(inside, default=None)})
    return out


def selection(rng, stream):
    """What if a question is undefined more often when its tau is low (link > 0) or high?"""
    out = []
    for scale in SELECTION_SCALES:
        for link in (-0.5, 0.0, 0.5, 0.9):
            settings = dict(SCENARIOS["mixed"], scale=scale, link=link)
            for mean in (0.10, 0.20):
                e, log_p = questions(rng, np.full(POPULATION, mean), **settings)
                tau, no_limit = plan_tau(e, log_p), analyze.tau_b(e, log_p)
                ok = ~np.isnan(tau)
                row = {"link": link, "true_mean_all": mean, "undefined": 1 - ok.mean(), "mean_defined": tau[ok].mean(),
                       "shift": tau[ok].mean() - mean, "shift_se": tau[ok].std() / np.sqrt(ok.sum()),
                       "mean_all_exact_ties": no_limit.mean(), "mean_undefined_as_0": np.where(ok, tau, 0).mean()}
                if mean == analyze.MARGIN:
                    values, counts = np.unique(np.round(tau, 12), return_counts=True)
                    cell = studies(stream, values, counts / counts.sum(), mean, 400)
                    row |= {"supported_n400": cell["supported"], "coverage_of_all_n400": cell["coverage"]}
                out.append(row)
    return out


def rounded(node):
    if isinstance(node, dict):
        return {k: rounded(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [rounded(v) for v in node]
    return round(float(node), 4) if isinstance(node, (float, np.floating)) else node


def table(rows, columns):
    """columns: heading -> (key, format)."""
    def cell(row, key, form):
        return "-" if row.get(key) is None else format(row[key], form)
    return ["| " + " | ".join(columns) + " |", "|---" * len(columns) + "|",
            *("| " + " | ".join(cell(r, *c) for c in columns.values()) + " |" for r in rows), ""]


def report(result):
    f3, pct = ".3f", ".1%"
    named = [{"scenario": s, **row} for s, r in result["scenarios"].items() for row in r["summary"]]
    lines = ["## Table 1. Coverage and section 9 quantities", "",
             "Coverage is pooled over the 7 true means. The last two columns are the estimate below which every simulated "
             "study was negligible, and above which none was.", ""]
    lines += table(named, {
        "scenario": ("scenario", ""), "n": ("n", "d"), "coverage": ("coverage", ".2%"),
        "half-width": ("half_width_at_0.10", f3), "false supported at 0.10": ("false_supported_at_0.10", ".2%"),
        "false negligible at 0.10": ("false_negligible_at_0.10", ".2%"), "mean for 80% power": ("mean_for_80_power", f3),
        "P(negligible) at 0": ("negligible_at_0", pct), "always negligible below": ("always_negligible_below", f3),
        "never above": ("never_negligible_above", f3)})
    lines += ["## Table 2. Decision probabilities", ""]
    for s, r in result["scenarios"].items():
        lines += [f"### {s}", ""] + table(r["cells"], {
            "n": ("n", "d"), "true mean": ("true_mean", ".2f"), "coverage": ("coverage", ".2%"),
            **{d: (d, pct) for d in DECISIONS}})
    lines += ["## Table 3. Undefined questions related to tau", "",
              "`link` is the correlation between a question's agreement and the log spread of its stated confidence. The true mean "
              "is over all questions, without tie limits.", ""]
    lines += table(result["selection"], {
        "link": ("link", ".1f"), "true mean, all": ("true_mean_all", ".2f"), "undefined": ("undefined", pct),
        "mean, defined only": ("mean_defined", f3), "shift": ("shift", "+.3f"), "MC SE": ("shift_se", ".4f"),
        "mean, undefined as 0": ("mean_undefined_as_0", f3), "supported, n=400": ("supported_n400", pct),
        "coverage of true mean, n=400": ("coverage_of_all_n400", pct)})
    return "\n".join(lines)


def main():
    result = {"seed": analyze.SEED, "tie_E": analyze.TIE_E, "tie_log_P": analyze.TIE_P, "studies_per_cell": REPS, "bootstrap_draws": analyze.DRAWS,
              "population_per_latent_mean": POPULATION, "numpy": np.__version__,
              "monte_carlo_se": {"largest for a probability": 0.5 / np.sqrt(REPS),
                                 "one coverage": np.sqrt(0.05 / 3 * (1 - 0.05 / 3) / REPS),
                                 "pooled coverage": np.sqrt(0.05 / 3 * (1 - 0.05 / 3) / REPS / len(MEANS)),
                                 "error rate at the margin": np.sqrt(0.05 / 6 * (1 - 0.05 / 6) / REPS)},
              "scenarios": {}}
    for i, (name, settings) in enumerate(SCENARIOS.items()):
        rng = [np.random.default_rng([analyze.SEED, i, k]) for k in range(2)]
        population = Population(rng[0], **settings)
        cells = [studies(rng[1], population.values, population.weights(m) @ population.p, m, n) for n in SIZES for m in MEANS]
        result["scenarios"][name] = {
            "settings": settings, "population": [dict(zip(("mean", "sd", "undefined"), population.moments(m))) for m in MEANS],
            "summary": summarise(cells), "cells": cells}
        print(name, "done", flush=True)
    result["selection"] = selection(*(np.random.default_rng([analyze.SEED, 9, k]) for k in range(2)))
    result = rounded(result)

    (analyze.TRACK / "results").mkdir(exist_ok=True)
    (analyze.TRACK / "results/simulation.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    note = analyze.TRACK / "notes/simulation.md"
    note.parent.mkdir(exist_ok=True)
    text = note.read_text(encoding="utf-8").split(MARKER)[0] if note.exists() else "# Simulation of the primary analysis\n\n"
    note.write_text(f"{text}{MARKER}\n\n{report(result)}", encoding="utf-8")


if __name__ == "__main__":
    main()

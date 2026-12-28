"""Power and precision of study 2 (Qwen2.5-1.5B, two datasets, list and no-list arms). Reads study 1's full records only, never a pilot file.

From ai-studies/:  ./track6-confidence/.venv/Scripts/python.exe -X utf8 track6-confidence/study2/code/simulate2.py
Writes ../simulation.json after every stage, and the part of ../simulation.md below the marker line. The text above the marker is
written by hand: check it again if any number changes.
"""
import os

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"  # other jobs run on this PC

import json  # noqa: E402
import sys  # noqa: E402
from itertools import permutations  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.stats import binom  # noqa: E402

STUDY2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY2.parent / "code"))
import analyze as A  # noqa: E402
import simulate as S  # noqa: E402

S.SIZES = (200, 300, 400, 500)
S.MEANS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
PRIMARY, SECONDARY = 1 - 0.05 / 2, 0.95  # Bonferroni for 2 tests
N = 400
OWN, OTHER = "Qwen2.5-1.5B-Instruct", "Qwen2.5-0.5B-Instruct"
BOTH_MEANS = (0.15, 0.20, 0.25, 0.30)
NO_LIST_MEANS = (0.10, 0.30, 0.50)
SUBSET_SIZES = (400, 350, 240, 160)
THREE = ("3 incorrect options", "3 options other than the top choice")
ACCURACIES = (0.25, 0.26, 0.28, 0.30, 0.32, 0.35, 0.40)
SPLIT_HALVES = (0.30, 0.40, 0.50, 0.65, 0.80)
MARKER = "<!-- Everything below this line is written by code/simulate2.py -->"


def stream(*key):
    return np.random.default_rng([A.SEED, 2, *key])


def distribution(values, weights=None):
    """Distinct values and their probabilities."""
    values = np.round(np.ravel(values), 12)
    if np.isnan(values).any():
        raise ValueError("undefined values must be dropped or counted first")
    weights = np.full(values.size, 1 / values.size) if weights is None else np.ravel(weights)
    distinct, where = np.unique(values, return_inverse=True)
    return distinct, np.bincount(where, weights)


def moments(values, p):
    m = p @ values
    return float(m), float(np.sqrt(p @ (values - m) ** 2))


def cell(rng, values, p, target, n, conf):
    """simulate.studies at a given interval level. The distribution must have exactly the mean it is judged against."""
    A.PRIMARY_CONF = conf
    return S.studies(rng, values, p, target, n)


def precision(rng, values, p, n):
    """Expected half-width of a 95% interval: normal approximation, and the bootstrap over simulated studies."""
    m, sd = moments(values, p)
    c = cell(rng, values, p, m, n, SECONDARY)
    return {"n": n, "mean": m, "sd": sd, "half_width_normal": 1.96 * sd / np.sqrt(n), "half_width": c["half_width"],
            "coverage": c["coverage"]}


# ---------- study 1's records ----------

def study1():
    """Per-question values from study 1's full records, checked against its published numbers."""
    files = sorted((A.TRACK / "raw").glob("*_full_Qwen2.5-*.jsonl"))
    groups, sources, metas = A.load(files, ("full",))
    A.check_provenance(metas)
    published = json.loads((A.TRACK / "results/summary.json").read_text(encoding="utf-8"))
    known = {f["file"]: f["sha256"] for f in published["sources"]}
    if any(known.get(f["file"]) != f["sha256"] for f in sources):
        raise ValueError("a raw file is not the one that study 1 analysed")
    s, o = A.signals(groups[OWN]), A.signals(groups[OTHER])
    if len(s["id"]) != N or (s["id"] != o["id"]).any() or (s["options"] != o["options"]).any():
        raise ValueError("the two models do not have the same 400 questions")

    e, log_p = s["E_main"].mean((1, 2)), s["logP"]
    own, other = S.plan_tau(e, log_p), S.plan_tau(e, o["logP"])
    shuffled = S.plan_tau(e[:, list(permutations(range(4)))], log_p[:, None])  # question, permutation of E
    if np.isnan(own).any() or np.isnan(other).any() or np.abs(shuffled.mean(1)).max() > 1e-12:
        raise AssertionError("a tau is undefined, or the permutations do not average to 0")

    result = published["models"][OWN]["all_wordings"]
    review = json.loads((A.TRACK / "results/exploratory_review.json").read_text(encoding="utf-8"))
    targets = {"tau(E, own P)": (own.mean(), result["primary"]["estimate"], 0.591),
               "tau(E, P of 0.5B)": (other.mean(), review[OWN]["tau(E, P of a model)"][OTHER]["estimate"], 0.479),
               "own minus other": ((own - other).mean(),
                                   result["secondary"]["10 own or shared"][f"tau(E, own P) - tau(E, P of {OTHER})"]["estimate"], 0.111)}
    for name, (here, exact, text) in targets.items():
        if abs(here - exact) > 1e-9 or round(here, 3) != text:
            raise AssertionError(f"{name}: {here} does not reproduce study 1's {exact}")

    def without(left_out):
        kept = np.array([[k for k in range(4) if k != x] for x in left_out])
        return S.plan_tau(np.take_along_axis(e, kept, 1), np.take_along_axis(log_p, kept, 1))
    data = {"own": own, "difference": own - other, "shuffled": shuffled, "correct": s["correct"],
            **dict(zip(THREE, (without(s["gold"]), without(s["chosen"]))))}
    prompts = {"base order (2 prompts)": s["E_main"][:, :, 0].mean(1), "reversed order (2 prompts)": s["E_main"][:, :, 1].mean(1),
               "both orders (4 prompts, study 1's E)": e}
    taus = {k: S.plan_tau(x, log_p) for k, x in prompts.items()}
    base, rev, both = taus.values()
    data["prompts"] = {**{k: A.boot(t) for k, t in taus.items()},
                       "4 prompts minus mean of the two 2-prompt values": A.boot(both - (base + rev) / 2)}
    inputs = {f["file"]: f["sha256"] for f in sources}
    inputs |= {str(p.relative_to(A.TRACK).as_posix()): A.sha256(p) for p in (
        A.TRACK / "results/summary.json", A.TRACK / "results/exploratory_review.json", Path(A.__file__), Path(S.__file__), Path(__file__))}
    return data, {k: {"here": v[0], "study 1": v[1]} for k, v in targets.items()}, inputs


def mixture(data, target):
    """Study 1's real tau with probability w, otherwise the tau of the same question with E randomly permuted."""
    own, shuffled = data["own"], data["shuffled"]
    w = target / own.mean()
    values, p = distribution(np.concatenate([own, shuffled.ravel()]),
                             np.concatenate([np.full(own.size, w / own.size), np.full(shuffled.size, (1 - w) / shuffled.size)]))
    if abs(p.sum() - 1) > 1e-9 or abs(p @ values - target) > 1e-9:
        raise AssertionError(f"the mixture's mean is {p @ values}, not {target}")
    return values, p


# ---------- stages ----------

def primary(data):
    """Item 1. Both datasets have the same design, so one table serves both tests."""
    out = {}
    sources = {"study 1 mixture": {m: mixture(data, m) for m in S.MEANS}}
    for i, name in enumerate(("mixed", "wide")):
        population = S.Population(stream(1, i), **S.SCENARIOS[name])
        sources[name] = {m: (population.values, population.weights(m) @ population.p) for m in S.MEANS}
    for i, (name, source) in enumerate(sources.items()):
        rng, spread = stream(2, i), {}
        for m, (values, p) in source.items():  # a few of the made-up questions can be undefined; the mean is over the others
            ok = ~np.isnan(values)
            spread[m] = {"sd_tau": moments(values[ok], p[ok] / p[ok].sum())[1], "undefined": p[~ok].sum()}
        cells = [{**cell(rng, *source[m], m, n, PRIMARY), **spread[m]} for n in S.SIZES for m in S.MEANS]
        out[name] = {"summary": S.summarise(cells), "cells": cells}
        print(name, "done", flush=True)
    return out


def joint(scenarios):
    """Item 2. The datasets are independent, so joint chances are products of the one-test chances of item 1."""
    out = []
    for name, r in scenarios.items():
        for n in S.SIZES:
            p = {c["true_mean"]: c["supported"] for c in r["cells"] if c["n"] == n}
            out.append({"scenario": name, "n": n, "any_false_supported": 1 - (1 - p[A.MARGIN]) ** 2,
                        **{f"both_supported_at_{m:.2f}": p[m] ** 2 for m in BOTH_MEANS}})
    return out


def paired_arms(data):
    """Item 3a. Two ways to pair the arms, because study 1 cannot say how strongly they correlate within a question."""
    own, shuffled, rng, out = data["own"], data["shuffled"], stream(3), []
    for m in NO_LIST_MEANS:
        w = m / own.mean()
        same = distribution(np.append(own[:, None] - shuffled, 0), np.append(np.full(shuffled.size, (1 - w) / shuffled.size), w))
        values, p = mixture(data, m)
        apart = distribution(own[:, None] - values, np.tile(p / own.size, (own.size, 1)))
        for pairing, (v, q) in (("same question", same), ("unrelated", apart)):
            if abs(v @ q - (own.mean() - m)) > 1e-9:
                raise AssertionError("the paired difference has the wrong mean")
            out.append({"no_list_mean": m, "pairing": pairing, **precision(rng, v, q, N)})
    return out


def three_options(data):
    """Item 3c. Random rankings and study 1's distributions."""
    rng, ranks = stream(5), np.array(list(permutations(range(3))), float)
    sources = {"random ranking": A.tau_b(ranks, np.broadcast_to(np.arange(3.0), ranks.shape))}
    sources |= {f"study 1, {k}": data[k] for k in THREE}
    return [{"source": name, "undefined": int(np.isnan(tau).sum()), **precision(rng, *distribution(tau[~np.isnan(tau)]), n)}
            for name, tau in sources.items() for n in SUBSET_SIZES]


def by_top_choice(data):
    """SD of tau in study 1, separately for questions whose top choice was right and wrong."""
    out = []
    for name, tau in {"all 4 options": data["own"], **{k: data[k] for k in THREE}}.items():
        for label, group in (("right", data["correct"]), ("wrong", ~data["correct"])):
            x = tau[group & ~np.isnan(tau)]
            out.append({"tau": name, "top_choice": label, "n": x.size, "sd": x.std(), "half_width_normal": 1.96 * x.std() / np.sqrt(x.size)})
    return out


def gate():
    """Item 4: the 95% Wilson interval of accuracy lies above 0.25."""
    passes = [A.share(np.arange(N) < k)["lo"] > A.CHANCE for k in range(N + 1)]
    smallest = passes.index(True)
    if not all(passes[smallest:]):
        raise AssertionError("passing is not monotone in the number correct")
    return {"n": N, "smallest_correct": smallest, "smallest_accuracy": smallest / N,
            "chance_to_pass": [{"accuracy": a, "passes": binom.sf(smallest - 1, N, a)} for a in ACCURACIES]}


def noise(latent_1):
    """Item 5. For normal scores tau = 2/pi arcsin(r). The latent tau is what a noise-free P would give with the same E."""
    r, tau = (lambda t: np.sin(np.pi * t / 2)), (lambda x: 2 / np.pi * np.arcsin(x))
    rows = [{"latent": t, "split_half": h, "expected": tau(r(t) * np.sqrt(r(h)))} for t in (latent_1, 0.30) for h in SPLIT_HALVES]
    rng, h, size = stream(6), 0.50, (S.POPULATION, 4)
    true_p, a = rng.normal(size=size), r(latent_1)
    e = a * true_p + np.sqrt(1 - a**2) * rng.normal(size=size)
    half = [np.sqrt(r(h)) * true_p + np.sqrt(1 - r(h)) * rng.normal(size=size) for _ in range(2)]
    pairs = {"tau(E, one set of 4 orders)": (A.tau_b(e, half[0]), tau(a * np.sqrt(r(h)))), "split-half tau of P": (A.tau_b(*half), h)}
    check = {k: {"simulated": x.mean(), "closed_form": y, "se": x.std() / np.sqrt(x.size)} for k, (x, y) in pairs.items()}
    if any(abs(c["simulated"] - c["closed_form"]) > 4 * c["se"] for c in check.values()):
        raise AssertionError(f"the closed form fails its Monte Carlo check: {check}")
    return {"rows": rows, "monte_carlo_check": {"latent": latent_1, "split_half": h, "questions": S.POPULATION, **check}}


# ---------- output ----------

def pivot(rows, index, key, form, heading, name=str):
    """A table with one line per value of `index` and one column per value of `key`."""
    lines = [{"_": i, **{str(r[key]): form(r) for r in rows if r[index] == i}} for i in dict.fromkeys(r[index] for r in rows)]
    return S.table(lines, {heading: ("_", ""), **{name(k): (str(k), "") for k in dict.fromkeys(r[key] for r in rows)}})


def report(r):
    """Tables for n = 400 where space is short; every cell is in simulation.json."""
    f3, pct, p2 = ".3f", ".1%", ".2%"
    named = [{"scenario": k, **row} for k, v in r["primary"].items() for row in v["summary"]]
    at_n = [{"scenario": k, **c} for k, v in r["primary"].items() for c in v["cells"] if c["n"] == N]
    lines = ["## 1. Primary test, one dataset (97.5% interval)", "",
             "`study 1 mixture` is based on study 1's data; `mixed` and `wide` are made up. Coverage is pooled over the 8 true means.", ""]
    lines += S.table(named, {
        "scenario": ("scenario", ""), "n": ("n", "d"), "coverage": ("coverage", p2), "half-width at 0.10": ("half_width_at_0.10", f3),
        "false supported at 0.10": ("false_supported_at_0.10", p2), "false negligible at 0.10": ("false_negligible_at_0.10", p2),
        "mean for 80% power": ("mean_for_80_power", f3), "P(negligible) at 0": ("negligible_at_0", pct)})
    lines += [f"n = {N}: supported / negligible / inconclusive (SD of tau, half-width). \"Negative\" was reached in at most "
              f"{max(c['negative'] for c in at_n):.1%} of studies in any cell.", ""]
    lines += pivot(at_n, "true_mean", "scenario", lambda c: f"{c['supported']:.1%} / {c['negligible']:.1%} / {c['inconclusive']:.1%} "
                   f"({c['sd_tau']:.2f}, {c['half_width']:.3f})", "true mean")
    lines += [f"## 2. Both tests together (independent datasets, same true mean in both, n = {N})", ""]
    lines += S.table([j for j in r["joint"] if j["n"] == N], {
        "scenario": ("scenario", ""), "any false supported, both at 0.10": ("any_false_supported", p2),
        **{f"both supported at {m:.2f}": (f"both_supported_at_{m:.2f}", pct) for m in BOTH_MEANS}})

    secondary = [*r["list_minus_no_list"], r["own_minus_other"], *r["three_options"]]
    lines += ["## 3. Secondary analyses (95% interval; based on study 1's data, except random rankings)", "",
              f"Cells: SD, expected half-width. Coverage was {min(c['coverage'] for c in secondary):.1%} to "
              f"{max(c['coverage'] for c in secondary):.1%} over these cells.", "", f"List arm minus no-list arm, n = {N}, by how the arms are paired:", ""]
    short = lambda c: f"{c['sd']:.2f}, {c['half_width']:.3f}"
    lines += pivot(r["list_minus_no_list"], "no_list_mean", "pairing", short, "no-list mean")
    o = r["own_minus_other"]
    lines += [f"Own P minus the 0.5B model's P, n = {N}: SD {o['sd']:.2f}, half-width {o['half_width']:.3f} (study 1's difference: {o['mean']:.3f}).",
              "", "Tau over 3 options:", ""]
    lines += pivot(r["three_options"], "source", "n", short, "source", lambda n: f"n = {n}")
    lines += ["Study 1's questions by whether the top choice was right (normal approximation):", ""]
    lines += pivot(r["by_top_choice"], "tau", "top_choice", lambda c: f"{c['sd']:.2f}, {c['half_width_normal']:.3f} (n = {c['n']})", "tau over")
    g = r["accuracy_gate"]
    lines += ["## 4. Accuracy gate (95% Wilson interval above 0.25)", "",
              f"At n = {N} the smallest number correct that passes is {g['smallest_correct']} ({g['smallest_accuracy']:.2%}).", ""]
    lines += pivot([{"_": "chance to pass", **c} for c in g["chance_to_pass"]], "_", "accuracy", lambda c: f"{c['passes']:.1%}", "true accuracy")
    lines += ["## 5. Noise in P (closed form, an illustration)", "", "Expected tau between E and P, by the split-half tau of P:", ""]
    lines += pivot(r["noise"]["rows"], "latent", "split_half", lambda c: f"{c['expected']:.3f}", "latent tau")
    c = r["noise"]["monte_carlo_check"]["tau(E, one set of 4 orders)"]
    lines += [f"Monte Carlo check at a split-half tau of 0.50 and the first latent value: {c['simulated']:.4f} simulated, "
              f"{c['closed_form']:.4f} by the formula (standard error {c['se']:.4f}).", "",
              "## 6. Number of prompts averaged in E (exploratory, study 1's data, 1.5B model, n = 400)", ""]
    lines += S.table([{"e": k, **v} for k, v in r["prompts"].items()],
                     {"E averaged over": ("e", ""), "tau(E, P)": ("estimate", f3), "95% from": ("lo", f3), "to": ("hi", f3)})
    return "\n".join(lines)


def main():
    result = {}

    def save(**stage):
        result.update(S.rounded(stage))
        (STUDY2 / "simulation.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        print("saved:", *stage, flush=True)

    data, reproduced, inputs = study1()
    save(seed=A.SEED, settings={
        "studies_per_cell": S.REPS, "bootstrap_draws": A.DRAWS, "primary_interval": PRIMARY, "secondary_interval": SECONDARY,
        "margin": A.MARGIN, "tie_E": A.TIE_E, "tie_log_P": A.TIE_P, "sizes": S.SIZES, "true_means": S.MEANS,
        "population_per_latent_mean": S.POPULATION, "scenarios": {k: S.SCENARIOS[k] for k in ("mixed", "wide")},
        "numpy": np.__version__, "scipy": scipy.__version__}, input_sha256=inputs, study_1_reproduced=reproduced, prompts=data["prompts"])
    save(accuracy_gate=gate(), noise=noise(float(data["own"].mean())))
    save(list_minus_no_list=paired_arms(data), own_minus_other=precision(stream(4), *distribution(data["difference"]), N))
    save(three_options=three_options(data), by_top_choice=by_top_choice(data))
    save(primary=primary(data))
    save(joint=joint(result["primary"]))

    note = STUDY2 / "simulation.md"
    text = note.read_text(encoding="utf-8").split(MARKER)[0] if note.exists() else "# Study 2: power and precision by simulation\n\n"
    note.write_text(f"{text}{MARKER}\n\n{report(result)}", encoding="utf-8")


if __name__ == "__main__":
    main()

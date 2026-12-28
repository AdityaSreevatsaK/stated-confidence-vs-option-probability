"""Analysis for track6-confidence. plan.md sections 4 to 10 are the specification.

python code/analyze.py --mode pilot raw/*_pilot_*.jsonl   (blinded: no E-P agreement is reported)
python code/analyze.py --mode full  raw/*_full_*.jsonl    (refused unless the plan is frozen and the data are complete)

Full mode has two exceptions, both allowed by the plan and stamped on the output as deviations:
  --missing-model NAME   this model could not be run (section 5)
  --stopped-run          a run stopped for good: leave out each model with fewer than 200 first questions, and use the
                         first questions that all the others completed (section 9)
"""
import argparse
import hashlib
import json
import math
from functools import lru_cache
from itertools import takewhile
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

import data

TRACK = Path(__file__).resolve().parents[1]
MODELS = ("SmolLM2-360M-Instruct", "Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct")
DTYPE = "fp32"
SEED, DRAWS = 20261225, 10_000
PRIMARY_CONF = 1 - 0.05 / 3  # Bonferroni for 3 models, also when a model is missing
MARGIN = 0.10
MIN_DIGIT_MASS = MIN_LETTER_MASS = 0.5
CHANCE, MIN_SPLIT_HALF_P = 0.25, 0.30  # a null is read only if accuracy and the split-half tau of P are above these
MAX_UNDEFINED, MIN_QUESTIONS = 0.2, 200  # beyond either limit a model gets no decision
NOTE_UNDEFINED = 0.05  # above this share the text says what the primary mean leaves out (section 5)
SMALL_RANGE = 0.1  # of a digit: stated confidence is practically constant within the question (section 4)
# Differences below these limits are ties (section 4). Greedy averages and lengths have only exact ties; EXACT
# absorbs the rounding noise left by averaging.
TIE_E, TIE_P, EXACT = 0.01, 0.001, 1e-9
LOG_P_FLOOR = math.log(0.001)  # section 6.4
DIGITS = frozenset("0123456789")
WORDINGS = ("confident", "probability")
ORDERS = {"main": ("base", "rev"), "hidden": ("none",), "told": ("base",)}
SUBSETS = ("ARC-Easy", "ARC-Challenge")


# ---------- loading ----------

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(paths, kinds):
    """Merge raw files into {model: [items]}. Refuses anything that cannot be pooled safely in either mode.

    The plan and the code version are not compared here: pilots have no frozen plan and may span code versions.
    """
    settings, revisions, groups, sources, metas = set(), {}, {}, [], []
    for path in paths:
        raw = Path(path).read_bytes()
        # A last line without a newline was cut off by a crash; run.py redoes that question in a later file.
        meta, *records = [json.loads(line) for line in raw.split(b"\n")[:-1]] or [{}]
        if meta.get("type") != "meta" or meta["kind"] not in kinds:
            raise ValueError(f"{path}: needs a meta line with kind in {kinds}")
        if not meta.get("dtype"):
            raise ValueError(f"{path}: the meta line has no dtype")
        settings.add((meta["kind"], meta["dtype"]))
        items = [r for r in records if r["type"] == "item"]
        models = {meta["model"], *(r["model"] for r in items)}
        if len(models) != 1:
            raise ValueError(f"{path}: expected one model, found {sorted(models)}")
        if revisions.setdefault(meta["model"], meta.get("revision")) != meta.get("revision"):
            raise ValueError(f"{path}: another file has a different revision of {meta['model']}")
        merged = groups.setdefault(meta["model"], {})
        for item in items:
            old = merged.setdefault(item["id"], item)
            if {**old, "seconds": 0} != {**item, "seconds": 0}:  # run time may differ between runs
                raise ValueError(f"{path}: {item['id']} was already read with different values")
        metas.append(meta)
        sources.append({"file": Path(path).name, "sha256": hashlib.sha256(raw).hexdigest(),
                        "code_sha256": meta.get("code_sha256")})
    if len(settings) != 1:
        raise ValueError(f"files differ in kind or dtype: {sorted(settings)}")
    empty = [m for m, g in groups.items() if not g]
    if empty:
        raise ValueError(f"no complete questions for {empty}")
    # Sorted by id so that the bootstrap does not depend on the order of the files.
    return {m: [g[k] for k in sorted(g)] for m, g in sorted(groups.items())}, sources, metas


def check_provenance(metas):
    """Full mode: one frozen plan, one code version, seed and dtype, one known revision per model."""
    frozen = TRACK / "plan.frozen.json"
    if not frozen.exists():
        raise ValueError("plan.md is not frozen, so the full analysis is refused")
    plan = json.loads(frozen.read_text(encoding="utf-8"))
    if plan["sha256"] != sha256(TRACK / "plan.md"):
        raise ValueError("plan.md changed after it was frozen")
    if any((m.get("plan") or {}).get("sha256") != plan["sha256"] for m in metas):
        raise ValueError("a file was not recorded under the frozen plan")
    for key in ("code_sha256", "seed"):
        values = {m.get(key) for m in metas}
        if len(values) != 1 or None in values:
            raise ValueError(f"files differ in {key} or lack it: {sorted(map(str, values))}")
    if metas[0]["dtype"] != DTYPE:
        raise ValueError(f"the plan fixes {DTYPE}, but the files have {metas[0]['dtype']}")
    revisions = {m["model"]: m.get("revision") for m in metas}
    if None in revisions.values():
        raise ValueError("a file has no model revision")
    return {"plan_sha256": plan["sha256"], "plan_frozen_at": plan["frozen_at"], "analyze_sha256": sha256(__file__),
            "code_sha256": metas[0]["code_sha256"], "seed": metas[0]["seed"], "dtype": DTYPE, "revisions": revisions}


def check_complete(groups, missing_model=None, stopped_run=False):
    """Full mode: exactly the planned models and questions. Returns the data to use and the list of deviations."""
    deviations, want = [], set(MODELS) - {missing_model}
    if set(groups) != want:
        raise ValueError(f"needs files for exactly {sorted(want)}, found {sorted(groups)}")
    if missing_model:
        deviations.append(f"{missing_model} could not be run; the level stays {PRIMARY_CONF:.2%}")
    planned = {it["id"]: it for it in data.load_sample("full")[0]}
    for m, items in groups.items():
        for it in items:
            if it["id"] not in planned or any(it[k] != v for k, v in planned[it["id"]].items()):
                raise ValueError(f"{m}: {it['id']} is not a planned question, or its text, options or gold differ")
    counts = {m: len(items) for m, items in groups.items()}
    complete = min(counts.values()) == len(planned)
    if not stopped_run:
        if not complete:
            raise ValueError(f"incomplete: the plan needs {len(planned)} questions per model, found {counts}")
        return groups, deviations
    if complete:
        raise ValueError("every model completed all planned questions, so --stopped-run does not apply")
    # How many questions each model completed without a gap, from the first. planned is in sampling order.
    first = {m: len(list(takewhile({it["id"] for it in items}.__contains__, planned))) for m, items in groups.items()}
    kept = [m for m in groups if first[m] >= MIN_QUESTIONS]
    if not kept:
        raise ValueError(f"no model is left: each needs the first {MIN_QUESTIONS} sampled questions, found {first}")
    for m in groups:
        if m not in kept:
            deviations.append(f"{m} stopped after the first {first[m]} of {len(planned)} sampled questions (completed "
                              f"{counts[m]} in all), so it is treated as missing (the minimum is {MIN_QUESTIONS}); "
                              f"the level stays {PRIMARY_CONF:.2%}")
    n = min(first[m] for m in kept)
    if n < len(planned):
        deviations.append(f"a run stopped for good: only the first {n} of {len(planned)} sampled questions are "
                          f"used (completed: {', '.join(f'{m} {counts[m]}' for m in kept)})")
    used = set(list(planned)[:n])
    return {m: [it for it in groups[m] if it["id"] in used] for m in kept}, deviations


def signals(items):
    """Arrays with one row per question; the last axis is always the base option index."""
    logp, letter_mass, digits, mass, top_is_digit = [], [], {c: [] for c in ORDERS}, {c: [] for c in ORDERS}, []
    for it in items:
        by_shift = {a["order"][0]: a for a in it["answer"]}
        if len(it["answer"]) != 4 or any(by_shift.get(s, {}).get("order") != [(s + j) % 4 for j in range(4)]
                                         for s in range(4)):
            raise ValueError(f"{it['id']}: the answer orders are not the 4 cyclic orders")
        logp.append([by_shift[s]["logp"] for s in range(4)])
        letter_mass.append([by_shift[s]["letter_mass"] for s in range(4)])

        cells = {(c["cond"], c["wording"], c["order"], c["option"]): c for c in it["conf"]}
        want = {c: [(c, w, o, k) for w in WORDINGS for o in ORDERS[c] for k in range(4)] for c in ORDERS}
        if len(cells) != len(it["conf"]) or set(cells) != set(sum(want.values(), [])):
            raise ValueError(f"{it['id']}: confidence cells are missing, repeated or unknown")
        for c, orders in ORDERS.items():
            shape = (2, len(orders), 4)
            digits[c].append(np.reshape([cells[k]["digit_logp"] for k in want[c]], (*shape, 10)))
            mass[c].append(np.reshape([cells[k]["digit_mass"] for k in want[c]], shape))
        # Compared as recorded, with nothing stripped: " 5" is another token than the "5" whose probability is read.
        top_is_digit.append(np.reshape([cells[k]["greedy_token"] in DIGITS for k in want["main"]], (2, 2, 4)))

    logp = np.array(logp, float)
    logp -= logsumexp(logp, axis=-1, keepdims=True)
    s = {"logp": logp, "logP": logsumexp(logp, axis=1) - math.log(4), "letter_mass": np.array(letter_mass),
         "top_is_digit": np.array(top_is_digit), "gold": np.array([it["gold"] for it in items]),
         "length": np.array([it["len_tokens"] for it in items], float),
         "id": np.array([it["id"] for it in items]), "options": np.array([it["options"] for it in items]),
         "config": np.array([it["config"] for it in items]), "seconds": np.array([it["seconds"] for it in items])}
    for c, lp in digits.items():  # E[c] has axes question, wording, order, option
        lp = np.array(lp, float)
        s["digit_mass_" + c] = np.array(mass[c], float)
        s["E_" + c] = np.exp(lp - logsumexp(lp, axis=-1, keepdims=True)) @ np.arange(10)
    s["greedy"] = np.argmax(digits["main"], axis=-1)
    s["chosen"] = s["logP"].argmax(1)
    s["correct"] = s["chosen"] == s["gold"]
    return s


# ---------- statistics ----------

def compare(x, y, tie):
    """1 where x is above y, -1 where it is below, 0 where they differ by less than the tie limit."""
    return np.where(np.abs(x - y) < tie, 0, np.sign(x - y))


def tau_b(x, y, tie_x=EXACT, tie_y=EXACT):
    """Kendall tau-b over the last axis; NaN when all pairs are tied on either side. Ties are judged pair by pair."""
    i, j = np.triu_indices(x.shape[-1], 1)
    a, b = compare(x[..., i], x[..., j], tie_x), compare(y[..., i], y[..., j], tie_y)
    with np.errstate(invalid="ignore"):
        return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


# A bootstrap draw is a row of weights: how often it picked each question. This is the same as copying the picked
# rows, but much faster. Each statistic maps (rows, weights of shape (draws, questions)) to (draws,).

def mean(x, w):
    ok = ~np.isnan(x)
    with np.errstate(invalid="ignore"):
        return w @ np.where(ok, x, 0) / (w @ ok)


def above(x):
    """Matrix [i, j]: 1 where x[i] > x[j], 0.5 where they are tied, otherwise 0."""
    x = np.round(x, 9)
    return (np.sign(x[:, None] - x) + 1) / 2


def spearman(x, w):
    n = w.sum(1, keepdims=True)
    a, b = (w @ above(x[:, k]).T - n / 2 for k in (0, 1))  # mid-ranks minus their mean
    with np.errstate(invalid="ignore"):
        return (w * a * b).sum(1) / np.sqrt((w * a * a).sum(1) * (w * b * b).sum(1))


def auroc(x, w):
    score, y = np.round(x[:, 0], 9), x[:, 1]
    pos, neg = w * y, w * (1 - y)
    pairs = pos.sum(1) * neg.sum(1)
    constant = np.where(w > 0, score, -np.inf).max(1) == np.where(w > 0, score, np.inf).min(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((pairs == 0) | constant, np.nan, (pos @ above(score) * neg).sum(1) / pairs)


def ece(x, w):
    """Expected calibration error with 10 equal-width bins."""
    conf, gap = x[:, 0], x[:, 0] - x[:, 1]
    bins = np.minimum((conf * 10).astype(int), 9)
    return np.abs(w @ (gap[:, None] * (bins[:, None] == np.arange(10)))).sum(1) / w.sum(1)


def first_slope(zz, w):
    """OLS slope on the first predictor, from per-question cross-products of (predictors, outcome)."""
    zz = np.tensordot(w, zz, 1)
    sd = np.sqrt(np.diagonal(zz, axis1=1, axis2=2))
    bad = (sd < 1e-8).any(1)
    corr = zz / np.where(bad[:, None, None], 1, sd[:, :, None] * sd[:, None, :])
    bad |= np.linalg.det(corr[:, :-1, :-1]) < 1e-10  # collinear predictors
    corr[bad] = np.eye(zz.shape[-1])
    beta = np.linalg.solve(corr[:, :-1, :-1], corr[:, :-1, -1:])[:, 0, 0]
    return np.where(bad, np.nan, beta * sd[:, -1] / np.where(bad, 1, sd[:, 0]))


@lru_cache(maxsize=8)
def resamples(n, draws):
    """Weights of shape (draws, n). Cached, because most intervals use the same number of questions."""
    picks = np.random.default_rng(SEED).integers(0, n, (draws, n))
    picks += n * np.arange(draws)[:, None]
    return np.bincount(picks.ravel(), minlength=draws * n).reshape(draws, n).astype(float)


def boot(rows, stat=mean, conf=0.95):
    """Percentile bootstrap over questions."""
    rows = np.asarray(rows, float)
    n = len(rows)
    undefined = int(np.isnan(rows).reshape(n, -1).any(1).sum()) if n else 0
    out = {"estimate": None, "lo": None, "hi": None, "n": n - undefined, "undefined": undefined,
           "draws_undefined": None}
    if n == undefined or np.isnan(point := stat(rows, np.ones((1, n)))[0]):
        return out
    draws = stat(rows, resamples(n, DRAWS))
    lo, hi = np.nanquantile(draws, [(1 - conf) / 2, (1 + conf) / 2])
    return {**out, "estimate": float(point), "lo": float(lo), "hi": float(hi),
            "draws_undefined": int(np.isnan(draws).sum())}


def share(hits):
    """Mean of hits (0, 1, or 0.5 for a tie) with a 95% Wilson interval. scipy's would need whole counts."""
    n = len(hits)
    if n == 0:
        return {"estimate": None, "lo": None, "hi": None, "n": 0}
    p, z = float(np.mean(hits)), 1.959963984540054
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + (z / (2 * n)) ** 2)
    lo, hi = ((centre + side * half) / (1 + z * z / n) for side in (-1, 1))
    return {"estimate": p, "lo": max(0.0, lo), "hi": min(1.0, hi), "n": n}


def decide(lo, hi):
    if lo is None:
        return "undefined"
    if lo > MARGIN:
        return "supported"
    if hi < -MARGIN:
        return "negative"
    return "negligible" if lo > -MARGIN and hi < MARGIN else "inconclusive"


def judge(analysis, checks):
    """Section 5: the decision of the deciding analysis, and how it may be read."""
    def not_above(result, limit):
        return result["lo"] is None or result["lo"] <= limit
    primary, second = analysis["primary"], analysis["secondary"]
    n, decision, stop, invalid = primary["n"] + primary["undefined"], decide(primary["lo"], primary["hi"]), [], []
    if n < MIN_QUESTIONS:
        stop.append(f"fewer than {MIN_QUESTIONS} questions")
    if primary["undefined"] > MAX_UNDEFINED * n:
        stop.append("too few defined questions")
    if all(c["flagged"] for c in checks["wording"].values()):
        invalid.append("both wordings flagged")
    if checks["median_letter_probability"] < MIN_LETTER_MASS:
        invalid.append("low letter probability")
    beside = [reason for reason, holds in (
        ("positive control not passed", not analysis["positive_control"]["passed"]),
        ("accuracy not above chance", not_above(checks["accuracy"]["all"], CHANCE)),
        ("split-half agreement of P too low",
         not_above(second["1 split-half consistency"]["P, orders 1+3 v 2+4"], MIN_SPLIT_HALF_P))) if holds]
    if not stop and decision in ("negligible", "inconclusive"):  # noise can cause a null, but not agreement
        invalid, beside = invalid + beside, []
    if not stop and decision == "supported" and any(
            not_above(second["5 beyond one option"][k], 0)
            for k in ("tau, 3 incorrect options", "tau, 3 options other than the top choice")):
        beside.append("agreement not shown beyond both readouts favouring one option")
    words = ["no decision: " + ", ".join(stop)] if stop else [] if invalid else [decision]
    words += ["not interpreted: " + ", ".join(invalid)] if invalid else []
    return {"decision": "no decision" if stop else decision, "interpretation": "; ".join(words + beside)}


# ---------- analyses ----------

def checks(s):
    """Section 7, plus accuracy and speed. Nothing here depends on E-P agreement, so the pilot may show it."""
    def middle(x):
        return float(np.median(x))
    out = {"median_letter_probability": middle(s["letter_mass"]), "wording": {}}
    for w, name in enumerate(WORDINGS):
        e, counts = s["E_main"][:, w].mean(1), np.bincount(s["greedy"][:, w].ravel(), minlength=10)
        digit_mass = middle(s["digit_mass_main"][:, w])
        out["wording"][name] = {
            "top_greedy_digit": int(counts.argmax()), "top_greedy_digit_share": float(counts.max() / counts.sum()),
            "distinct_greedy_digits": int((counts > 0).sum()),
            "sd_E_within_questions": float(np.sqrt(e.var(1, ddof=1).mean())),
            "sd_E_across_questions": float(e.mean(1).std(ddof=1)) if len(e) > 1 else None,
            "median_digit_probability": digit_mass, "flagged": digit_mass < MIN_DIGIT_MASS,
            "median_digit_probability_hidden": middle(s["digit_mass_hidden"][:, w]),
            "median_digit_probability_told": middle(s["digit_mass_told"][:, w]),
            "share_top_token_not_digit": float(1 - s["top_is_digit"][:, w].mean())}
    out["seconds_per_item"] = {"mean": float(s["seconds"].mean()), "median": float(np.median(s["seconds"]))}
    out["accuracy"] = {"all": share(s["correct"])} | {c: share(s["correct"][s["config"] == c]) for c in SUBSETS}
    return out


def positive_control(s, wordings):
    """E(gold) minus mean E(others): told minus main, and told alone.

    Main uses base order only, because told has only that.
    """
    def gap(e):
        gold = np.take_along_axis(e, s["gold"][:, None], 1)[:, 0]
        return gold - (e.sum(1) - gold) / 3
    told, main = (gap(s[k][:, wordings, 0].mean(1)) for k in ("E_told", "E_main"))
    out = boot(told - main)
    return out | {"passed": out["lo"] > 0}, boot(told)


def pilot(s):
    """Blinded, and limited to the list in section 9. The mean and sign of tau never leave this function, the SD is
    rounded because its exact value narrows down the mean, and the positive control gives pass or fail only."""
    tau = tau_b(s["E_main"].mean((1, 2)), s["logP"], TIE_E, TIE_P)
    n, tau = len(tau), tau[~np.isnan(tau)]
    control, _ = positive_control(s, [0, 1])
    return {"n": n, "sd_tau": round(float(tau.std(ddof=1)), 1) if len(tau) > 1 else None, "tau_undefined": n - len(tau),
            "positive_control": {"passed": control["passed"]}, "checks": checks(s)}


def own_or_shared(e, s, others):
    """Section 6.10: tau of E with the model's own P, minus tau of E with another model's P, paired by question."""
    out = {}
    for name, other in others.items():
        _, mine, theirs = np.intersect1d(s["id"], other["id"], assume_unique=True, return_indices=True)
        if (s["options"][mine] != other["options"][theirs]).any():
            raise ValueError(f"the option texts or their base order differ from those of {name}")
        out[f"tau(E, own P) - tau(E, P of {name})"] = boot(
            tau_b(e[mine], s["logP"][mine], TIE_E, TIE_P) - tau_b(e[mine], other["logP"][theirs], TIE_E, TIE_P))
    return out or None


def analyse(s, wordings=(0, 1), others=None):
    """Sections 5 and 6, using the given wordings. `others` maps the other models to their signals.

    Gives no decision: full() adds it to the one deciding analysis.
    """
    w = list(wordings)
    prompts = s["E_main"][:, w]                       # question, wording, order, option
    e, hidden, log_p = prompts.mean((1, 2)), s["E_hidden"][:, w].mean((1, 2)), s["logP"]
    greedy = s["greedy"][:, w].mean((1, 2))
    gold, chosen, correct = s["gold"], s["chosen"], s["correct"]
    q = np.arange(len(gold))
    tau, tau_hidden = tau_b(e, log_p, TIE_E, TIE_P), tau_b(hidden, log_p, TIE_E, TIE_P)
    tau_greedy = tau_b(greedy, log_p, EXACT, TIE_P)
    e_range = np.ptp(e, axis=1)
    control, told_only = positive_control(s, w)

    half = [logsumexp(s["logp"][:, k], axis=1) for k in ([0, 2], [1, 3])]

    def tau_without(left_out):
        """tau over the 3 options that remain when one option per question is left out."""
        kept = np.array([[k for k in range(4) if k != o] for o in left_out])
        return boot(tau_b(np.take_along_axis(e, kept, 1), np.take_along_axis(log_p, kept, 1), TIE_E, TIE_P))

    def slope(x):
        z = np.stack([x, np.log(s["length"]), hidden, e], -1)
        z -= z.mean(1, keepdims=True)
        return boot(np.einsum("qoi,qoj->qij", z, z), first_slope)

    miss = ~correct
    spread = np.exp(log_p).std(1)
    scores = {"P": np.exp(log_p), "E/9": e / 9, "greedy/9": greedy / 9}
    calibration = {}
    for name, x in scores.items():
        pair = np.stack([x[q, chosen], correct], -1)
        calibration[name] = {"auroc": boot(pair, auroc), "ece": boot(pair, ece)}

    secondary = {
        "1 split-half consistency": {
            "P, orders 1+3 v 2+4": boot(tau_b(*half, TIE_P, TIE_P)),
            "E, wording v wording": boot(tau_b(prompts[:, 0].mean(1), prompts[:, 1].mean(1), TIE_E, TIE_E))
            if len(w) == 2 else None,
            "E, base v reversed order": boot(tau_b(prompts[:, :, 0].mean(1), prompts[:, :, 1].mean(1), TIE_E, TIE_E))},
        "2 question hidden": {"tau(E_hidden, P)": boot(tau_hidden),
                              "tau(E, P) - tau(E_hidden, P)": boot(tau - tau_hidden)},
        "3 length baseline": {"tau(length, E)": boot(tau_b(s["length"], e, EXACT, TIE_E)),
                              "tau(length, P)": boot(tau_b(s["length"], log_p, EXACT, TIE_P))},
        "4 adjusted slope": {"E per unit log P": slope(log_p),
                             "E per unit log P, P floored at 0.001": slope(np.maximum(log_p, LOG_P_FLOOR))},
        "5 beyond one option": {
            "tau, 3 incorrect options": tau_without(gold),
            "tau, 3 options other than the top choice": tau_without(chosen),
            "top option wrong: share E(top) > E(gold), ties half":
                share((compare(e[q, chosen], e[q, gold], TIE_E)[miss] + 1) / 2)},
        "6 across questions": {"Spearman(E, P) of chosen option":
                               boot(np.stack([e[q, chosen], log_p[q, chosen]], -1), spearman)},
        "7 calibration": calibration,
        "8 greedy loss": {
            "tau(greedy, P), undefined as 0": boot(np.nan_to_num(tau_greedy)),
            "tau(greedy, P) - tau(E, P)": boot(tau_greedy - tau),
            "tau(greedy, P) - tau(E, P), undefined greedy as 0": boot(np.nan_to_num(tau_greedy) - tau),
            "share of questions undefined": float(np.isnan(tau_greedy).mean())},
        "9 primary tau by group": {
            **{f"wording {WORDINGS[k]}": boot(tau_b(s["E_main"][:, k].mean(1), log_p, TIE_E, TIE_P)) for k in w},
            **{c: boot(tau[s["config"] == c]) for c in SUBSETS},
            "upper half of P spread": boot(tau[spread > np.median(spread)])},
        "10 own or shared": own_or_shared(e, s, others or {})}
    primary = boot(tau, conf=PRIMARY_CONF)
    note = ({"note on primary": "describes only questions with a defined tau"}
            if primary["undefined"] > NOTE_UNDEFINED * len(tau) else {})
    return {"primary": primary, **note,
            "tau, undefined as 0": boot(np.nan_to_num(tau), conf=PRIMARY_CONF),  # no decision (section 5)
            "within-question range of E": {"median": float(np.median(e_range)), "max": float(e_range.max()),
                                           **{f"share below {x}": float((e_range < x).mean())
                                              for x in (TIE_E, SMALL_RANGE)}},
            "secondary": secondary, "positive_control": control, "positive_control_told_only": told_only}


def full(s, others=None):
    out = {"n": len(s["gold"]), "checks": checks(s), "all_wordings": analyse(s, others=others)}
    deciding = out["all_wordings"]
    deciding["primary"] |= judge(deciding, out["checks"])
    keep = [k for k, name in enumerate(WORDINGS) if not out["checks"]["wording"][name]["flagged"]]
    if not keep:
        out["without_flagged"] = "both wordings are flagged"
    elif len(keep) == 1:  # section 7: show results with and without a flagged cell
        out["without_flagged"] = analyse(s, keep, others)
        out["without_flagged"]["primary"]["interpretation"] = "sensitivity check, no decision"
    return out


# ---------- output ----------

def flatten(node, path=()):
    if isinstance(node, dict) and "estimate" not in node:
        for key, value in node.items():
            yield from flatten(value, path + (key,))
    else:
        yield " / ".join(path), node


def cell(v):
    if isinstance(v, dict):
        extra = f", {v['undefined']} undefined" if v.get("undefined") else ""
        extra += f", {v['draws_undefined']} draws left out" if v.get("draws_undefined") else ""
        text = "undefined" if v["estimate"] is None else f"{v['estimate']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"
        words = [f"{k}: {v[k]}" for k in ("decision", "interpretation", "passed") if k in v]
        return "; ".join([f"{text} (n={v['n']}{extra})", *words])
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def tables(summary):
    models = summary["models"]
    rows = {m: dict(flatten(r)) for m, r in models.items()}
    lines = ["# Results: track6-confidence", ""]
    for text in summary["deviations"]:
        lines += [f"**DEVIATION FROM THE PLAN: {text}.**", ""]
    lines += [f"Estimate [interval]. Intervals are {PRIMARY_CONF:.2%} for the primary tau, also with undefined as 0, and "
             f"95% elsewhere. Undefined questions, and bootstrap draws left out of {DRAWS} as undefined, are given where there are any.", "",
             "| Quantity | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    for key in dict.fromkeys(k for r in rows.values() for k in r):
        lines.append(f"| {key} | " + " | ".join(cell(r.get(key)) for r in rows.values()) + " |")
    lines += ["", "Versions:", ""] + [f"- {k}: {v}" for k, v in flatten(summary["provenance"])]
    lines += ["", "Raw files (sha256):", ""] + [f"- {f['file']}: {f['sha256']}" for f in summary["sources"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("pilot", "full"), required=True)
    ap.add_argument("--out", type=Path, default=TRACK / "results")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--missing-model", choices=MODELS, help="full mode: this model could not be run (a deviation)")
    ap.add_argument("--stopped-run", action="store_true",
                    help="full mode: a run stopped for good; see above (a deviation)")
    a = ap.parse_args(argv)
    if a.mode == "pilot" and (a.missing_model or a.stopped_run):
        ap.error("--missing-model and --stopped-run apply to full mode only")
    groups, sources, metas = load(a.files, ("full",) if a.mode == "full" else ("pilot", "test"))
    summary = {"mode": a.mode, "sources": sources}
    if a.mode == "full":
        summary["provenance"] = check_provenance(metas)
        groups, summary["deviations"] = check_complete(groups, a.missing_model, a.stopped_run)
        if summary["deviations"]:
            summary["warning"] = "DEVIATION FROM THE PLAN: " + "; ".join(summary["deviations"])  # figures.py prints it
        s = {m: signals(items) for m, items in groups.items()}
        summary["bootstrap"] = {"draws": DRAWS, "seed": SEED}
        summary["models"] = {m: full(s[m], {k: v for k, v in s.items() if k != m}) for m in s}
    else:
        summary["models"] = {m: pilot(signals(items)) for m, items in groups.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=1, allow_nan=False)
    (a.out / ("summary.json" if a.mode == "full" else "pilot.json")).write_text(text + "\n", encoding="utf-8")
    if a.mode == "full":
        (a.out / "tables.md").write_text(tables(summary), encoding="utf-8")
    print(tables(summary) if a.mode == "full" else text)
    return summary


if __name__ == "__main__":
    main()

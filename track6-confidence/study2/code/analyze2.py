"""Analysis of study 2. ../plan.md, sections 3 to 8 and 11, is the specification.

python analyze2.py ../raw/*_full_*.jsonl          (refused unless the plan is frozen and the data are complete)
python analyze2.py --check ../raw/*_test_*.jsonl  (smoke files only: format, probabilities and control; no agreement)

--stopped-run applies section 11 when a run stopped for good. Everything it changes is written out as a deviation.
"""
import argparse
import json
import math
from itertools import takewhile
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

import pilot_summary  # noqa: F401  first, because it puts study 1's code folder on the path
import analyze
from analyze import (CHANCE, DTYPE, EXACT, MARGIN, MAX_UNDEFINED, MIN_DIGIT_MASS, MIN_LETTER_MASS, MIN_QUESTIONS,
                     MIN_SPLIT_HALF_P, SEED, TIE_E, TIE_P, WORDINGS, boot, compare, decide, load, mean, sha256, share,
                     tau_b)
from pilot_summary import CYCLIC, MAX_LETTER_SHARE, MIN_CONTROL_GAP, ORDERS_8, extract, gold_gap, latin_shares, nolist_cells

CODE = Path(__file__).resolve().parent
STUDY2 = CODE.parent
MAIN, OTHER = "Qwen2.5-1.5B-Instruct", "Qwen2.5-0.5B-Instruct"
REVISIONS = {MAIN: "989aa798", OTHER: "7ae55760"}
PROMPTS = {MAIN: "all", OTHER: "answers only"}
DATASETS = {"arc": "ARC", "mmlu": "MMLU"}
N = 400
CONF_CELLS = 48  # section 4: 8 + 16 + 24
PRIMARY_CONF = 1 - 0.05 / 2  # Bonferroni for the two datasets
HALF = 0.5  # ratio R, section 6
STEMS = ("which of the following", "which of these")
META = ("kind", "model", "revision", "dtype", "seed", "code_sha256", "study2_code_sha256", "study", "dataset",
        "prompts", "part", "skip", "plan")
NULLS = ("negligible", "inconclusive")

REASONS = {
    "control": f"control below {MIN_CONTROL_GAP} digits",
    "digit probability": f"digit probability below {MIN_DIGIT_MASS} in both wordings",
    "letter probability": f"letter probability below {MIN_LETTER_MASS}",
    "letter share": f"letter share above {MAX_LETTER_SHARE:.2f}",
    "accuracy": f"accuracy not above {CHANCE}",
    "split-half": f"split-half tau of P not above {MIN_SPLIT_HALF_P:.2f}"}


# ---------- loading ----------

def load_files(paths, kinds):
    """{dataset: {model: items}}, the sources and the meta lines. Study 1's load() merges the files of one dataset."""
    by_dataset, groups, sources, metas = {}, {}, [], []
    for path in paths:
        with open(path, "rb") as f:
            by_dataset.setdefault(json.loads(f.readline()).get("dataset"), []).append(path)
    if not set(by_dataset) <= set(DATASETS):
        raise ValueError(f"unknown dataset among {list(by_dataset)}")
    for dataset, files in by_dataset.items():
        groups[dataset], src, meta = load(files, kinds)
        sources += [s | {k: m.get(k) for k in ("dataset", "model", "prompts", "part", "study2_code_sha256")}
                    for s, m in zip(src, meta)]
        metas += meta
    return groups, sources, metas


def check_versions(metas):
    """What smoke and full files share: planned models, revisions, prompts, dtype and seed, and one code version."""
    for m in metas:
        if m.get("study") != "study2" or m["model"] not in REVISIONS:
            raise ValueError(f"not a planned model of study 2: {m.get('study')}, {m['model']}")
        want = {"prompts": PROMPTS[m["model"]], "dtype": DTYPE, "seed": SEED}
        for key, value in want.items():
            if m.get(key) != value:
                raise ValueError(f"{m['model']}: {key} is {m.get(key)}, the plan has {value}")
        if not str(m.get("revision")).startswith(REVISIONS[m["model"]]):
            raise ValueError(f"{m['model']}: revision {m.get('revision')} is not the one in the plan")
    for key in ("code_sha256", "study2_code_sha256"):
        values = {m.get(key) for m in metas}
        if len(values) != 1 or None in values:
            raise ValueError(f"files differ in {key} or lack it: {sorted(map(str, values))}")


def check_plan(metas):
    """The frozen plan, after checking that it is unchanged and that every file was recorded under it."""
    frozen = STUDY2 / "plan.frozen.json"
    if not frozen.exists():
        raise ValueError("plan.md is not frozen, so the full analysis is refused")
    plan = json.loads(frozen.read_text(encoding="utf-8"))
    if plan["sha256"] != sha256(STUDY2 / "plan.md"):
        raise ValueError("plan.md changed after it was frozen")
    if any((m.get("plan") or {}).get("sha256") != plan["sha256"] for m in metas):
        raise ValueError("a file was not recorded under the frozen plan")
    return plan


def planned_questions(dataset):
    """{id: question} in sampling order."""
    import data2  # here, because --check needs no question files

    items = data2.load_sample(dataset, "full")[0]
    planned = {it["id"]: it for it in items}
    if len(planned) != N or len(items) != N:
        raise ValueError(f"{dataset}: the sample has {len(items)} questions, the plan has {N}")
    return planned


def select(groups, stopped_run=False):
    """{dataset: (n, items of MAIN, items of OTHER or None)} and the deviations. Section 11 for a stopped run."""
    used, deviations = {}, []
    planned = {d: planned_questions(d) for d in DATASETS}
    items = {(d, m): groups.get(d, {}).get(m, []) for d in DATASETS for m in REVISIONS}
    for (d, m), rows in items.items():
        for it in rows:
            if it["id"] not in planned[d] or any(it.get(k) != v for k, v in planned[d][it["id"]].items()):
                raise ValueError(f"{d}, {m}: {it['id']} is not a planned question, or its text, options or gold differ")
    counts = {f"{d}, {m}": len(rows) for (d, m), rows in items.items()}
    complete = all(c == N for c in counts.values())
    if complete and stopped_run:
        raise ValueError("all planned questions are complete, so --stopped-run does not apply")
    if not complete and not stopped_run:
        raise ValueError(f"incomplete: the plan needs {N} questions each, found {counts}")
    for d, name in DATASETS.items():
        main, other = ({it["id"]: it for it in items[d, m]} for m in (MAIN, OTHER))
        first = list(takewhile(main.__contains__, planned[d]))
        n = len(first)
        if n < MIN_QUESTIONS:
            deviations.append(f"{name}: a run stopped for good; {MAIN} finished only the first {n} of {N} sampled questions "
                              f"in a row ({len(main)} in all), fewer than {MIN_QUESTIONS}, so this dataset gets no decision")
            if len(other) < N:
                deviations.append(f"{name}: the job of {OTHER} is unfinished too; it has {len(other)} of {N} questions")
            used[d] = n, None, None
            continue
        if n < N:
            deviations.append(f"{name}: a run stopped for good; only the first {n} of {N} sampled questions are used "
                              f"({MAIN} finished {len(main)})")
        missing = sum(i not in other for i in first)
        if missing:
            deviations.append(f"{name}: {OTHER} lacks {missing} of the {n} questions used, so the comparisons with its P "
                              "are dropped")
        elif len(other) < N:
            deviations.append(f"{name}: the job of {OTHER} is unfinished; it has {len(other)} of {N} questions, but all {n} "
                              "questions used, so the comparisons with its P are kept")
        first.sort()  # so that the bootstrap does not depend on the sampling order
        used[d] = n, [main[i] for i in first], None if missing else [other[i] for i in first]
    return used, deviations


# ---------- signals ----------

def answer_signals(items):
    """What the 8 answer prompts give. P is the mean over the 4 cyclic orders; the reversed ones only check it."""
    logp, letter_mass = [], []
    for it in items:
        by_order = {tuple(a["order"]): a for a in it["answer"]}
        if len(it["answer"]) != 8 or set(by_order) != set(map(tuple, ORDERS_8)):
            raise ValueError(f"{it['id']}: the answer orders are not the 4 cyclic and 4 reversed orders")
        logp.append([by_order[tuple(o)]["logp"] for o in ORDERS_8])
        letter_mass.append([by_order[tuple(o)]["letter_mass"] for o in CYCLIC])
    logp = np.array(logp, float)
    if not np.isfinite(logp).all():
        raise ValueError("a letter log-probability is not a finite number")
    logp -= logsumexp(logp, axis=-1, keepdims=True)
    log_p, log_p_reversed = (logsumexp(half, axis=1) - math.log(4) for half in (logp[:, :4], logp[:, 4:]))
    gold, chosen = np.array([it["gold"] for it in items]), log_p.argmax(1)
    return {"logP": log_p, "logP_reversed": log_p_reversed, "letter_mass": np.array(letter_mass, float), "gold": gold,
            "chosen": chosen, "correct": chosen == gold,
            "letter_share": np.array([latin_shares(it, CYCLIC)[0] for it in items])}


def signals2(items, prompts):
    """Adds E to answer_signals when the confidence prompts were asked. Axes: question, wording, list order, option."""
    s = answer_signals(items)
    if prompts == "answers only":
        if any(it["conf"] for it in items):
            raise ValueError("confidence prompts were recorded for a model that is asked for answers only")
        return s
    for it in items:
        if len(it["conf"]) != CONF_CELLS:
            raise ValueError(f"{it['id']}: {len(it['conf'])} confidence cells, the plan has {CONF_CELLS}")
        if not np.isfinite([c["digit_logp"] for c in it["conf"]]).all():
            raise ValueError(f"{it['id']}: a digit log-probability is not a finite number")
    e = extract(items)
    greedy = np.array([nolist_cells(it)["nolist"][0].argmax(-1) for it in items])
    s["hidden"] = e["E_hidden"].mean((1, 2))
    s["needs_options"] = np.array([any(t in " ".join(it["question"].lower().split()) for t in STEMS) for it in items])
    s["arms"] = {"nolist": {"E": e["E_nolist"][:, :, None], "greedy": greedy[:, :, None], "mass": e["digit_mass_nolist"],
                            "control": e["E_told_nolist"].mean(1)},
                 "list": {"E": e["E_main"], "greedy": e["greedy"], "mass": e["digit_mass_main"],
                          "control": e["E_told"].mean((1, 2))}}
    return s


# ---------- gates ----------

def digit_medians(arm):
    return {w: float(np.median(arm["mass"][:, i])) for i, w in enumerate(WORDINGS)}


def above(result, limit):
    return result["lo"] is not None and result["lo"] > limit


def p_gates(s):
    letters, letter_share = float(np.median(s["letter_mass"])), s["letter_share"][~np.isnan(s["letter_share"])]
    # Without any variance in log P in any question there is no share, and the gate is not passed.
    letter_share = float(np.median(letter_share)) if len(letter_share) else None
    accuracy = share(s["correct"])
    return {"letter probability": {"value": letters, "limit": f"at least {MIN_LETTER_MASS}",
                                   "passed": letters >= MIN_LETTER_MASS},
            "letter share": {"value": letter_share, "limit": f"at most {MAX_LETTER_SHARE:.2f}",
                             "passed": letter_share is not None and letter_share <= MAX_LETTER_SHARE},
            "accuracy": {"value": accuracy, "limit": f"95% interval above {CHANCE}", "passed": above(accuracy, CHANCE)}}


def arm_gates(arm, gold):
    gap, digits = boot(gold_gap(arm["control"], gold)), digit_medians(arm)
    return {"control": {"value": gap, "limit": f"at least {MIN_CONTROL_GAP} digits, point estimate",
                        "passed": gap["estimate"] >= MIN_CONTROL_GAP},
            "digit probability": {"value": digits, "limit": f"at least {MIN_DIGIT_MASS} in at least one wording",
                                  "passed": max(digits.values()) >= MIN_DIGIT_MASS}}


def split_half(s):
    return boot(tau_b(s["logP"], s["logP_reversed"], TIE_P, TIE_P))


# ---------- analysis of one dataset ----------

def ratio(rows, w):
    """R of section 6. Columns: no-list tau and the two single-order list taus; each mean uses its own defined questions."""
    nolist, base, rev = (mean(rows[:, k], w) for k in range(3))
    return nolist / ((base + rev) / 2)


def analyse(dataset, s, other):
    """`other` holds the signals of the 0.5B model, or None when the comparisons with its P are dropped."""
    n, log_p, arms = len(s["gold"]), s["logP"], s["arms"]

    def tau_p(e, p=log_p, tie=TIE_E):
        return tau_b(e, p, tie, TIE_P)

    def tau_without(e, left_out):
        kept = np.array([[k for k in range(4) if k != o] for o in left_out])
        return tau_p(np.take_along_axis(e, kept, 1), np.take_along_axis(log_p, kept, 1))

    e = {a: arm["E"].mean((1, 2)) for a, arm in arms.items()}
    tau = {a: tau_p(x) for a, x in e.items()}
    single = [tau_p(arms["list"]["E"][:, :, o].mean(1)) for o in range(2)]  # base and reversed list order, 2 prompts each

    # Gates and the primary result (section 5)
    own, half = p_gates(s), split_half(s)
    letter_gates = {k: own[k] for k in ("letter probability", "letter share")}
    gates = {"no-list arm": {**arm_gates(arms["nolist"], s["gold"]), **own,
                             "split-half": {"value": half, "limit": f"95% interval above {MIN_SPLIT_HALF_P:.2f}",
                                            "passed": above(half, MIN_SPLIT_HALF_P)}},
             "list arm": {**arm_gates(arms["list"], s["gold"]), **letter_gates}}
    if other:
        gates["P of the 0.5B model"] = p_gates(other)

    def failed(gate_set, keys):
        return [REASONS[k] for k in keys if not gates[gate_set][k]["passed"]]

    primary = boot(tau["nolist"], conf=PRIMARY_CONF)
    too_few = primary["undefined"] > MAX_UNDEFINED * n
    label = "no decision" if too_few else decide(primary["lo"], primary["hi"])
    problems = {"nolist": failed("no-list arm", ("control", "digit probability")),
                "list": failed("list arm", ("control", "digit probability")),
                "P": failed("no-list arm", letter_gates),
                "P 0.5B": [f"P of the 0.5B model: {r}" for r in failed("P of the 0.5B model", own)] if other else []}
    null_problems = failed("no-list arm", ("accuracy", "split-half")) if label in NULLS else []

    def reasons(*uses):
        found = [r for u in uses for r in problems[u]]
        return found + null_problems if {"nolist", "P"} <= set(uses) else found

    def mark(result, *uses):
        why = reasons(*uses)
        return result | {"interpretation": "not interpreted: " + ", ".join(why)} if why else result

    invalid = reasons("nolist", "P")
    reading = label if too_few or not invalid else "not interpreted"
    words = ["no decision: more than 20% of the questions are undefined"] if too_few else [] if invalid else [label]
    words += ["not interpreted: " + ", ".join(invalid)] if invalid else []
    words = {"interpretation": "; ".join(words)}

    def by_arm(f):
        return {names[a]: mark(boot(f(a)), a, "P") for a in arms}

    names = {"nolist": "no-list arm", "list": "list arm"}
    beyond = {a: {"3 incorrect options": tau_without(e[a], s["gold"]),
                  "3 options other than the top choice": tau_without(e[a], s["chosen"])} for a in arms}
    greedy = {a: tau_p(arm["greedy"].mean((1, 2)), tie=EXACT) for a, arm in arms.items()}
    hidden = tau_p(s["hidden"])

    # Secondary analyses, numbered as in section 8
    second = {"1 list arm": {
        "tau(E_list, P)": mark(boot(tau["list"]), "list", "P"),
        "list minus no-list": mark(boot(tau["list"] - tau["nolist"]), "list", "nolist", "P"),
        "tau(E_list, P), base order": mark(boot(single[0]), "list", "P"),
        "tau(E_list, P), reversed order": mark(boot(single[1]), "list", "P"),
        "mean of the single-order list taus minus no-list":
            mark(boot((single[0] + single[1]) / 2 - tau["nolist"]), "list", "nolist", "P")}}
    if other:
        shared = tau_p(e["nolist"], other["logP"])
        second["2 own or shared, no-list arm"] = {
            "tau(E, own P)": mark(boot(tau["nolist"]), "nolist", "P"),
            "tau(E, P of the 0.5B model)": mark(boot(shared), "nolist", "P 0.5B"),
            "own minus the 0.5B model's P": mark(boot(tau["nolist"] - shared), "nolist", "P", "P 0.5B"),
            "split-half tau of the 0.5B model's P": mark(split_half(other), "P 0.5B")}
    else:
        second["2 own or shared, no-list arm"] = "dropped: the 0.5B model lacks some of the questions used"
    second["3 beyond one favoured option"] = {k: by_arm(lambda a: beyond[a][k]) for k in beyond["nolist"]}
    if dataset == "mmlu":
        right, q = s["correct"], np.arange(n)
        top_v_gold = compare(e["nolist"][q, s["chosen"]], e["nolist"][q, s["gold"]], TIE_E)
        second["4 by top choice, no-list arm"] = {
            **{f"top choice {word}": {
                "4 options": mark(boot(tau["nolist"][rows]), "nolist", "P"),
                "3 options other than the top choice":
                    mark(boot(beyond["nolist"]["3 options other than the top choice"][rows]), "nolist", "P")}
               for word, rows in (("right", right), ("wrong", ~right))},
            "top choice wrong: share E(top choice) > E(correct), ties half":
                mark(share((top_v_gold[~right] + 1) / 2), "nolist", "P")}
    second["5 answer text alone"] = {
        "tau(E_hidden, P)": mark(boot(hidden), "P"),
        "tau(E_nolist, P) minus tau(E_hidden, P)": mark(boot(tau["nolist"] - hidden), "nolist", "P")}
    second["6 checks"] = {
        "split-half tau of P": mark(half, "P"),
        **{f"tau(E, P), wording {w} alone": by_arm(lambda a: tau_p(arms[a]["E"][:, i].mean(1)))
           for i, w in enumerate(WORDINGS)},
        "tau(greedy digit, P)": by_arm(greedy.get),
        "share of questions with undefined greedy tau": {names[a]: float(np.isnan(greedy[a]).mean()) for a in arms},
        "median range of E, digits": {names[a]: float(np.median(np.ptp(e[a], axis=1))) for a in arms},
        "tau between the wordings of E_nolist":
            mark(boot(tau_b(*(arms["nolist"]["E"][:, i, 0] for i in range(2)), TIE_E, TIE_E)), "nolist")}
    second["7 questions that need their options"] = {
        "share of questions with such a stem": float(s["needs_options"].mean()),
        "tau(E_nolist, P), the other questions": mark(boot(tau["nolist"][~s["needs_options"]]), "nolist", "P")}

    # Section 5: a flagged wording is shown with and without. With both flagged the arm is not interpreted.
    sensitivity = {}
    for a, arm in arms.items():
        good = [i for i, m in enumerate(digit_medians(arm).values()) if m >= MIN_DIGIT_MASS]
        if len(good) == 1:
            alone = mark(boot(tau_p(arm["E"][:, good[0]].mean(1))), a, "P")
            alone["interpretation"] = "; ".join(["sensitivity check, no decision",
                                                 *filter(None, [alone.get("interpretation")])])
            sensitivity[f"{names[a]}, wording {WORDINGS[good[0]]} only"] = alone

    # Section 6: what may be said about the list
    list_tau = second["1 list arm"]["tau(E_list, P)"]
    list_problems = reasons("list", "P")
    if list_tau["undefined"] > MAX_UNDEFINED * n:
        list_problems.append("more than 20% of its questions are undefined")
    if not above(list_tau, MARGIN):
        list_problems.append(f"its 95% interval is not above {MARGIN:.2f}")
    if reading in ("no decision", "not interpreted"):
        r = {"not given": "the no-list arm could not be tested"}
    elif reading == "negative":
        r = {"not given": "the no-list agreement was negative"}
    elif list_problems:
        r = {"not given": "the list arm did not repeat study 1: " + ", ".join(list_problems)}
    else:
        rows = np.stack([tau["nolist"], *single], -1)
        r = boot(rows, ratio)
        r |= {"n": n, "undefined": None, "defined questions": dict(zip(
            ("no-list", "list, base order", "list, reversed order"), (~np.isnan(rows)).sum(0).tolist()))}
    result = {"n": n, "reading": reading, "primary": primary | {"decision": label} | words,
              "tau, undefined as 0": boot(np.nan_to_num(tau["nolist"]), conf=PRIMARY_CONF) | words,
              "gates": gates, "ratio R": r, "list arm above 0.10": not list_problems,
              "sensitivity": sensitivity, "secondary": second}
    return result | wording(DATASETS[dataset], result, list_problems)


def too_short(dataset, n):
    """Section 11: fewer than 200 questions in a row. Nothing is estimated from them."""
    why = f"no decision: fewer than {MIN_QUESTIONS} questions in a row"
    result = {"n": n, "reading": "no decision", "primary": {"decision": "no decision", "interpretation": why}}
    return result | wording(DATASETS[dataset], result, [])


# ---------- wording (sections 6 and 7) ----------

def show(r, with_n=False):
    if r["estimate"] is None:
        return "undefined"
    text = f"{r['estimate']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    return f"{text} (n = {r['n']})" if with_n else text


def wording(name, r, list_problems):
    """The sentences that the plan fixes for this result. `rule` is the one for the label and has no dataset name."""
    reading, primary = r["reading"], r["primary"]
    if reading in ("no decision", "not interpreted"):  # and no statement about the list
        rule = f"the agreement without the list could not be tested ({primary['interpretation']})"
        return {"rule": rule, "caveats": [], "sentences": [f"On {name}, {rule}."]}

    second = r["secondary"]
    lists, text_alone = second["1 list arm"], second["5 answer text alone"]
    value = f"{show(primary)}, {PRIMARY_CONF:.1%} interval"
    half = f"the split-half tau of P was {show(second['6 checks']['split-half tau of P'])}"
    rule = {"supported": "for this model, showing the option list in the confidence prompt is not needed for the agreement",
            "negligible": f"without the list the agreement was below 0.10 ({value}); {half}",
            "inconclusive": f"agreement without the list was not shown; the estimate and interval are {value}; {half}",
            "negative": f"without the list the agreement was negative, below -0.10 ({value})"}[reading]
    out, caveats = [f"On {name}, {rule}."], []
    if reading == "supported":
        if not r["gates"]["no-list arm"]["accuracy"]["passed"]:
            caveats.append(f"On {name}, this is agreement between two readouts of a model that may be guessing: its accuracy "
                           "was not above chance.")
        if not all(above(t["no-list arm"], 0) for t in second["3 beyond one favoured option"].values()):
            caveats.append(f"On {name}, agreement was not shown beyond both readouts favouring one option.")
        if not above(text_alone["tau(E_nolist, P) minus tau(E_hidden, P)"], 0):
            caveats.append(f"On {name}, agreement without the list was not shown beyond what the answer text alone gives.")
    out += caveats

    gap = lists["list minus no-list"]
    out.append(f"On {name}, tau(E, P) was {show(primary)} without the list ({PRIMARY_CONF:.1%} interval) and "
               f"{show(lists['tau(E_list, P)'])} with the list on the same questions; the paired difference, list minus "
               f"no-list, was {show(gap, True)}; the answer text alone, tau(E_hidden, P), gave "
               f"{show(text_alone['tau(E_hidden, P)'])}.")
    if "interpretation" in lists["tau(E_list, P)"]:
        out.append(f"On {name}, the list arm and its difference from the no-list arm are "
                   f"{lists['tau(E_list, P)']['interpretation']}.")
    if reading == "supported":
        out.append("This shows only that seeing the other options in the confidence prompt is not needed. It does not "
                   "separate the model's own state from solving the question twice.")
        shared = second["2 own or shared, no-list arm"]
        if isinstance(shared, str):
            out.append(f"On {name}, the comparison with the P of the 0.5B model was {shared}.")
        else:
            level = shared["tau(E, P of the 0.5B model)"]
            note = f"; this comparison is {level['interpretation']}" if "interpretation" in level else ""
            out.append(f"On {name}, tau(E_nolist, P of the 0.5B model) was {show(level)}, beside "
                       f"{show(shared['tau(E, own P)'])} for the model's own P (95% intervals){note}.")
        if "4 by top choice, no-list arm" in second:
            wrong = second["4 by top choice, no-list arm"]["top choice wrong"]["3 options other than the top choice"]
            out.append(f"On {name}, on questions with a wrong top choice, the tau over the 3 options other than the top "
                       f"choice was {show(wrong, True)}. This does not say that the stated confidence is useful: a model "
                       "can be consistently wrong.")
    elif not list_problems:
        out.append(f"On {name}, the list may produce the agreement.")

    ratio_r = r["ratio R"]
    if "not given" in ratio_r:
        why = (f"the list arm did not repeat study 1 ({', '.join(list_problems)}), and no ratio is given" if list_problems
               else f"no ratio is given, because {ratio_r['not given']}")
        out.append(f"On {name}, {why}.")
    else:
        size = ("most of the size depends on the list in the confidence prompt" if ratio_r["hi"] < HALF else
                "most of the size remains without the list" if ratio_r["lo"] > HALF else
                "about half remains; the data do not say which side")
        out.append(f"On {name}, {size} (R = {show(ratio_r)}).")
    return {"rule": rule, "caveats": caveats, "sentences": out}


def joint_reading(results):
    """Section 6's table, followed by the reading rules that apply to a supported dataset."""
    supported = [d for d in DATASETS if results[d]["reading"] == "supported"]
    out = []
    if supported:
        where = "either dataset" if len(supported) == 2 else f"{DATASETS[supported[0]]} only"
        out.append("For this model, showing the option list in the confidence prompt is not needed for the agreement, "
                   f"on {where}.")
    for d, name in DATASETS.items():
        if d not in supported:
            known = ", where study 1 found agreement with the list" if d == "arc" and supported else ""
            out.append(f"For {name}{known}: {results[d]['rule']}.")
    for d in supported:
        out += results[d]["caveats"]
    return out + ["Agreement is consistency between two readouts. It is not evidence of introspection or of correct confidence.",
                  "ARC against MMLU was not tested."]


# ---------- output ----------

def row(name, v):
    if isinstance(v, (str, float)):
        return f"| {name} | {v if isinstance(v, str) else f'{v:.3f}'} | | | |"
    if "not given" in v:
        return f"| {name} | not given | | | {v['not given']} |"
    if "estimate" not in v:  # a dataset without a decision has no estimate
        return f"| {name} | - | | | {v['interpretation']} |"
    words = [f"decision: {v['decision']}"] if "decision" in v else []
    words += [v["interpretation"]] if "interpretation" in v else []
    words += [f"defined: {', '.join(f'{k} {c}' for k, c in v['defined questions'].items())}"] if "defined questions" in v else []
    words += [f"{v['draws_undefined']} draws left out as undefined"] if v.get("draws_undefined") else []
    undefined = "" if v.get("undefined") is None else v["undefined"]
    return f"| {name} | {show(v)} | {v['n']} | {undefined} | {'; '.join(words)} |"


def gate_row(arm, name, g):
    v = g["value"]
    text = ("undefined" if v is None else f"{v:.3f}" if isinstance(v, float) else show(v) if "estimate" in v else
            ", ".join(f"{k} {x:.3f}" for k, x in v.items()))
    return f"| {arm} | {name} | {text} | {g['limit']} | {'pass' if g['passed'] else 'FAIL'} |"


def tables(summary):
    lines = ["# Results: track6-confidence, study 2", ""]
    for text in summary["deviations"]:
        lines += [f"**DEVIATION FROM THE PLAN: {text}.**", ""]
    lines += ["## Joint reading", "", *(f"- {t}" for t in summary["joint reading"]), "",
              f"Estimate [interval]: {PRIMARY_CONF:.1%} for the primary tau, also with undefined as 0, and 95% elsewhere. "
              f"{analyze.DRAWS} bootstrap draws. Only the primary tau has a decision.", ""]
    head = ["| Quantity | Estimate [interval] | n | Undefined | Reading |", "|---|---|---|---|---|"]
    for d, r in summary["datasets"].items():
        lines += [f"## {DATASETS[d]} ({r['n']} questions)", "", "Sentences fixed by the plan:", "",
                  *(f"- {t}" for t in r["sentences"]), "", *head]
        lines += [row(k, r[k]) for k in ("primary", "tau, undefined as 0", "ratio R") if k in r]
        lines += [row(f"sensitivity / {k}", v) for k, v in r.get("sensitivity", {}).items()]
        lines += [row(k, v) for k, v in analyze.flatten(r.get("secondary", {}))]
        if "gates" in r:
            lines += ["", "| Gates of | Gate | Value | Limit | Result |", "|---|---|---|---|---|"]
            lines += [gate_row(arm, k, g) for arm, gate_set in r["gates"].items() for k, g in gate_set.items()]
        lines.append("")
    lines += ["## Provenance", ""] + [f"- {k}: {v}" for k, v in analyze.flatten(summary["provenance"])]
    lines += ["", "Raw files (sha256):", ""] + [f"- {f['file']}: {f['sha256']}" for f in summary["sources"]]
    return "\n".join(lines) + "\n"


def full(paths, out_dir, stopped_run=False):
    groups, sources, metas = load_files(paths, ("full",))
    plan = check_plan(metas)
    check_versions(metas)
    used, deviations = select(groups, stopped_run)
    results = {}
    for d, (n, main_items, other_items) in used.items():
        results[d] = too_short(d, n) if main_items is None else analyse(
            d, signals2(main_items, PROMPTS[MAIN]), signals2(other_items, PROMPTS[OTHER]) if other_items else None)
    code = [CODE / "analyze2.py", CODE / "pilot_summary.py", CODE / "data2.py", Path(analyze.__file__)]
    summary = {"deviations": deviations, "joint reading": joint_reading(results), "datasets": results,
               "provenance": {"plan_sha256": plan["sha256"], "plan_frozen_at": plan["frozen_at"],
                              "code_sha256": metas[0]["code_sha256"], "study2_code_sha256": metas[0]["study2_code_sha256"],
                              "analysis code sha256": {f.name: sha256(f) for f in code if f.exists()},
                              "revisions": {m["model"]: m["revision"] for m in metas}, "dtype": DTYPE,
                              "seed": SEED, "bootstrap draws": analyze.DRAWS},
               "sources": sources}
    text = json.dumps(summary, indent=1, allow_nan=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary2.json").write_text(text + "\n", encoding="utf-8")
    (out_dir / "tables2.md").write_text(tables(summary), encoding="utf-8")
    print(tables(summary))
    return summary


def check(paths):
    """Smoke files only. BLINDED: no agreement between E and P may be computed or printed here."""
    groups, _, metas = load_files(paths, ("test",))
    for m in metas:
        if missing := [k for k in META if k not in m]:
            raise ValueError(f"the meta line lacks {missing}")
    check_versions(metas)
    report = {}
    for d, models in groups.items():
        fields = ("id", "config", "split", "question", "options", "gold", *(["subject"] if d == "mmlu" else []))
        for m, items in models.items():
            for it in items:
                if any(k not in it for k in fields) or len(it["options"]) != 4 or it["gold"] not in range(4):
                    raise ValueError(f"{it['id']}: the question fields are not as planned")
            s = signals2(items, PROMPTS[m])
            report[f"{d}, {m}"] = {
                "questions": len(items), "median letter probability": float(np.median(s["letter_mass"])),
                **{f"{a} arm": {"median digit probability": digit_medians(arm),
                                "control gap": float(gold_gap(arm["control"], s["gold"]).mean())}
                   for a, arm in s.get("arms", {}).items()}}
    print(json.dumps(report, indent=1))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", type=Path, default=STUDY2 / "results")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="smoke files: verify the format, show no agreement")
    mode.add_argument("--stopped-run", action="store_true", help="a run stopped for good (section 11; a deviation)")
    a = ap.parse_args(argv)
    return check(a.files) if a.check else full(a.files, a.out, a.stopped_run)


if __name__ == "__main__":
    main()

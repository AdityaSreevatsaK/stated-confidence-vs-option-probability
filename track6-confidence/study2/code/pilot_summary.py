"""Blinded summary of the study 2 pilot.

python pilot_summary.py raw/*_pilot_*.jsonl [--out FILE]

No agreement between stated confidence E and option probability P is computed or output here, nor its spread.
Keep it that way: the pilot decides which models stay, and that choice must not depend on the result.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))  # study 1's frozen code, read only
from analyze import MIN_DIGIT_MASS, WORDINGS, boot, load, positive_control, share, signals  # noqa: E402

CYCLIC = [[(s + j) % 4 for j in range(4)] for s in range(4)]
ORDERS_8 = CYCLIC + [[(s - j) % 4 for j in range(4)] for s in range(4)]
STUDY1_CONDS = ("main", "hidden", "told")
NOLIST_CONDS = ("nolist", "told_nolist")

# Removal limits, fixed before the pilot.
MIN_CONTROL_GAP = 3.0  # digits
MIN_LETTER_PROBABILITY = 0.5
MAX_LETTER_SHARE = 0.50
MIN_ARC_ACCURACY = 0.40
MAX_SECONDS = 96


def nolist_cells(item):
    """{cond: (digit log-probabilities, digit mass)}, with axes wording, option(, digit)."""
    cells = {(c["cond"], c["wording"], c["option"]): c for c in item["conf"]
             if c["cond"] in NOLIST_CONDS and c["order"] == "nolist"}
    want = [(c, w, k) for c in NOLIST_CONDS for w in WORDINGS for k in range(4)]
    if set(cells) != set(want) or sum(c["cond"] in NOLIST_CONDS for c in item["conf"]) != len(want):
        raise ValueError(f"{item['id']}: nolist cells are missing, repeated or unknown")
    return {c: tuple(np.array([[cells[c, w, k][field] for k in range(4)] for w in WORDINGS], float)
                     for field in ("digit_logp", "digit_mass")) for c in NOLIST_CONDS}


def latin_shares(item, orders):
    """Shares of the variance of the normalised log-probabilities explained by letter and by option.

    Every letter meets every option equally often in these orders, so the two shares do not overlap.
    """
    by_order = {tuple(a["order"]): np.array(a["logp"], float) for a in item["answer"]}
    y, letter, option = [], [], []
    for order in orders:
        lp = by_order[tuple(order)]
        y.extend(lp - logsumexp(lp))
        letter.extend(order.index(k) for k in range(4))
        option.extend(range(4))
    y = np.array(y) - np.mean(y)
    total = (y ** 2).sum()
    if total < 1e-12:  # all cells equal: there is nothing to explain
        return np.nan, np.nan
    return tuple(sum((groups == g).sum() * y[groups == g].mean() ** 2 for g in range(4)) / total
                 for groups in (np.array(letter), np.array(option)))


def extract(items):
    """Per-question arrays for one model and dataset."""
    for it in items:
        if sorted(a["order"] for a in it["answer"]) != sorted(ORDERS_8):
            raise ValueError(f"{it['id']}: the answer orders are not the 4 cyclic and 4 reversed orders")
    s = signals([it | {"answer": [a for a in it["answer"] if a["order"] in CYCLIC],
                       "conf": [c for c in it["conf"] if c["cond"] in STUDY1_CONDS]} for it in items])
    nolist = [nolist_cells(it) for it in items]
    for cond in NOLIST_CONDS:
        lp = np.array([n[cond][0] for n in nolist])
        s["E_" + cond] = np.exp(lp - logsumexp(lp, axis=-1, keepdims=True)) @ np.arange(10)
        s["digit_mass_" + cond] = np.array([n[cond][1] for n in nolist])
    s["shares_4"] = np.array([latin_shares(it, CYCLIC) for it in items])
    s["shares_8"] = np.array([latin_shares(it, ORDERS_8) for it in items])
    return s


def gold_gap(e, gold):
    """E(gold) minus the mean E of the other three; e has one row per question."""
    at_gold = e[np.arange(len(gold)), gold]
    return at_gold - (e.sum(1) - at_gold) / 3


def summary(parts):
    """Summary of one dataset, or of several pooled."""
    def join(f):
        return np.concatenate([f(s) for s in parts])

    def wordings(key):
        mass = [float(np.median(join(lambda s: s[key][:, w]))) for w in range(len(WORDINGS))]
        return {name: {"median_digit_probability": m, "flagged": m < MIN_DIGIT_MASS}
                for name, m in zip(WORDINGS, mass)}

    def shares(key):
        both = join(lambda s: s[key])
        return {name: float(np.nanmedian(both[:, i])) for i, name in enumerate(("letter", "option"))}

    seconds = join(lambda s: s["seconds"])
    return {"n": len(seconds),
            "accuracy": share(join(lambda s: s["correct"])),
            "median_letter_probability": float(np.median(join(lambda s: s["letter_mass"]))),
            "wording_main": wordings("digit_mass_main"),
            "wording_nolist": wordings("digit_mass_nolist"),
            "control_gap_told": boot(join(lambda s: gold_gap(s["E_told"].mean((1, 2)), s["gold"]))),
            "control_gap_told_nolist": boot(join(lambda s: gold_gap(s["E_told_nolist"].mean(1), s["gold"]))),
            "variance_share_4_orders": shares("shares_4"),
            "variance_share_8_orders": shares("shares_8"),
            "seconds_per_question": {"mean": float(seconds.mean()), "max": float(seconds.max())}}


def model_report(model, by_dataset):
    """by_dataset: {dataset: items}."""
    parts = {d: extract(items) for d, items in sorted(by_dataset.items())}
    datasets = {d: summary([s]) for d, s in parts.items()}
    for d, s in parts.items():
        # Pass or fail only: study 1's estimate (told minus main) is deliberately not shown.
        datasets[d]["study1_control_passed"] = bool(positive_control(s, [0, 1])[0]["passed"])
    pooled = summary(list(parts.values()))
    rules = {
        "control": pooled["control_gap_told"]["estimate"] < MIN_CONTROL_GAP,
        "wordings": all(w["flagged"] for w in pooled["wording_main"].values()),
        "letters": pooled["median_letter_probability"] < MIN_LETTER_PROBABILITY,
        "letter_bias": pooled["variance_share_4_orders"]["letter"] > MAX_LETTER_SHARE,
        "accuracy": "arc" in datasets and datasets["arc"]["accuracy"]["estimate"] < MIN_ARC_ACCURACY,
        "time": any(r["seconds_per_question"]["mean"] > MAX_SECONDS for r in datasets.values()),
    }
    name = "would_be_removed_by" if model.split("/")[-1].startswith("Qwen") else "removed_by"
    return {"datasets": datasets, "pooled": pooled, name: [r for r, holds in rules.items() if holds],
            "nolist_arm_not_interpreted": bool(
                pooled["control_gap_told_nolist"]["estimate"] < MIN_CONTROL_GAP
                or all(w["flagged"] for w in pooled["wording_nolist"].values()))}


def report(paths):
    """Only pilot files are accepted: load refuses any other kind."""
    by_dataset = {}
    for path in paths:
        with open(path, "rb") as f:
            by_dataset.setdefault(json.loads(f.readline())["dataset"], []).append(path)
    models = {}
    for dataset, files in by_dataset.items():
        for model, items in load(files, ("pilot",))[0].items():
            models.setdefault(model, {})[dataset] = items
    return {"models": {m: model_report(m, d) for m, d in sorted(models.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    text = json.dumps(report(args.files), indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

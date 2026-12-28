"""EXPLORATORY analyses made after the paper reviews of 2026-12-26 (review 1: P1, P3, P4; review 2: M2, M4).

Not in plan.md; they decide nothing.

python code/exploratory_review.py    (writes results/exploratory_review.json)
"""
import glob
import json

import numpy as np
from scipy.special import logsumexp

import analyze as A

groups, _, metas = A.load(sorted(glob.glob(str(A.TRACK / "raw/*_full_*.jsonl"))), ("full",))
A.check_provenance(metas)
groups, _ = A.check_complete(groups)
S = {m: A.signals(items) for m, items in groups.items()}
letter = (np.arange(4) - np.arange(4)[:, None]) % 4  # [order, option] -> letter
QWEN = [m for m in S if m.startswith("Qwen")]
HALVINGS = {"1+3 v 2+4": ([0, 2], [1, 3]), "1+2 v 3+4": ([0, 1], [2, 3]), "1+4 v 2+3": ([0, 3], [1, 2])}
out = {"note": "exploratory, made after the paper review"}


def three_options(m, left_out):
    """tau of m's E over the 3 options that remain, with its own P, with that of the other Qwen model, and the paired difference."""
    kept = np.array([[k for k in range(4) if k != o] for o in left_out])
    other = next(o for o in QWEN if o != m)
    assert (S[m]["id"] == S[other]["id"]).all() and (S[m]["options"] == S[other]["options"]).all()
    e = np.take_along_axis(S[m]["E_main"].mean((1, 2)), kept, 1)
    own, sibling = (A.tau_b(e, np.take_along_axis(S[o]["logP"], kept, 1), A.TIE_E, A.TIE_P) for o in (m, other))
    return {"own P": A.boot(own), "P of the other Qwen model": A.boot(sibling), "own minus other": A.boot(own - sibling)}


for m, s in S.items():
    e = s["E_main"].mean((1, 2))
    y = s["logp"] - s["logp"].mean((1, 2), keepdims=True)  # normalised log-probabilities, centred per question
    total = (y ** 2).sum((1, 2))
    by_letter = np.stack([y[:, letter == k].mean(1) for k in range(4)], 1)
    by_option = y.mean(1)
    clean = s["logp"] - by_letter[:, letter]  # this question's own letter effect removed (in-sample)
    top = np.stack([letter[k][s["logp"][:, k].argmax(1)] for k in range(4)], 1)
    top_option = s["logp"].argmax(2)

    def split(lp, a, b):
        return A.boot(A.tau_b(logsumexp(lp[:, a], axis=1), logsumexp(lp[:, b], axis=1), A.TIE_P, A.TIE_P))
    only_letter = np.broadcast_to(by_letter[:, letter], s["logp"].shape)
    gold = s["gold"][:, None]
    told, main = s["E_told"].mean((1, 2)), s["E_main"][:, :, 0].mean(1)  # base order
    at = lambda x: float(np.take_along_axis(x, gold, 1).mean())
    others = lambda x: float(((x.sum(1) - np.take_along_axis(x, gold, 1)[:, 0]) / 3).mean())
    position = {}
    for j, order in enumerate(A.ORDERS["main"]):
        shown = np.arange(4) if order == "base" else np.arange(4)[::-1]  # position of each option in the list
        position[order] = A.boot(A.tau_b(s["E_main"][:, :, j].mean(1), np.broadcast_to(shown, e.shape), A.TIE_E, A.EXACT))
    out[m] = {
        "tau(E, P of a model)": {o: A.boot(A.tau_b(e, t["logP"], A.TIE_E, A.TIE_P)) for o, t in S.items()},
        "median share of variance of log P: letter": float(np.median(4 * (by_letter ** 2).sum(1) / total)),
        "median share of variance of log P: option": float(np.median(4 * (by_option ** 2).sum(1) / total)),
        "share of questions, same letter first in all 4 orders": float((top == top[:, :1]).all(1).mean()),
        "share of questions, same option first in all 4 orders": float((top_option == top_option[:, :1]).all(1).mean()),
        "split-half tau of P": {"orders 1+3 v 2+4": split(s["logp"], [0, 2], [1, 3]), "orders 1+2 v 3+4": split(s["logp"], [0, 1], [2, 3]),
                                "orders 1+4 v 2+3": split(s["logp"], [0, 3], [1, 2]),
                                "1+3 v 2+4, letter effect of each question removed (in-sample)": split(clean, [0, 2], [1, 3]),
                                **{f"{name}, letter effects alone, log scale":
                                   A.boot(A.tau_b(only_letter[:, a].sum(1), only_letter[:, b].sum(1), A.TIE_P, A.TIE_P))
                                   for name, (a, b) in HALVINGS.items()}},
        "tau(E, position in the list), by order": position,
        "mean E, base order": {"told, correct": at(told), "main, correct": at(main), "told, others": others(told), "main, others": others(main)}}
    if m in QWEN:
        out[m]["tau over 3 options, own P or that of the other Qwen model"] = {
            "3 incorrect options": three_options(m, s["gold"]), "3 options other than the model's own top choice": three_options(m, s["chosen"])}
# One worked example: the first sampled question whose tau for the 1.5B model is neither 1 nor -1 and has no ties, with short options.
planned = [it["id"] for it in A.data.load_sample("full")[0]]
s, items = S["Qwen2.5-1.5B-Instruct"], {it["id"]: it for it in groups["Qwen2.5-1.5B-Instruct"]}
row = {q: i for i, q in enumerate(s["id"])}
tau = A.tau_b(s["E_main"].mean((1, 2)), s["logP"], A.TIE_E, A.TIE_P)
for q in planned:
    i, it = row[q], items[q]
    if len(it["question"]) < 110 and max(map(len, it["options"])) < 28 and abs(tau[i] - 2 / 3) < 1e-6:
        out["worked example"] = {"id": q, "question": it["question"], "options": it["options"], "gold": it["gold"],
                                 "E": s["E_main"].mean((1, 2))[i].tolist(), "P": np.exp(s["logP"][i]).tolist(), "tau": float(tau[i])}
        break
(A.TRACK / "results/exploratory_review.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def show(x, path=""):
    if isinstance(x, dict) and "estimate" in x:
        print(f"{path}: {x['estimate']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}] n={x['n']} undef={x['undefined']}")
    elif isinstance(x, dict):
        for k, v in x.items():
            show(v, f"{path} / {k}")
    else:
        print(f"{path}: {x}")


show(out)

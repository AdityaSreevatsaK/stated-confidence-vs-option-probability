"""EXPLORATORY analyses, chosen after the full-study results were seen. They are not in plan.md and decide nothing.

python code/exploratory.py    (writes results/exploratory.json)
1. tau over the 3 options left when the top choice is correct: leaves out the correct option and the model's pick at once.
2. Letter preference: mean probability of each letter A-D over all questions and orders (each option has every letter once).
3. The split-half tau of P that letter preference alone would give, and P's split-half tau after removing it.
4. tau of one single most likely digit per option (one prompt set, as a user would see), undefined as 0.
"""
import glob
import json

import numpy as np
from scipy.special import logsumexp

import analyze as A

files = sorted(glob.glob(str(A.TRACK / "raw/*_full_*.jsonl")))
groups, _, metas = A.load(files, ("full",))
A.check_provenance(metas)
groups, _ = A.check_complete(groups)
out = {"note": "exploratory, chosen after the results were seen"}
for m, items in groups.items():
    s = A.signals(items)
    e, p, q = s["E_main"].mean((1, 2)), s["logP"], s["correct"]
    keep = np.array([[k for k in range(4) if k != o] for o in s["chosen"]])
    tau = A.tau_b(np.take_along_axis(e, keep, 1), np.take_along_axis(p, keep, 1), A.TIE_E, A.TIE_P)
    # logp[question, shift, option]; the letter of an option under a shift is (option - shift) mod 4.
    letter = (np.arange(4) - np.arange(4)[:, None]) % 4
    probs = np.exp(s["logp"])
    share = [float(probs[:, letter == k].mean()) for k in range(4)]
    centred = s["logp"] - np.array([s["logp"][:, letter == k].mean() for k in range(4)])[letter]
    centred = centred - logsumexp(centred, axis=-1, keepdims=True)

    def split(lp):
        halves = [logsumexp(lp[:, k], axis=1) for k in ([0, 2], [1, 3])]
        return A.boot(A.tau_b(*halves, A.TIE_P, A.TIE_P))
    single = {f"{w}, {o}": A.boot(np.nan_to_num(A.tau_b(s["greedy"][:, i, j], p, A.EXACT, A.TIE_P)))
              | {"share undefined": float(np.isnan(A.tau_b(s["greedy"][:, i, j], p, A.EXACT, A.TIE_P)).mean())}
              for i, w in enumerate(A.WORDINGS) for j, o in enumerate(A.ORDERS["main"])}
    out[m] = {"top choice correct: tau over the 3 other options": A.boot(tau[q]),
              "top choice wrong: tau over the 3 options other than the top choice": A.boot(tau[~q]),
              "mean probability of letters A-D": share,
              "share of prompts whose top letter is A-D": np.bincount(
                  np.array([letter[k][s["logp"][:, k].argmax(1)] for k in range(4)]).ravel(), minlength=4).__truediv__(4 * len(q)).tolist(),
              "split-half tau of P": split(s["logp"]), "split-half tau of P, mean letter effect removed": split(centred),
              "accuracy, mean letter effect removed": A.share(logsumexp(centred, axis=1).argmax(1) == s["gold"]),
              "one prompt, most likely digit: tau with P, undefined as 0": single}
(A.TRACK / "results/exploratory.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1))

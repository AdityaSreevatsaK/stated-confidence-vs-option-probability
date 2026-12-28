r"""Study 2: study 1's run.py with 8 answer orders, prompts without the option list, and the samples of data2.py.

Study 1's code is frozen, so its modules are imported and patched here instead of edited. Run from ai-studies/:

python -m shared.heavyjob ./track6-confidence/.venv/Scripts/python.exe track6-confidence/study2/code/run2.py \
    --kind smoke --data mmlu --model Qwen2.5-0.5B-Instruct
"""
import argparse
import hashlib
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

CODE = Path(__file__).resolve().parent
STUDY2 = CODE.parent
sys.path.insert(0, str(STUDY2.parent / "code"))

import torch

import data
import data2
import prompts
import run
from shared.runlog import RunLog

ANSWERS_ONLY = "Qwen2.5-0.5B-Instruct"  # outside the pilot: only its option probabilities are used
MODELS = ("Qwen2.5-1.5B-Instruct", ANSWERS_ONLY)  # outside the pilot
ORDERS_8 = prompts.CYCLIC + [order[::-1] for order in prompts.CYCLIC]
NOLIST = ("nolist", "told_nolist")
CACHE_TOLERANCE = 0.001
# The prompts of the cache check: positions in CYCLIC, and (cond, order, wording, option).
CHECKED_ANSWERS = (0, 7)
CHECKED_CONF = (("main", "rev", "confident", 1), ("hidden", "none", "probability", 2),
                ("nolist", "nolist", "confident", 3), ("told_nolist", "nolist", "probability", 0))

study1 = SimpleNamespace(specs=prompts.confidence_specs, text=prompts.confidence_text, record=run.record)


def confidence_specs():
    return study1.specs() + [(cond, "nolist", wording, option)
                             for cond in NOLIST for wording in prompts.WORDINGS for option in range(4)]


def confidence_text(item, cond, order, wording, option):
    if cond not in NOLIST:
        return study1.text(item, cond, order, wording, option)
    lines = [f"Question: {item['question']}"]
    if cond == "told_nolist":
        lines.append(f"The correct answer is: {item['options'][item['gold']]}")
    return "\n".join([*lines, f"Proposed answer: {item['options'][option]}", prompts.WORDINGS[wording]])


def question_logprobs(scorer, header, tokenizer, item):
    """run.question_logprobs with one more group of prompts, "nolist"."""
    specs = prompts.confidence_specs()
    answer = [prompts.encode(tokenizer, prompts.answer_text(item, order)) for order in prompts.CYCLIC]
    conf = [prompts.encode(tokenizer, prompts.confidence_text(item, *s)) for s in specs]
    shown = answer + [ids for ids, s in zip(conf, specs) if s[0] != "hidden"]
    question = scorer.extend(header, run.common_prefix(shown))
    answer_lp = scorer.logprobs(question, answer)
    conf_lp = [None] * len(specs)
    for order in ("base", "rev", "none", "nolist"):
        members = [i for i, s in enumerate(specs) if s[1] == order]
        if not members:  # answer prompts only
            continue
        lines = scorer.logprobs(header if order == "none" else question, [conf[i] for i in members])
        for i, line in zip(members, lines):
            conf_lp[i] = line
    return answer_lp, specs, conf_lp


@torch.inference_mode()
def check_cache(scorer, tokenizer, item, letter_ids, digit_ids, result):
    """Stop unless the recorded values match the full model run on one whole prompt at a time, without a cache."""
    def uncached(text, ids):
        tokens = torch.tensor([prompts.encode(tokenizer, text)])
        return scorer.model(input_ids=tokens, use_cache=False).logits[0, -1].float().log_softmax(-1)[ids].tolist()

    pairs = []
    for i in CHECKED_ANSWERS:
        order = prompts.CYCLIC[i]
        by_letter = uncached(prompts.answer_text(item, order), letter_ids)
        pairs += zip([by_letter[order.index(o)] for o in range(4)], result["answer"][i]["logp"])
    specs = prompts.confidence_specs()
    for spec in CHECKED_CONF if specs else ():
        pairs += zip(uncached(prompts.confidence_text(item, *spec), digit_ids),
                     result["conf"][specs.index(spec)]["digit_logp"])
    largest = max(abs(a - b) for a, b in pairs)
    print(f"cache check: largest difference {largest:.2g}", flush=True)
    if not largest <= CACHE_TOLERANCE:  # also stops on NaN
        sys.exit(f"cache check failed: the difference is above {CACHE_TOLERANCE}")


class Recorder:
    """run.record, with the cache check on the first question."""
    checked = False

    def __call__(self, scorer, header, tokenizer, item, letter_ids, digit_ids):
        result = study1.record(scorer, header, tokenizer, item, letter_ids, digit_ids)
        if not self.checked:
            check_cache(scorer, tokenizer, item, letter_ids, digit_ids, result)
            self.checked = True
        return result


def load_part(dataset, part, skip, kind):
    """The questions of one half of the sample (all without a part), without the first `skip` of them."""
    items, counts = data2.load_sample(dataset, kind)
    half = len(items) // 2
    start, stop = {None: (0, len(items)), 1: (0, half), 2: (half, len(items))}[part]
    if not 0 <= skip < stop - start:
        sys.exit(f"--skip must be from 0 to {stop - start - 1} here")
    print(f"{dataset} {kind}: questions {start + skip + 1} to {stop} of {len(items)}", flush=True)
    return items[start + skip:stop], counts


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--kind", required=True, choices=data.KINDS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, choices=data2.SAMPLES)
    parser.add_argument("--part", type=int, choices=(1, 2), help="only this half of the sample")
    parser.add_argument("--skip", type=int, default=0, help="leave out the first K questions of the part")
    args, rest = parser.parse_known_args()
    if args.kind != "pilot" and args.model not in MODELS:
        parser.error(f"--kind {args.kind} takes only these models: {', '.join(MODELS)}")
    sys.argv[1:] = ["--kind", args.kind, "--model", args.model, *rest]
    answers_only = args.kind != "pilot" and args.model == ANSWERS_ONLY

    run.TRACK = STUDY2  # so a full run needs study 2's own frozen plan
    prompts.CYCLIC = ORDERS_8
    prompts.confidence_specs = list if answers_only else confidence_specs  # list() is empty: no confidence prompts
    prompts.confidence_text = confidence_text
    run.question_logprobs, run.record = question_logprobs, Recorder()
    run.data = SimpleNamespace(KINDS=data.KINDS, SEED=data.SEED, print_counts=data.print_counts,
                               load_sample=partial(load_part, args.data, args.part, args.skip))
    code = b"".join((CODE / f).read_bytes() for f in ("data2.py", "run2.py"))
    run.RunLog = partial(RunLog, study="study2", dataset=args.data, part=args.part, skip=args.skip,
                         prompts="answers only" if answers_only else "all",
                         study2_code_sha256=hashlib.sha256(code).hexdigest())
    run.main()


if __name__ == "__main__":
    main()

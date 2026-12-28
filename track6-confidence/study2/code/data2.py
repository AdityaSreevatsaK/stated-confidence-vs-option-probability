"""Study 2's samples (plan.md, section 3). Needs pandas only, so that the analysis can import it without torch."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))

import pandas as pd

import data

ARC_FULL = 200  # per config, after the first 200 of the same shuffles, which are study 1's
MMLU = data.ARC.parent / "mmlu"
MMLU_KINDS = {"full": ("test", 400), "pilot": ("validation", 40), "smoke": ("dev", 4)}  # split, questions
SKIPPED = "skipped, text also in ARC"


def text(question):
    return " ".join(question.split())


def arc_texts():
    """The question text of every row of the six ARC files, also of the excluded ones."""
    return {text(q) for config in data.CONFIGS for split in ("test", "train", "validation")
            for q in pd.read_parquet(data.ARC / f"{config}-{split}.parquet")["question"]}


def arc_sample(kind):
    if kind != "full":
        return data.load_sample(kind)
    items, counts = data.load_eligible()
    picks = []
    for config in data.CONFIGS:
        pool = items[config, "test"]
        random.Random(f"{data.SEED}-{config}-test").shuffle(pool)  # as in data.load_sample
        if len(pool) < 2 * ARC_FULL:
            raise ValueError(f"{config} test: only {len(pool)} eligible questions")
        picks.append(pool[ARC_FULL:2 * ARC_FULL])
    return [item for pair in zip(*picks) for item in pair], counts


def mmlu_eligible():
    """As data.load_eligible. Test is read first, so no pilot question can be in the full study."""
    items, counts, seen = {}, Counter(), set()
    for split in ("test", "validation", "dev"):
        kept = items[split] = []
        for index, row in enumerate(pd.read_parquet(MMLU / f"{split}.parquet").itertuples()):
            options, gold = [text(o) for o in row.choices], int(row.answer)
            reason = data.exclusion(options, "ABCD", "ABCD"[gold], text(row.question) in seen)
            counts["MMLU", split, reason or "eligible"] += 1
            if reason:
                continue
            seen.add(text(row.question))
            qid = f"mmlu-{split}-{index}"
            base, gold = data.shuffled(options, gold, qid)
            kept.append({"id": qid, "config": "MMLU", "split": split, "subject": row.subject,
                         "question": row.question.strip(), "options": base, "gold": gold})
    return items, counts


def mmlu_sample(kind):
    """The full sample skips questions that are also in ARC. They still count as eligible."""
    split, n = MMLU_KINDS[kind]
    items, counts = mmlu_eligible()
    pool = items[split]
    random.Random(f"{data.SEED}-MMLU-{split}").shuffle(pool)
    if kind == "full":
        in_arc = arc_texts()
        sample = [item for item in pool if text(item["question"]) not in in_arc][:n]
        counts["MMLU", split, SKIPPED] = pool.index(sample[-1]) + 1 - len(sample)
    else:
        sample = pool[:n]
    if len(sample) < n:
        raise ValueError(f"MMLU {split}: only {len(sample)} eligible questions")
    return sample, counts


def stop_on_overlap(sample, others):
    """Stop if a question id or text is twice in the sample, or also in one of the others ({name: items})."""
    for field, value in (("id", lambda item: item["id"]), ("text", lambda item: text(item["question"]))):
        own = {value(item) for item in sample}
        if len(own) < len(sample):
            raise ValueError(f"the sample holds the same question {field} twice")
        for name, items in others.items():
            if shared := own & {value(item) for item in items}:
                raise ValueError(f"question {field} shared with {name}: {sorted(shared)[:3]}")


SAMPLES = {"arc": arc_sample, "mmlu": mmlu_sample}


def load_sample(dataset, kind):
    """The questions in sampling order, and the exclusion counts."""
    sample, counts = SAMPLES[dataset](kind)
    if kind == "full":
        others = {f"{name} {k}": load(k)[0] for name, load in SAMPLES.items() for k in ("pilot", "smoke")}
        others["study 1"] = data.load_sample("full")[0]
        other = "mmlu" if dataset == "arc" else "arc"
        others[f"{other} full"] = SAMPLES[other]("full")[0]
        stop_on_overlap(sample, others)
        if dataset == "mmlu" and (shared := {text(item["question"]) for item in sample} & arc_texts()):
            raise ValueError(f"question text also in ARC: {sorted(shared)[:3]}")
    return sample, counts

"""ARC questions: exclusions, sampling and base option order (plan.md, section 2)."""
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ARC = Path(__file__).resolve().parents[2] / "models" / "ai2_arc"
SEED = 20261225
CONFIGS = ("ARC-Easy", "ARC-Challenge")
KINDS = {"full": ("test", 200), "pilot": ("train", 20), "smoke": ("validation", 4)}  # split, questions per config

REFERS_TO_OPTIONS = re.compile(
    r"\b(all|none|both|neither|either|any)\b.{0,12}\b(above|these|those|them|options|choices|answers)\b"
    r"|^\W*(both |either |neither )?[A-D1-4],? (and|or|nor|&) [A-D1-4]( are correct)?\W*$"
    r"|^\W*(both|neither|either|all|none)\W*$", re.IGNORECASE)


def exclusion(options, labels, key, question_seen):
    """The first reason that applies, or None. Options are compared with case: "Rr" and "RR" are different answers."""
    if len(options) != 4:
        return "not four options"
    if list(labels).count(key) != 1:
        return "no valid key"
    if len(set(options)) < 4:
        return "options with the same text"
    if any(REFERS_TO_OPTIONS.search(o) for o in options):
        return "option refers to other options"
    if question_seen:
        return "repeated question text"
    return None


def shuffled(options, gold, qid):
    """Base order of the options, and the new index of the gold option."""
    order = list(range(4))
    random.Random(f"{SEED}-{qid}").shuffle(order)
    return [options[i] for i in order], order.index(gold)


def load_eligible():
    """All eligible questions as {(config, split): [item]}, and the exclusion counts.

    A repeated question is kept once. The test split is read first, so no pilot or smoke question is also in the full study.
    """
    items, counts, seen = {}, Counter(), set()
    for split in ("test", "train", "validation"):
        for config in CONFIGS:
            kept = items[config, split] = []
            for row in pd.read_parquet(ARC / f"{config}-{split}.parquet").sort_values("id").itertuples():
                options = [" ".join(t.split()) for t in row.choices["text"]]
                labels, question = list(row.choices["label"]), row.question.strip()
                text = " ".join(question.split())
                reason = exclusion(options, labels, row.answerKey, text in seen)
                counts[config, split, reason or "eligible"] += 1
                if reason:
                    continue
                seen.add(text)
                base, gold = shuffled(options, labels.index(row.answerKey), row.id)
                kept.append({"id": row.id, "config": config, "split": split, "question": question,
                             "options": base, "gold": gold})
    return items, counts


def load_sample(kind):
    """The sample, alternating Easy and Challenge so that its first 100 questions hold 50 of each."""
    split, n = KINDS[kind]
    items, counts = load_eligible()
    picks = []
    for config in CONFIGS:
        pool = items[config, split]
        random.Random(f"{SEED}-{config}-{split}").shuffle(pool)
        if len(pool) < n:
            raise ValueError(f"{config} {split}: only {len(pool)} eligible questions")
        picks.append(pool[:n])
    return [item for pair in zip(*picks) for item in pair], counts


def print_counts(counts):
    for (config, split, reason), n in sorted(counts.items()):
        print(f"{config:14} {split:11} {reason:31} {n}")


if __name__ == "__main__":
    print_counts(load_eligible()[1])

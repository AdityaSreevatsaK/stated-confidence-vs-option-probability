"""Counts of questions that Appendix B of the paper gives and no result file holds. Reads the question files only.

python sample_counts.py    (reproduce.py runs it too; the exit code is 0 only if every count is the one in the paper)
"""
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "track6-confidence/code"), str(HERE / "track6-confidence/study2/code")]

import data  # noqa: E402
import data2  # noqa: E402

arc = data.load_eligible()[1]
sample, mmlu = data2.mmlu_sample("full")
subjects = Counter(item["subject"] for item in sample)
counts = {  # name: (counted here, value in the paper)
    "ARC questions, all splits": (sum(arc.values()), 7787),
    "ARC questions, eligible": (sum(n for (*_, reason), n in arc.items() if reason == "eligible"), 7715),
    "MMLU test questions, eligible": (mmlu["MMLU", "test", "eligible"], 13178),
    "MMLU subjects in the test split": (data2.pd.read_parquet(data2.MMLU / "test.parquet")["subject"].nunique(), 57),
    "MMLU subjects in the sample": (len(subjects), 56),
    "MMLU sample, professional law": (subjects["professional_law"], 50)}
for name, (here, paper) in counts.items():
    print(f"{name}: {here}, paper {paper}")
sys.exit(any(here != paper for here, paper in counts.values()))

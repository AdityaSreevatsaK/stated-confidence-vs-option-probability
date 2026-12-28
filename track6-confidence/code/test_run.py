"""From ai-studies/: python -m shared.heavyjob ./track6-confidence/.venv/Scripts/python.exe track6-confidence/code/test_run.py"""
import json
import re
import tempfile
import unittest
from pathlib import Path

import torch

import data
import prompts
import run

ITEM = {"question": "Q?", "options": ["w", "x", "y", "z"], "gold": 2}


class Prompts(unittest.TestCase):
    def test_text_matches_plan(self):
        plan = (run.TRACK / "plan.md").read_text(encoding="utf-8")
        answer, conf = re.findall(r"```\n(Question: .*?)\n```", plan, re.S)
        wordings = dict(re.findall(r"^- `(confident|probability)`: (.*)$", plan, re.M))
        self.assertEqual(prompts.WORDINGS, wordings)

        def fill(template, options, **fields):
            for o in options:
                template = template.replace("{option}", o, 1)
            for name, value in fields.items():
                template = template.replace("{" + name + "}", value)
            return template

        self.assertEqual(prompts.answer_text(ITEM, [1, 2, 3, 0]), fill(answer, "xyzw", question="Q?"))
        for name, wording in wordings.items():
            fields = {"question": "Q?", "proposed option": "x", "wording": wording}
            main = fill(conf, "wxyz", **fields)
            self.assertEqual(prompts.confidence_text(ITEM, "main", "base", name, 1), main)
            self.assertEqual(prompts.confidence_text(ITEM, "main", "rev", name, 1), fill(conf, "zyxw", **fields))
            self.assertEqual(prompts.confidence_text(ITEM, "told", "base", name, 1),
                             main.replace("Proposed", "The correct answer is: y\nProposed", 1))
            self.assertEqual(prompts.confidence_text(ITEM, "hidden", "none", name, 1),
                             f"Question: [not shown]\nProposed answer: x\n{wording}")


class Data(unittest.TestCase):
    def test_exclusions(self):
        def reason(options, key="A", seen=False):
            return data.exclusion(options, "ABCDE"[:len(options)], key, seen)
        self.assertIsNone(reason(["RR", "Rr", "rr", "Both are soft."]))
        self.assertIsNone(reason(["Students 1 and 3", "below these", "c", "d"]))
        self.assertEqual(reason(["a", "b", "c"]), "not four options")
        self.assertEqual(reason(["a", "b", "c", "d"], key="E"), "no valid key")
        self.assertEqual(reason(["a", "b", "c", "a"]), "options with the same text")
        for text in ("all of the above", "None of these", "both A and B", "Neither"):
            self.assertEqual(reason(["a", "b", "c", text]), "option refers to other options", text)
        self.assertEqual(reason(["a", "b", "c", "d"], seen=True), "repeated question text")

    @unittest.skipUnless(data.ARC.exists(), "ARC not downloaded")
    def test_gold_survives_shuffle_and_samples_do_not_overlap(self):
        source = {}
        for path in data.ARC.glob("*.parquet"):
            for row in data.pd.read_parquet(path).itertuples():
                source[row.id] = row.choices["text"][list(row.choices["label"]).index(row.answerKey)]
        samples = {kind: data.load_sample(kind)[0] for kind in data.KINDS}
        for items in samples.values():
            for item in items:
                self.assertEqual(item["options"][item["gold"]], " ".join(source[item["id"]].split()))
        self.assertEqual({k: len(v) for k, v in samples.items()}, {"full": 400, "pilot": 40, "smoke": 8})
        questions = [item["question"] for items in samples.values() for item in items]
        self.assertEqual(len(set(questions)), 448)


class Resume(unittest.TestCase):
    IDENTITY = {"kind": "full", "model": "m", "revision": "r", "dtype": "fp32", "seed": 1, "code_sha256": "c",
                "plan_sha256": "p"}

    def write(self, folder, name, ids, **changes):
        """A log whose last line was cut off inside the two-byte degree sign."""
        meta = {"type": "meta", **self.IDENTITY, **changes}
        meta["plan"] = {"sha256": meta.pop("plan_sha256"), "frozen_at": "t"}  # as RunLog stores it
        lines = [json.dumps(r) for r in (meta, *({"type": "item", "id": i} for i in ids))]
        cut = '{"type": "item", "id": "9", "question": "5 \u00b0'.encode()[:-1]
        Path(folder, name + ".jsonl").write_bytes("\n".join([*lines, ""]).encode() + cut)

    def test_only_complete_lines_of_the_same_run_count(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "a", "12")
            self.write(d, "b", "3", model="other", revision="other")
            self.write(d, "c", "4", kind="pilot", code_sha256="old")
            self.assertEqual(run.finished_ids(d, self.IDENTITY), {"1", "2"})

    def test_earlier_run_that_differs_stops_the_resume(self):
        for key in ("revision", "dtype", "seed", "code_sha256", "plan_sha256"):
            with self.subTest(key), tempfile.TemporaryDirectory() as d:
                self.write(d, "a", "12")
                self.write(d, "b", "3", **{key: "old"})
                with self.assertRaisesRegex(SystemExit, f"b.jsonl: {key} was old"):
                    run.finished_ids(d, self.IDENTITY)


class Cache(unittest.TestCase):
    def test_cached_batches_equal_plain_prompts(self):
        names = ("SmolLM2-360M-Instruct", "Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct")
        folder = next((run.ROOT / "models" / n for n in names if (run.ROOT / "models" / n / "SOURCE.txt").exists()), None)
        if folder is None:
            self.skipTest("no model downloaded")
        tokenizer, model = run.load(folder, "fp32")
        scorer = run.Scorer(model)
        header = scorer.extend(scorer.ROOT, run.common_prefix([prompts.encode(tokenizer, t) for t in ("Question: a", "b")]))
        first, item = data.load_sample("smoke")[0][:2]
        run.question_logprobs(scorer, header, tokenizer, first)  # must leave the header cache unchanged
        answer_lp, specs, conf_lp = run.question_logprobs(scorer, header, tokenizer, item)
        texts = [prompts.answer_text(item, order) for order in prompts.CYCLIC]
        texts += [prompts.confidence_text(item, *s) for s in specs]
        worst = 0.0
        for text, fast in zip(texts, [*answer_lp, *conf_lp], strict=True):
            with torch.inference_mode():
                ids = torch.tensor([prompts.encode(tokenizer, text)])
                plain = model(ids, use_cache=False).logits[0, -1].float().log_softmax(-1)
            worst = max(worst, (plain - fast).abs().max().item())
        print(f"{folder.name}: largest log-probability difference {worst:.1e} over {len(texts)} prompts")
        self.assertLess(worst, 1e-3)


if __name__ == "__main__":
    unittest.main()

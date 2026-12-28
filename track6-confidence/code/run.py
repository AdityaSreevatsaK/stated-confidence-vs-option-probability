r"""Record answer and confidence probabilities (plan.md, sections 3 and 10). Run from ai-studies/:

python -m shared.heavyjob ./track6-confidence/.venv/Scripts/python.exe track6-confidence/code/run.py \
    --model SmolLM2-360M-Instruct --kind smoke
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from importlib.metadata import version
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
CODE = Path(__file__).resolve().parent
TRACK, ROOT = CODE.parent, CODE.parents[1]
sys.path.append(str(ROOT))

import psutil
import torch
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
except ImportError:
    sys.exit("transformers cannot be imported here: use the venv python, ./track6-confidence/.venv/Scripts/python.exe")

import data
import prompts
from shared.runlog import RunLog

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
PACKAGES = ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub", "numpy", "pandas")


def ram_needed(folder, dtype):
    """Bytes to have free before loading: the weights in `dtype`, plus 1 GB for everything else."""
    size = 0
    for path in folder.glob("*.safetensors"):
        with open(path, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        stored = {t["dtype"] for name, t in header.items() if name != "__metadata__"}
        if not stored <= {"BF16", "F16"}:
            sys.exit(f"{path} holds {sorted(stored)}, but the RAM estimate assumes 16-bit weights")
        size += path.stat().st_size
    return size * (2 if dtype == "fp32" else 1) + 2**30


def load(folder, dtype):
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=True, dtype=DTYPES[dtype])
    return tokenizer, model.eval()


def common_prefix(rows):
    """Longest shared token prefix that leaves every row at least one token to read from."""
    n, limit = 0, min(map(len, rows)) - 1
    while n < limit and all(r[n] == rows[0][n] for r in rows):
        n += 1
    return rows[0][:n]


class Scorer:
    """Next-token log-probabilities. A node is (token ids, their KV cache); nodes are never changed once made."""
    ROOT = ([], None)

    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def _forward(self, node, rows):
        """Run rows after the node. Returns the last real hidden state of each row, and the new KV cache."""
        ids, past = node
        lengths = torch.tensor([len(r) for r in rows])
        batch = torch.zeros(len(rows), int(lengths.max()), dtype=torch.long)
        for i, r in enumerate(rows):
            batch[i, :len(r)] = torch.tensor(r)
        mask = torch.arange(len(ids) + batch.shape[1]) < (len(ids) + lengths)[:, None]
        # DynamicCache grows by concatenation into new tensors, so the node's own tensors stay as they were.
        cache = DynamicCache()
        for layer, (k, v) in enumerate(past or ()):
            cache.update(k.expand(len(rows), -1, -1, -1), v.expand(len(rows), -1, -1, -1), layer)
        out = self.model.model(input_ids=batch, attention_mask=mask.long(), past_key_values=cache, use_cache=True)
        return out.last_hidden_state[torch.arange(len(rows)), lengths - 1], out.past_key_values

    def extend(self, node, ids):
        if ids[:len(node[0])] != node[0]:
            node = self.ROOT  # tokens merged across the boundary: start again rather than alter them
        if len(ids) == len(node[0]):
            return node
        return ids, self._forward(node, [ids[len(node[0]):]])[1].to_legacy_cache()

    def logprobs(self, node, rows):
        """Full-vocabulary log-probabilities of the next token, one line per row."""
        node = self.extend(node, common_prefix(rows))
        hidden, _ = self._forward(node, [r[len(node[0]):] for r in rows])
        with torch.inference_mode():
            return self.model.lm_head(hidden).float().log_softmax(-1)


def question_logprobs(scorer, header, tokenizer, item):
    """Log-probabilities for the four answer prompts and for every confidence prompt, in the order of the specs."""
    specs = prompts.confidence_specs()
    answer = [prompts.encode(tokenizer, prompts.answer_text(item, order)) for order in prompts.CYCLIC]
    conf = [prompts.encode(tokenizer, prompts.confidence_text(item, *s)) for s in specs]
    shown = answer + [ids for ids, s in zip(conf, specs) if s[0] != "hidden"]
    question = scorer.extend(header, common_prefix(shown))
    answer_lp = scorer.logprobs(question, answer)
    conf_lp = [None] * len(specs)
    for order in ("base", "rev", "none"):  # prompts with the same option list share a cache
        members = [i for i, s in enumerate(specs) if s[1] == order]
        lines = scorer.logprobs(header if order == "none" else question, [conf[i] for i in members])
        for i, line in zip(members, lines):
            conf_lp[i] = line
    return answer_lp, specs, conf_lp


def record(scorer, header, tokenizer, item, letter_ids, digit_ids):
    answer_lp, specs, conf_lp = question_logprobs(scorer, header, tokenizer, item)
    answer = []
    for order, line in zip(prompts.CYCLIC, answer_lp):
        lp = line[letter_ids]
        answer.append({"order": order, "logp": [lp[order.index(i)].item() for i in range(4)],
                       "letter_mass": lp.exp().sum().item()})
    conf = []
    for (cond, order, wording, option), line in zip(specs, conf_lp):
        lp = line[digit_ids]
        conf.append({"cond": cond, "order": order, "wording": wording, "option": option, "digit_logp": lp.tolist(),
                     "digit_mass": lp.exp().sum().item(), "greedy_token": tokenizer.decode([line.argmax().item()])})
    lengths = [len(tokenizer(" " + o, add_special_tokens=False).input_ids) for o in item["options"]]
    return {"len_tokens": lengths, "answer": answer, "conf": conf}


def frozen_plan_sha256(track):
    """The frozen plan's hash. RunLog checks this too, but only after the model has been loaded."""
    frozen = track / "plan.frozen.json"
    if not frozen.exists():
        sys.exit(f"a full run needs a frozen plan, but {frozen} does not exist")
    expected = json.loads(frozen.read_text(encoding="utf-8"))["sha256"]
    if hashlib.sha256((track / "plan.md").read_bytes()).hexdigest() != expected:
        sys.exit("plan.md changed after it was frozen, so the full run was not started")
    return expected


def checked_weights(folder, source):
    """The sha256 of each weight file, after comparing it with the text of SOURCE.txt."""
    hashes = {}
    for path in sorted(folder.glob("*.safetensors")):
        with open(path, "rb") as f:
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
        if not re.search(rf"^{hashes[path.name]} [ *]{re.escape(path.name)}$", source, re.M):
            sys.exit(f"{path} has sha256 {hashes[path.name]}, which is not the one in SOURCE.txt")
    return hashes


def finished_ids(raw_dir, identity):
    """Ids already recorded by earlier runs of this kind and model. Stops if one of them differs in `identity`.

    A last line without a newline was cut off by a crash, perhaps inside a character, so lines are split as bytes.
    """
    done, problems = set(), []
    for path in sorted(Path(raw_dir).glob("*.jsonl")):
        lines = path.read_bytes().split(b"\n")[:-1]
        meta = json.loads(lines[0]) if lines else {}
        if any(meta.get(k) != identity[k] for k in ("kind", "model")):
            continue
        meta["plan_sha256"] = (meta.get("plan") or {}).get("sha256")
        problems += [f"  {path.name}: {k} was {meta.get(k)}, now {v}" for k, v in identity.items() if meta.get(k) != v]
        done.update(r["id"] for r in map(json.loads, lines[1:]) if r["type"] == "item")
    if problems:
        sys.exit("\n".join([f"earlier {identity['kind']} runs of {identity['model']} do not match this one, "
                            "so nothing was run:", *problems]))
    return done


class Memory(threading.Thread):
    """Lowest free system RAM seen while running."""
    def __init__(self):
        super().__init__(daemon=True)
        self.min_free = psutil.virtual_memory().available

    def run(self):
        while True:
            self.min_free = min(self.min_free, psutil.virtual_memory().available)
            time.sleep(0.5)


def peak_memory_text():
    """Peak memory of this process. Committed memory is reported only on Windows."""
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return f"{info.peak_wset / 2**30:.1f} GB (committed {info.peak_pagefile / 2**30:.1f} GB)"
    import resource  # Not available on Windows.

    return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB"  # Linux counts in KiB.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder name under ../models")
    ap.add_argument("--kind", required=True, choices=data.KINDS)
    ap.add_argument("--dtype", default="fp32", choices=DTYPES)
    ap.add_argument("--limit", type=int, help="use only the first N sampled questions")
    args = ap.parse_args()

    full = args.kind == "full"
    plan_hash = frozen_plan_sha256(TRACK) if full else None
    folder = ROOT / "models" / args.model
    source = (folder / "SOURCE.txt").read_text(encoding="utf-8")
    revision = re.search(r"revision (\w+)", source).group(1)
    code_hash = hashlib.sha256(
        b"".join((CODE / f).read_bytes() for f in ("data.py", "prompts.py", "run.py"))).hexdigest()
    items, counts = data.load_sample(args.kind)
    data.print_counts(counts)
    log_kind = "test" if args.kind == "smoke" else args.kind
    identity = {"kind": log_kind, "model": args.model, "revision": revision, "dtype": args.dtype,
                "seed": data.SEED, "code_sha256": code_hash, "plan_sha256": plan_hash}
    done = finished_ids(TRACK / "raw", identity) if full else set()
    todo = [item for item in items[:args.limit] if item["id"] not in done]
    print(f"{len(todo)} questions to run, {len(done)} already recorded", flush=True)
    if not todo:
        return
    weights = {"weights_sha256": checked_weights(folder, source)} if full else {}

    cpu_percent = psutil.cpu_percent(interval=1)
    available, need = psutil.virtual_memory().available, ram_needed(folder, args.dtype)
    print(f"available RAM {available / 2**30:.1f} GB, needed {need / 2**30:.1f} GB, system CPU use {cpu_percent:.0f}%",
          flush=True)
    if available < need:
        print("not enough free RAM, so the model was not loaded")
        sys.exit(3)

    memory = Memory()
    memory.start()
    start = time.perf_counter()
    tokenizer, model = load(folder, args.dtype)
    first = items[0]
    letter_ids = prompts.slot_ids(tokenizer, prompts.answer_text(first, prompts.CYCLIC[0]), prompts.LETTERS)
    digit_ids = prompts.slot_ids(
        tokenizer, prompts.confidence_text(first, "main", "base", "confident", 0), prompts.DIGITS)
    scorer = Scorer(model)
    header = scorer.extend(scorer.ROOT, common_prefix([prompts.encode(tokenizer, t) for t in ("Question: a", "b")]))
    print(f"loaded in {time.perf_counter() - start:.0f} s", flush=True)

    log = RunLog(TRACK, f"{args.model}_{args.dtype}", log_kind, data.SEED, model=args.model, revision=revision,
                 dtype=args.dtype, threads=torch.get_num_threads(), packages={p: version(p) for p in PACKAGES},
                 available_ram_at_start=available, cpu_percent_before_load=cpu_percent,
                 code_sha256=code_hash, letter_ids=letter_ids, digit_ids=digit_ids, **weights)
    print(f"writing {log.path}", flush=True)
    total = 0.0
    for n, item in enumerate(todo, 1):
        start = time.perf_counter()
        result = record(scorer, header, tokenizer, item, letter_ids, digit_ids)
        seconds = time.perf_counter() - start
        total += seconds
        log.write({"type": "item", **item, "model": args.model, "seconds": seconds, **result})
        print(f"{n}/{len(todo)}  {seconds:.1f} s, mean {total / n:.1f} s per question", flush=True)
    print(f"peak process RAM {peak_memory_text()}, "
          f"minimum free system RAM {memory.min_free / 2**30:.1f} GB")


if __name__ == "__main__":
    main()

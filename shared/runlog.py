"""Append-only raw logs. A full run is refused unless plan.md is frozen and unchanged."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_plan(track_dir):
    """Record the plan's hash and time. Refuses to replace an earlier freeze."""
    d = Path(track_dir)
    record = {"sha256": _sha(d / "plan.md"), "frozen_at": utcnow()}
    with open(d / "plan.frozen.json", "x", encoding="utf-8") as f:
        json.dump(record, f)
    return record


class RunLog:
    def __init__(self, track_dir, name, kind, seed, **meta):
        if kind not in ("test", "pilot", "full"):
            raise ValueError("kind must be test, pilot or full")
        d, plan = Path(track_dir), None
        if kind == "full":
            plan = json.loads((d / "plan.frozen.json").read_text(encoding="utf-8"))
            if plan["sha256"] != _sha(d / "plan.md"):
                raise RuntimeError("plan.md changed after it was frozen")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.path = d / "raw" / f"{stamp}_{kind}_{name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "x", encoding="utf-8"):
            pass
        self.write({"type": "meta", "kind": kind, "seed": seed, "started": utcnow(), "plan": plan,
                    "python": platform.python_version(), "platform": platform.platform(), **meta})

    def write(self, record):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_run(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

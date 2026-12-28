"""Repeat the analyses of both experiments from the stored records and compare every number with the saved results.

From this folder:  python reproduce.py [--out FOLDER] [--simulations]
No model is run. The unchanged scripts work on a copy inside FOLDER (default: rerun/), which must not exist yet, so the
saved results are never changed. The exit code is 0 only if everything is equal.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK, STUDY2 = Path("track6-confidence"), Path("track6-confidence/study2")
# Results of the study. They are not copied, so a script that fails cannot leave an old file to be compared with itself.
MAIN_RESULTS = [TRACK / "results/summary.json", TRACK / "results/exploratory.json", TRACK / "results/exploratory_review.json",
                STUDY2 / "results/summary2.json", STUDY2 / "pilot.json"]
SIMULATIONS = [TRACK / "results/simulation.json", STUDY2 / "simulation.json"]
TEXT_TABLES = [TRACK / "results/tables.md", STUDY2 / "results/tables2.md"]
# simulation.json holds the SHA-256 of these two result files. It depends on the line endings of the system. Their content is
# compared by itself.
NOT_COMPARED = {"results/summary.json", "results/exploratory_review.json"}
# Table of the paper: the file that make_latex_tables.py or make_latex_tables2.py writes for it.
PAPER_TABLES = {"table-1": "example", "table-3": "main", "table-4": "letters", "table-5": "s2-main", "table-C6": "s2-pilot",
                "table-C7": "s2-gates", "table-D8": "app-consistency", "table-D9": "s2-secondary"}


def check_files():
    """Every file listed in SHA256SUMS.txt must be unchanged."""
    listed = [line.split(" *", 1) for line in (HERE / "SHA256SUMS.txt").read_text("utf-8").splitlines()]
    bad = [name for expected, name in listed
           if not (HERE / name).is_file() or hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected]
    if bad:
        sys.exit("missing, or the SHA-256 differs from SHA256SUMS.txt:\n  " + "\n  ".join(bad))
    print(f"files: {len(listed)} plans, scripts, records and results have the SHA-256 in SHA256SUMS.txt", flush=True)


def copy_inputs(out):
    results = {HERE / path for path in MAIN_RESULTS + SIMULATIONS + TEXT_TABLES}

    def skip(folder, names):
        return [n for n in names if n == "__pycache__" or Path(folder, n) in results]
    for name in ("models/ai2_arc", "models/mmlu", "shared", TRACK):
        shutil.copytree(HERE / name, out / name, ignore=skip)
    shutil.copy(HERE / "sample_counts.py", out)
    # independent_check2.py looks here for the records of the first experiment, to show that no question is shared.
    shutil.copytree(out / TRACK / "raw", out / TRACK / "raw/github-full")


def run(out, *jobs):
    """Run the jobs (name, script, arguments) side by side. What a script prints goes to FOLDER/<name>.txt."""
    started = []
    for name, script, *arguments in jobs:
        log = out / f"{name}.txt"
        with open(log, "w", encoding="utf-8") as f:
            started.append((log, subprocess.Popen(
                [sys.executable, "-X", "utf8", str(out / script), *map(str, arguments)], cwd=out / TRACK, stdout=f,
                stderr=subprocess.STDOUT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})))
        print(f"  {name}", flush=True)
    failed = [log for log, process in started if process.wait()]
    if failed:
        sys.exit("\n".join(f"stopped with an error, see {log}:\n{log.read_text('utf-8')[-1500:]}" for log in failed))


def records(out, summary, folder):
    """The full records in the order in which the saved analysis read them."""
    return [out / folder / source["file"] for source in json.loads((HERE / summary).read_text("utf-8"))["sources"]]


def differences(saved, new, at=""):
    """(place, saved value, new value) for every value that is not exactly equal, and the number of values compared."""
    if isinstance(saved, dict) and isinstance(new, dict):
        pairs = [(saved.get(k, "(missing)"), new.get(k, "(missing)"), f"{at} / {k}") for k in {**saved, **new} if k not in NOT_COMPARED]
    elif isinstance(saved, list) and isinstance(new, list) and len(saved) == len(new):
        pairs = [(a, b, f"{at} [{i}]") for i, (a, b) in enumerate(zip(saved, new))]
    else:
        same = saved == new and isinstance(saved, bool) == isinstance(new, bool)
        return ([] if same else [(at, saved, new)]), 1
    found = [differences(*pair) for pair in pairs]
    return [d for part, _ in found for d in part], sum(n for _, n in found)


def compare_numbers(out, path):
    found, count = differences(*(json.loads((root / path).read_text("utf-8")) for root in (HERE, out)))
    print(f"{path.as_posix()}: {count} values compared, " + (f"{len(found)} DIFFERENT" if found else "equal"))
    for place, a, b in found:
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b))
        print(f"   {place}: saved {a!r}, now {b!r}" + (f", difference {abs(a - b):.2g}" if numbers else ""))
    return not found


def compare_lines(name, saved, new):
    different = [(a, b) for a, b in zip(saved, new) if a != b]
    equal = saved == new and bool(saved)
    print(f"{name}: {len(saved)} lines compared, " + ("equal" if equal else "DIFFERENT"))
    for a, b in different:
        print(f"   saved: {a}\n   now:   {b}")
    return equal


def rows(path):
    return [line.strip() for line in path.read_text("utf-8").splitlines() if "&" in line]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=HERE / "rerun", help="new folder for everything this run writes")
    p.add_argument("--simulations", action="store_true", help="also repeat the simulations on made-up data")
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists():
        p.error(f"{out} exists, delete it or give another --out")
    if any((HERE / name) in (out, *out.parents) for name in ("models", "shared", TRACK)):
        p.error("--out must not be inside models/, shared/ or track6-confidence/")
    check_files()
    begin = time.time()
    copy_inputs(out)

    print("running, at most two scripts at a time:", flush=True)
    code, code2 = TRACK / "code", STUDY2 / "code"
    run(out, ("analyze", code / "analyze.py", "--mode", "full", *records(out, MAIN_RESULTS[0], TRACK / "raw")),
        ("analyze2", code2 / "analyze2.py", *records(out, MAIN_RESULTS[3], STUDY2 / "raw/github-full")))
    run(out, ("exploratory", code / "exploratory.py"), ("exploratory_review", code / "exploratory_review.py"))
    # The only script that reads pilot records. It computes no agreement between E and P.
    run(out, ("pilot_summary", code2 / "pilot_summary.py", *sorted((out / STUDY2 / "raw/github-pilot").glob("*.jsonl")),
              "--out", out / STUDY2 / "pilot.json"),
        ("sample_counts", "sample_counts.py"))
    run(out, ("independent_check", code / "independent_check.py"),
        ("independent_check2", STUDY2 / "check/independent_check2.py", "--compare"))
    run(out, ("figures", code / "figures.py", "--summary", out / MAIN_RESULTS[0], "--out", out / "figures"),
        ("make_latex_tables", code / "make_latex_tables.py"))
    run(out, ("make_latex_tables2", code / "make_latex_tables2.py"))
    if a.simulations:
        run(out, ("simulate", code / "simulate.py"), ("simulate2", code2 / "simulate2.py"))
    print(f"finished in {(time.time() - begin) / 60:.1f} minutes with Python {platform.python_version()}\n")

    equal = [compare_numbers(out, path) for path in MAIN_RESULTS + SIMULATIONS * a.simulations]
    equal += [compare_lines(path.as_posix(), *((root / path).read_text("utf-8").splitlines() for root in (HERE, out)))
              for path in TEXT_TABLES]
    equal += [compare_lines(f"paper-tables/{name}.tex", rows(HERE / f"paper-tables/{name}.tex"),
                            rows(out / TRACK / f"paper/latex/tables/{new}.tex")) for name, new in PAPER_TABLES.items()]
    compared, _, mismatches = (out / "independent_check2.txt").read_text("utf-8").partition("compared: ")[2].partition("mismatches:")
    mismatches = mismatches.split()[0]
    print(f"independent_check2.py: {compared.splitlines()[0]}; mismatches: {mismatches}")
    equal.append(mismatches == "0")
    drawn = (HERE / "paper-tables/figure-1.pdf").read_bytes() == (out / "figures/fig2_comparisons.pdf").read_bytes()
    print("paper-tables/figure-1.pdf:", "byte for byte equal" if drawn else
          "other bytes (another version of matplotlib or fonttools does this): compare it by eye with figures/fig2_comparisons.pdf")
    print("\nRESULT:", "everything is EQUAL to the saved results" if all(equal) and drawn else
          "there are DIFFERENCES, listed above")
    print(f"New results, tables and figures: {out}")
    sys.exit(not (all(equal) and drawn))


if __name__ == "__main__":
    main()

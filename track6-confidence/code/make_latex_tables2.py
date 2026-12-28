"""Write the LaTeX tables of the second experiment from its result files, so that no number is typed by hand.

python code/make_latex_tables2.py    (writes paper/latex/tables/s2-*.tex, one booktabs tabular in each file)
"""
import json
from decimal import ROUND_HALF_UP, Decimal

import make_latex_tables
from make_latex_tables import FULL_SAMPLE, OUT, TRACK, at, cell, counted, escape, group, interval, row

DATASETS = {"arc": "ARC", "mmlu": "MMLU"}
SMALL = "Qwen2.5-0.5B"
MIN_CONTROL_GAP, MAX_LETTER_SHARE = 3.0, 0.50  # the pilot's limits that removed a model (study2/pilot-design.md)
PILOTED = ["SmolLM2-1.7B-Instruct", "OLMo-2-0425-1B-Instruct", "Falcon3-1B-Instruct", "Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct"]
WRAP = r">{\raggedright\arraybackslash}"
ARMS = [("no list", "no-list arm"), ("with list", "list arm")]


def stop(reason):
    raise SystemExit(f"make_latex_tables2.py: {reason}")


def half_up(value, digits):
    """Round the decimal value as it is written in the result file: 0.865 gives 0.87, while Python's format gives 0.86."""
    return Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)


def num(value, digits=3):
    rounded = half_up(value, digits)
    return f"${rounded}$" if rounded < 0 else str(abs(rounded))  # abs: no "-0.000"


make_latex_tables.num = num  # interval, cell and counted look it up there; the first experiment's tables are a separate run


def write(name, columns, header, lines):
    body = [rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule", row(header[0], header[1:]), r"\midrule", *lines,
            r"\bottomrule", r"\end{tabular}"]
    text = "% Written by code/make_latex_tables2.py. Do not edit by hand.\n" + "\n".join(body) + "\n"
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8", newline="\n")


def secondary(*path):
    return at("secondary", *path)


def check(summary):
    """The text states these facts without a condition, so the tables are not written if one of them changes."""
    if summary["deviations"]:
        stop(f"summary2.json has deviations: {summary['deviations']}")
    if set(summary["datasets"]) != set(DATASETS):
        stop(f"summary2.json has the datasets {sorted(summary['datasets'])}, not {sorted(DATASETS)}")
    for key, result in summary["datasets"].items():
        if result["n"] != FULL_SAMPLE:
            stop(f"{key} has {result['n']} questions, not {FULL_SAMPLE}")
        for field in ("decision", "interpretation"):
            if result["primary"][field] != "supported":
                stop(f"the {field} for {key} is '{result['primary'][field]}', not 'supported'")
        failed = [f"{arm}: {gate}" for arm, gates in result["gates"].items() for gate, g in gates.items() if g["passed"] is not True]
        if failed:
            stop(f"gates not passed for {key}: {', '.join(failed)}")


# ---------- tables ----------

def main_table(results):
    one, own, beyond = "1 list arm", "2 own or shared, no-list arm", "3 beyond one favoured option"
    text, checks = "5 answer text alone", "6 checks"
    blocks = [
        [("Accuracy", at("gates", "no-list arm", "accuracy", "value")),
         *((f"Gap with the answer stated, {label} (digits)", at("gates", arm, "control", "value")) for label, arm in ARMS)],
        [(r"\textbf{Tau of $E$ with $P$, no list} (97.5\% interval)", at("primary")),
         ("Decision", at("primary", "decision")),
         ("Tau of $E$ with $P$, with list", secondary(one, "tau(E_list, P)")),
         ("With list minus no list", secondary(one, "list minus no-list")),
         ("Ratio $R$, no list to with list (two prompts each)", at("ratio R"))],
        [("Tau of $E$ with $P$, answer text alone", secondary(text, "tau(E_hidden, P)")),
         ("No list minus answer text alone", secondary(text, "tau(E_nolist, P) minus tau(E_hidden, P)"))],
        [(f"Tau of $E$, no list, with $P$ of {SMALL}", secondary(own, "tau(E, P of the 0.5B model)")),
         (f"Own $P$ minus $P$ of {SMALL}", secondary(own, "own minus the 0.5B model's P"))],
        [("Tau, no list, 3 incorrect options", secondary(beyond, "3 incorrect options", "no-list arm")),
         ("Tau, no list, 3 options other than the top choice", secondary(beyond, "3 options other than the top choice", "no-list arm"))],
        [*((f"Range of $E$ in a question (digits), median, {label}", secondary(checks, "median range of E, digits", arm)) for label, arm in ARMS),
         *(line for label, arm in ARMS for line in (
             (f"Tau of greedy digit with $P$, {label}, defined questions only", secondary(checks, "tau(greedy digit, P)", arm)),
             (f"Share of questions, greedy tau undefined, {label}", secondary(checks, "share of questions with undefined greedy tau", arm))))]]
    lines = []
    for block in blocks:
        lines += [r"\midrule"] * bool(lines) + [row(label, [cell(get(r), 2) for r in results]) for label, get in block]
    write("s2-main", rf"{WRAP}p{{7.2cm}}ll", ["", *DATASETS.values()], lines)


def gates_table(results):
    names = {"control": "Gap with the answer stated (digits)", "letter probability": "Letter probability (median)",
             "letter share": r"Share of variance of log $P$: letter (median)", "accuracy": "Accuracy", "split-half": "Split-half tau of $P$"}
    lines = []
    for arm, title in (("no-list arm", "No-list arm"), ("list arm", "List arm"), ("P of the 0.5B model", f"$P$ of {SMALL}")):
        lines += group(title, 2 + len(results))
        for gate, first in results[0]["gates"][arm].items():
            values = [r["gates"][arm][gate]["value"] for r in results]
            if gate == "digit probability":
                shown = [(f"Digit probability, wording ``{wording}'' (median)", [v[wording] for v in values]) for wording in values[0]]
            else:
                shown = [(names[gate], values)]
            lines += [row(label, [escape(first["limit"]), *map(cell, cells)]) for label, cells in shown]
    write("s2-gates", rf"{WRAP}p{{4.6cm}}{WRAP}p{{3.8cm}}ll", ["", "Limit", *DATASETS.values()], lines)


def secondary_table(results):
    one, own, beyond, split = "1 list arm", "2 own or shared, no-list arm", "3 beyond one favoured option", "4 by top choice, no-list arm"
    checks, stems = "6 checks", "7 questions that need their options"

    def by_top_choice(*path):
        """Planned for MMLU only."""
        return lambda result: secondary(split, *path)(result) if split in result["secondary"] else None
    groups = [
        ("Primary analysis", [(r"Tau, no list, undefined as 0 (97.5\% interval)", at("tau, undefined as 0"))]),
        ("1. List arm", [
            ("Tau with list, base order only", secondary(one, "tau(E_list, P), base order")),
            ("Tau with list, reversed order only", secondary(one, "tau(E_list, P), reversed order")),
            ("Mean of these two taus minus tau with no list", secondary(one, "mean of the single-order list taus minus no-list"))]),
        ("2. Own or shared", [
            (r"Tau of $E$, no list, with own $P$ (95\% interval)", secondary(own, "tau(E, own P)")),
            (f"Split-half tau of $P$ of {SMALL}", secondary(own, "split-half tau of the 0.5B model's P"))]),
        ("3. Beyond one favoured option", [
            ("Tau, with list, 3 incorrect options", secondary(beyond, "3 incorrect options", "list arm")),
            ("Tau, with list, 3 options other than the top choice", secondary(beyond, "3 options other than the top choice", "list arm"))]),
        ("4. By top choice, no list (planned for MMLU only)", [
            *((f"Top choice {side}: tau, {options}", by_top_choice(f"top choice {side}", options)) for side in ("right", "wrong")
              for options in ("4 options", "3 options other than the top choice")),
            ("Top choice wrong: share with $E$ higher for it than for the correct option, ties half",
             by_top_choice("top choice wrong: share E(top choice) > E(correct), ties half"))]),
        ("6. Checks", [
            ("Split-half tau of own $P$, cyclic against reversed orders", secondary(checks, "split-half tau of P")),
            *((f"Tau, {label}, wording ``{wording}'' alone", secondary(checks, f"tau(E, P), wording {wording} alone", arm))
              for label, arm in ARMS for wording in ("confident", "probability")),
            ("Tau between the two wordings of $E$, no list", secondary(checks, "tau between the wordings of E_nolist"))]),
        ("7. Questions that need their options", [
            ("Share of questions with such a text", secondary(stems, "share of questions with such a stem")),
            ("Tau, no list, the other questions", secondary(stems, "tau(E_nolist, P), the other questions"))])]
    lines = [line for title, rows in groups for line in (
        *group(title, 1 + len(results)), *(x for label, get in rows for x in counted(label, [get(r) for r in results])))]
    write("s2-secondary", rf"{WRAP}p{{8cm}}ll", ["", *DATASETS.values()], lines)


def percent(share):
    """Half up, as in study2/pilot-results.md: 17 of 40 is 43%, while Python's format gives 42%."""
    return f"{half_up(share, 2) * 100:.0f}" + r"\%"


def outcome(model, result):
    pooled = result["pooled"]
    failed = [rule for rule, holds in (("control", pooled["control_gap_told"]["estimate"] < MIN_CONTROL_GAP),
                                       ("letter_bias", pooled["variance_share_4_orders"]["letter"] > MAX_LETTER_SHARE)) if holds]
    comparison = "would_be_removed_by" in result
    recorded = result["would_be_removed_by" if comparison else "removed_by"]
    if failed != recorded:
        stop(f"the limits give {failed} for {model}, but pilot.json records {recorded}")
    if comparison:
        return "comparison; below the limit" if failed else "comparison; passes"
    return f"removed: {', '.join(failed)}".replace("letter_bias", "letters") if failed else "passes"


def pilot_table(models):
    if set(models) != set(PILOTED):
        stop(f"pilot.json has the models {sorted(models)}, not {sorted(PILOTED)}")
    lines = []
    for model in PILOTED:
        result, pooled = models[model], models[model]["pooled"]
        lines.append(row(escape(model.removesuffix("-Instruct")), [
            interval(pooled["control_gap_told"], 2), interval(pooled["control_gap_told_nolist"], 2),
            num(pooled["variance_share_4_orders"]["letter"], 2),
            *(percent(result["datasets"][d]["accuracy"]["estimate"]) for d in DATASETS), outcome(model, result)]))
    write("s2-pilot", rf"{WRAP}p{{2.7cm}}ll{WRAP}p{{1.1cm}}{WRAP}p{{1.6cm}}{WRAP}p{{1.6cm}}{WRAP}p{{2.5cm}}",
          ["Model", "Gap, with list", "Gap, no list", "Letter share", *(f"Accuracy, {name}" for name in DATASETS.values()), "Outcome"], lines)


def files_table(sources):
    lines = []
    for source in sources:
        lines += [r"\addlinespace"] * bool(lines) + [row(rf"\path{{{source['file']}}}", [
            DATASETS[source["dataset"]], escape(source["model"].removesuffix("-Instruct")), rf"\path{{{source['sha256']}}}"])]
    write("s2-files", rf"{WRAP}p{{5.2cm}}ll{WRAP}p{{4.9cm}}", ["File", "Dataset", "Model", "SHA-256"], lines)


def main():
    summary = json.loads((TRACK / "study2" / "results" / "summary2.json").read_text(encoding="utf-8"))
    pilot = json.loads((TRACK / "study2" / "pilot.json").read_text(encoding="utf-8"))
    check(summary)
    results = [summary["datasets"][key] for key in DATASETS]
    main_table(results)
    gates_table(results)
    secondary_table(results)
    pilot_table(pilot["models"])
    files_table(summary["sources"])


if __name__ == "__main__":
    main()

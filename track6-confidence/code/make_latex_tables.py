"""Write the tables of the LaTeX paper from the result files, so that no number is typed by hand.

python code/make_latex_tables.py    (writes paper/latex/tables/*.tex, one booktabs tabular in each file)
"""
import json
import math
from pathlib import Path

TRACK = Path(__file__).resolve().parents[1]
OUT = TRACK / "paper" / "latex" / "tables"
SHORT = ["SmolLM2-360M", "Qwen2.5-0.5B", "Qwen2.5-1.5B"]  # the order of the figures
MODELS = [f"{name}-Instruct" for name in SHORT]
FULL_SAMPLE = 400
DAGGER = r"$^\dagger$"
SPLIT = r"split-half tau of $P$, "
OWN = "tau(E, own P) - tau(E, P of {})"


# ---------- cells ----------

def num(value, digits=3):
    text = f"{value:.{digits}f}"
    text = text.removeprefix("-") if float(text) == 0 else text  # no "-0.000"
    return f"${text}$" if text.startswith("-") else text


def interval(result, digits=3):
    return "{} [{}, {}]".format(*(num(result[key], digits) for key in ("estimate", "lo", "hi")))


def cell(value, digits=3):
    if value is None:
        return "--"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return num(value, digits)
    return interval(value, digits) if isinstance(value, dict) else str(value)


def escape(text):
    return "".join({"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(c, "\\" + c if c in "&%$#_{}" else c)
                   for c in text)


def scientific(value):
    if value >= 0.001:
        return f"{value:.5f}"
    power = math.floor(math.log10(value))
    return rf"${value / 10 ** power:.1f} \times 10^{{{power}}}$"


# ---------- tables ----------

def write(name, columns, header, lines):
    head = [] if header is None else [" & ".join(header) + r" \\", r"\midrule"]
    body = [rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule", *head, *lines, r"\bottomrule", r"\end{tabular}"]
    text = "% Written by code/make_latex_tables.py. Do not edit by hand.\n" + "\n".join(body) + "\n"
    (OUT / f"{name}.tex").write_text(text, encoding="utf-8", newline="\n")


def row(label, cells):
    return " & ".join([label, *cells]) + r" \\"


def group(title, width):
    return [r"\addlinespace", rf"\multicolumn{{{width}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]


def counted(label, values):
    """A row, and below it the number of questions where that is not the full sample for every model."""
    lines = [row(label, map(cell, values))]
    results = [v if isinstance(v, dict) else None for v in values]
    if any(r and (r["n"] != FULL_SAMPLE or r.get("undefined")) for r in results):
        def count(r):
            return "--" if r is None else f"{r['n']}" + (f" ({r['undefined']} undefined)" if r.get("undefined") else "")
        lines.append(row(r"\quad questions used", map(count, results)))
    return lines


def table(name, groups, results, header, width):
    """`groups` is [(title or None, [(label, function of a model's result)])]."""
    lines = []
    for title, rows in groups:
        lines += group(title, len(results) + 1) if title else []
        for label, get in rows:
            lines += counted(label, [get(r) for r in results])
    write(name, rf">{{\raggedright\arraybackslash}}p{{{width}}}" + "l" * len(results), ["", *header], lines)


def at(*path):
    def get(result):
        for key in path:
            result = result[key]
        return result
    return get


def if_other(other, get):
    """A value that compares a model with `other`; it does not exist for `other` itself."""
    return lambda result: None if result["model"] == other else get(result)


def main_table(results):
    second, two = ("all_wordings", "secondary"), lambda v: cell(v, 2)
    review = {r["model"]: r["review"]["tau(E, P of a model)"] for r in results}

    def line(label, get, show=two):
        return row(label, [show(get(r)) for r in results])

    def decision(result):
        primary = result["all_wordings"]["primary"]
        return "not interpreted" if primary["interpretation"].startswith("not interpreted") else primary["decision"]
    lines = [
        line("Accuracy", at("checks", "accuracy", "all")),
        line("Control passed", at("all_wordings", "positive_control", "passed")),
        line("Change in gap when the answer is stated (digits)", at("all_wordings", "positive_control")),
        line("Gap itself, with the answer stated (digits)", at("all_wordings", "positive_control_told_only")),
        r"\midrule",
        line(r"\textbf{Tau of $E$ with $P$} (98.33\% interval)", at("all_wordings", "primary")),
        line("Decision", decision, str),
        r"\midrule",
        line("Tau, 3 incorrect options", at(*second, "5 beyond one option", "tau, 3 incorrect options")),
        line("Tau, 3 options other than the top choice", at(*second, "5 beyond one option", "tau, 3 options other than the top choice")),
        r"\midrule"]
    for short, other in zip(SHORT, MODELS):
        lines.append(row(f"Tau of $E$ with $P$ of {short}{DAGGER}",
                         ["(own $P$)" if m == other else two(review[m][other]) for m in MODELS]))
    for short, other in zip(SHORT, MODELS):
        lines.append(line(f"Own $P$ minus $P$ of {short}", if_other(other, at(*second, "10 own or shared", OWN.format(other)))))
    lines += [
        r"\midrule",
        line("Range of $E$ in a question (digits), median", at("all_wordings", "within-question range of E", "median")),
        line("Tau of greedy digit with $P$, undefined as 0", at(*second, "8 greedy loss", "tau(greedy, P), undefined as 0")),
        line("Share of questions, greedy tau undefined", at(*second, "8 greedy loss", "share of questions undefined"))]
    write("main", r">{\raggedright\arraybackslash}p{6.4cm}lll", ["", *SHORT], lines)


def example_table(example):
    lines = [row(escape(option) + (r" \textbf{(correct)}" if i == example["gold"] else ""),
                 [f"{example['E'][i]:.2f}", scientific(example["P"][i])]) for i, option in enumerate(example["options"])]
    lines += [r"\midrule", row("Tau of $E$ with $P$", ["", f"{example['tau']:.2f}"])]
    write("example", "lrr", ["Option", "$E$ (0 to 9)", "$P$"], lines)


def letters_table(results):
    def review(*path):
        return at("review", *path)
    halves, place, mean = "split-half tau of P", "tau(E, position in the list), by order", "mean E, base order"
    table("letters", [
        ("What the letter probabilities follow", [
            (r"Share of variance of log $P$: letter (median)", review("median share of variance of log P: letter")),
            (r"Share of variance of log $P$: option (median)", review("median share of variance of log P: option")),
            ("Questions with the same letter first in all four orders", review("share of questions, same letter first in all 4 orders")),
            ("Questions with the same option first in all four orders", review("share of questions, same option first in all 4 orders"))]),
        ("Split-half tau of $P$", [
            ("Orders 1+3 against 2+4 (planned)", review(halves, "orders 1+3 v 2+4")),
            ("Orders 1+2 against 3+4", review(halves, "orders 1+2 v 3+4")),
            ("Orders 1+4 against 2+3", review(halves, "orders 1+4 v 2+3")),
            ("Orders 1+3 against 2+4, letter effect of each question removed (in-sample)",
             review(halves, "1+3 v 2+4, letter effect of each question removed (in-sample)")),
            ("Orders 1+3 against 2+4, letter effects alone", review(halves, "1+3 v 2+4, letter effects alone, log scale"))]),
        ("Tau of $E$ with position in the list", [
            ("Base order", review(place, "base")), ("Reversed order", review(place, "rev"))]),
        ("Mean $E$ (digits), base order", [
            ("Correct option, main prompts", review(mean, "main, correct")),
            ("Correct option, correct answer stated", review(mean, "told, correct")),
            ("Other options, main prompts", review(mean, "main, others")),
            ("Other options, correct answer stated", review(mean, "told, others"))]),
    ], results, SHORT, "4.8cm")


def checks_tables(results):
    def wording(name):
        return [(label, at("checks", "wording", name, key)) for label, key in (
            ("Most common greedy digit", "top_greedy_digit"), ("Its share of the prompts", "top_greedy_digit_share"),
            ("Number of different greedy digits", "distinct_greedy_digits"),
            ("SD of $E$ within questions", "sd_E_within_questions"), ("SD of $E$ across questions", "sd_E_across_questions"),
            ("Digit probability, main prompts (median)", "median_digit_probability"),
            ("Digit probability, question hidden (median)", "median_digit_probability_hidden"),
            ("Digit probability, answer told (median)", "median_digit_probability_told"),
            ("Prompts whose top token is not a digit", "share_top_token_not_digit"), ("Flagged", "flagged"))]
    table("app-checks", [
        (None, [("Questions", at("n")), ("Accuracy, all", at("checks", "accuracy", "all")),
                ("Accuracy, ARC-Easy", at("checks", "accuracy", "ARC-Easy")),
                ("Accuracy, ARC-Challenge", at("checks", "accuracy", "ARC-Challenge")),
                ("Letter probability (median)", at("checks", "median_letter_probability"))]),
        ("Wording ``confident''", wording("confident")), ("Wording ``probability''", wording("probability")),
        ("Run time per question (seconds)", [("Mean", at("checks", "seconds_per_item", "mean")),
                                              ("Median", at("checks", "seconds_per_item", "median"))]),
    ], results, SHORT, "4.8cm")
    table("app-control", [(None, control_rows("all_wordings"))], results, SHORT, "4.8cm")


def control_rows(part):
    return [("Gap, answer told, minus gap, main prompts", at(part, "positive_control")),
            ("Control passed", at(part, "positive_control", "passed")),
            ("Gap, answer told, alone", at(part, "positive_control_told_only"))]


def primary_rows(part):
    span = (part, "within-question range of E")
    return [(r"Mean tau (98.33\% interval)", at(part, "primary")),
            (r"Mean tau, undefined as 0 (98.33\% interval)", at(part, "tau, undefined as 0")),
            ("Range of $E$ in a question, median", at(*span, "median")), ("Range of $E$, largest", at(*span, "max")),
            ("Share of questions with range below 0.01", at(*span, "share below 0.01")),
            ("Share of questions with range below 0.1", at(*span, "share below 0.1"))]


def consistency_groups(part, everything=True):
    """Analyses 1 to 6. Without `everything`, the rows that the left-out wording cannot change are not repeated."""
    def get(*path):
        return at(part, "secondary", *path)
    one, two, three, four, five = ("1 split-half consistency", "2 question hidden", "3 length baseline", "4 adjusted slope",
                                   "5 beyond one option")
    halves = [("$E$, base against reversed order", get(one, "E, base v reversed order"))]
    length = [("Tau of length with $E$", get(three, "tau(length, E)"))]
    if everything:
        halves = [("$P$, orders 1+3 against 2+4", get(one, "P, orders 1+3 v 2+4")),
                  ("$E$, one wording against the other", get(one, "E, wording v wording")), *halves]
        length.append(("Tau of length with $P$", get(three, "tau(length, P)")))
    return [
        ("1. Split-half tau", halves),
        ("2. Question hidden", [("Tau of $E$, question hidden, with $P$", get(two, "tau(E_hidden, P)")),
                                ("Tau with question shown minus hidden, paired", get(two, "tau(E, P) - tau(E_hidden, P)"))]),
        ("3. Option length", length),
        ("4. Adjusted slope", [("$E$ per unit log $P$", get(four, "E per unit log P")),
                               ("Same, $P$ floored at 0.001", get(four, "E per unit log P, P floored at 0.001"))]),
        ("5. Beyond one option", [
            ("Tau, 3 incorrect options", get(five, "tau, 3 incorrect options")),
            ("Tau, 3 options other than the top choice", get(five, "tau, 3 options other than the top choice")),
            ("Top choice wrong: share with $E$ higher for it than for the correct option, ties half",
             get(five, "top option wrong: share E(top) > E(gold), ties half"))]),
        ("6. Across questions", [("Spearman correlation of $E$ and $P$, chosen option",
                                  get("6 across questions", "Spearman(E, P) of chosen option"))])]


def calibration_groups(part, everything=True):
    def get(*path):
        return at(part, "secondary", *path)
    scores = [("$P$", "P")] * everything + [("$E/9$", "E/9"), ("greedy digit$/9$", "greedy/9")]
    loss = "8 greedy loss"
    return [
        ("7. Chosen option against correctness", [(f"{title}, {label}", get("7 calibration", key, measure))
                                                  for title, measure in (("AUROC", "auroc"), ("ECE", "ece")) for label, key in scores]),
        ("8. Greedy digit in place of $E$", [
            ("Tau of greedy digit with $P$, undefined as 0", get(loss, "tau(greedy, P), undefined as 0")),
            ("Greedy tau minus tau of $E$, both defined", get(loss, "tau(greedy, P) - tau(E, P)")),
            ("Greedy tau minus tau of $E$, undefined greedy tau as 0", get(loss, "tau(greedy, P) - tau(E, P), undefined greedy as 0")),
            ("Share of questions, greedy tau undefined", get(loss, "share of questions undefined"))])]


def subgroup_groups(part, everything=True):
    def get(*path):
        return at(part, "secondary", *path)
    names = [("Wording ``confident''", "wording confident"), ("Wording ``probability''", "wording probability")] * everything
    names += [("ARC-Easy", "ARC-Easy"), ("ARC-Challenge", "ARC-Challenge"), ("Upper half of the spread of $P$", "upper half of P spread")]
    return [("9. Mean tau by group", [(label, get("9 primary tau by group", key)) for label, key in names]),
            ("10. Tau with own $P$ minus tau with $P$ of another model", [
                (f"Other model: {short}", if_other(other, get("10 own or shared", OWN.format(other))))
                for short, other in zip(SHORT, MODELS) if everything or other != MODELS[0]])]


def source_tables(summary):
    source, hashed = summary["provenance"], lambda text: rf"\path{{{text}}}"
    lines = [row("Mode of the analysis", [summary["mode"]]), row("Plan hash", [hashed(source["plan_sha256"])]),
             row("Plan frozen on (UTC)", [escape(source["plan_frozen_at"][:10])]),
             row("Hash of the analysis code", [hashed(source["analyze_sha256"])]),
             row("Hash of the run code", [hashed(source["code_sha256"])]),
             row("Seed of the runs", [str(source["seed"])]), row("Precision", [escape(source["dtype"])]),
             *(row(f"Revision, {short}", [hashed(source["revisions"][m])]) for short, m in zip(SHORT, MODELS)),
             row("Bootstrap draws", [str(summary["bootstrap"]["draws"])]), row("Bootstrap seed", [str(summary["bootstrap"]["seed"])])]
    write("app-provenance", r"l>{\raggedright\arraybackslash}p{10.5cm}", ["Item", "Value"], lines)
    wrap = r">{\raggedright\arraybackslash}"
    write("app-files", rf"{wrap}p{{5.2cm}}{wrap}p{{4.9cm}}{wrap}p{{4.9cm}}", ["File", "SHA-256", "Hash of the run code"],
          [line for s in summary["sources"] for line in (row(hashed(s["file"]), [hashed(s["sha256"]), hashed(s["code_sha256"])]), r"\addlinespace")][:-1])


def exploratory_table(results):
    beyond, split, one = "top choice correct: tau over the 3 other options", "split-half tau of P, mean letter effect removed", \
        "one prompt, most likely digit: tau with P, undefined as 0"
    prompts = [(f"Wording ``{wording}'', {label} order", f"{wording}, {order}")
               for wording in ("confident", "probability") for label, order in (("base", "base"), ("reversed", "rev"))]
    table("app-exploratory", [
        ("Top choice correct", [("Tau, 3 other options", at("explore", beyond))]),
        ("One prompt, greedy digit: tau with $P$, undefined as 0", [(label, at("explore", one, key)) for label, key in prompts]),
        ("Split-half tau of $P$, orders 1+3 against 2+4", [
            ("As planned", at("explore", "split-half tau of P")), ("Mean letter effect of the model removed", at("explore", split))]),
        ("Tau of $E$ with $P$ of each model", [
            (f"$P$ of {short}", at("review", "tau(E, P of a model)", m)) for short, m in zip(SHORT, MODELS)]),
    ], results, SHORT, "4.8cm")


def main():
    summary, explore, review = (json.loads((TRACK / "results" / f"{name}.json").read_text(encoding="utf-8"))
                                for name in ("summary", "exploratory", "exploratory_review"))
    if set(summary["models"]) != set(MODELS) or summary["mode"] != "full":
        raise SystemExit("make_latex_tables.py: results/summary.json is not the full analysis of the three planned models")
    results = [{"model": m, **summary["models"][m], "explore": explore[m], "review": review[m]} for m in MODELS]
    OUT.mkdir(parents=True, exist_ok=True)
    main_table(results)
    example_table(review["worked example"])
    letters_table(results)
    checks_tables(results)
    table("app-primary", [(None, [*primary_rows("all_wordings"), ("Value of the decision rule", at("all_wordings", "primary", "decision"))])],
          results, SHORT, "4.8cm")
    table("app-consistency", consistency_groups("all_wordings"), results, SHORT, "4.8cm")
    table("app-calibration", calibration_groups("all_wordings"), results, SHORT, "4.8cm")
    table("app-groups", subgroup_groups("all_wordings"), results, SHORT, "4.8cm")
    part = "without_flagged"
    smallest = [r for r in results if isinstance(r.get(part), dict)]
    if [r["model"] for r in smallest] != MODELS[:1]:
        raise SystemExit("make_latex_tables.py: the text says that only the 360M model has a flagged wording")
    table("app-flagged-1", [("Primary analysis", primary_rows(part)), ("Positive control", control_rows(part)),
                            *consistency_groups(part, False)], smallest, SHORT[:1], "9cm")
    table("app-flagged-2", [*calibration_groups(part, False), *subgroup_groups(part, False)], smallest, SHORT[:1], "9cm")
    exploratory_table(results)
    source_tables(summary)


if __name__ == "__main__":
    main()

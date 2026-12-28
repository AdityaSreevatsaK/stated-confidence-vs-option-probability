"""Figures for track6-confidence, from the full-mode output of analyze.py. Written before any full result existed.

python code/figures.py --summary results/summary.json --out paper/figures
--watermark SYNTHETIC marks figures made from made-up data; a summary marked as synthetic is refused without it.

fig1_primary, fig2_comparisons and fig3_calibration use both wordings. If plan.md section 7 flags a wording, the same
figures are also written with the suffix _without_flagged.
"""
import argparse
import json
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MARGIN = 0.10          # plan.md section 5
WIDTH = 3.4            # inches: one column
STYLES = (("#E69F00", "o"), ("#0072B2", "s"), ("#000000", "^"))  # small to large; also distinct in greyscale
DODGE = 0.28             # between the models of one row
SMALL = 6
BACK = {"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.4}  # keeps words readable on the zero line
COMPARISONS = (  # label, path under "secondary"
    ("Question hidden:\nhidden E v P", ("2 question hidden", "tau(E_hidden, P)")),
    ("Length v E", ("3 length baseline", "tau(length, E)")),
    ("Length v P", ("3 length baseline", "tau(length, P)")),
    ("3 incorrect\noptions only", ("5 beyond one option", "tau, 3 incorrect options")),
    ("3 options other\nthan top choice", ("5 beyond one option", "tau, 3 options other than the top choice")),
    ("Wording:\nconfident", ("9 primary tau by group", "wording confident")),
    ("Wording:\nprobability", ("9 primary tau by group", "wording probability")),
    ("ARC-Easy", ("9 primary tau by group", "ARC-Easy")),
    ("ARC-Challenge", ("9 primary tau by group", "ARC-Challenge")))
SCORES = (("P", "P"), ("E/9", "E / 9"), ("greedy/9", "greedy / 9"))

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": SMALL, "ytick.labelsize": 7, "legend.fontsize": 7,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.size": 0, "figure.constrained_layout.use": True})


def size(name):
    """Parameters in millions, read from the model name."""
    found = re.search(r"(\d+(?:\.\d+)?)([MB])(?![a-zA-Z])", name)
    if not found:
        raise ValueError(f"no model size in the name {name!r}")
    return float(found[1]) * (1000 if found[2] == "B" else 1)


def synthetic(summary):
    return bool(summary.get("synthetic")) or any("synthetic" in f["file"].lower() for f in summary.get("sources", []))


def load(path):
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("mode") != "full":
        raise ValueError(f"{path}: needs the output of analyze.py --mode full")
    if len(summary["models"]) > len(STYLES):
        raise ValueError(f"{path}: more than {len(STYLES)} models")
    if "warning" in summary:
        print("WARNING from analyze.py:", summary["warning"])
    return summary


def select(summary, without_flagged):
    """One entry per model, in order of size. `analysis` is None when both wordings are flagged."""
    out = []
    for (name, r), (colour, marker) in zip(sorted(summary["models"].items(), key=lambda kv: size(kv[0])), STYLES):
        flagged = [w for w, c in r["checks"]["wording"].items() if c["flagged"]]
        analysis = r["without_flagged"] if without_flagged and flagged else r["all_wordings"]
        analysis = None if isinstance(analysis, str) else analysis
        out.append({"name": name.removesuffix("-Instruct"), "colour": colour, "marker": marker, "flagged": flagged,
                    "analysis": analysis,
                    "control_passed": (analysis or r["all_wordings"])["positive_control"]["passed"] is True})
    return out


def result(model, *path):
    """The estimate at this place, or the words to show instead."""
    node = model["analysis"]
    if node is None:
        return "both flagged"
    for key in path:
        if key not in node and key.removeprefix("wording ") in model["flagged"]:
            return "left out (flagged)"
        node = node[key]
    return "undefined" if node["estimate"] is None else node


def dodge(models):
    """Offsets centred on the row, also when a model is missing."""
    return [DODGE * (k - (len(models) - 1) / 2) for k in range(len(models))]


def draw(ax, y, model, res, primary=False, named=True):
    """Draws an interval and returns its ends. A missing value becomes words at the left edge, never a point."""
    if isinstance(res, str):
        ax.annotate(f"{model['name']}: {res}" if named else res, (0, y), xycoords=("axes fraction", "data"),
                    xytext=(2, 0), textcoords="offset points", va="center", fontsize=SMALL, bbox=BACK, zorder=4,
                    in_layout=False)  # else long words would shrink the panel
        return []
    ends = [res["lo"], res["hi"]]  # not errorbar(): a percentile interval need not contain the estimate (ECE)
    ax.plot(ends, [y, y], color=model["colour"], lw=2 if primary else 1, marker="|" if primary else "",
            ms=6, mew=1.2, solid_capstyle="butt", zorder=2)
    ax.plot(res["estimate"], y, model["marker"], ms=5 if primary else 4, mew=1, color=model["colour"],
            mfc=model["colour"] if model["control_passed"] else "white", zorder=3)
    return [*ends, res["estimate"]]


def fit(ax, values):
    lo, hi = min(values), max(values)
    ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))


def tau_axis(ax):
    ax.axvspan(-MARGIN, MARGIN, color="0.9", lw=0, zorder=0)
    ax.axvline(0, color="0.35", lw=0.7, zorder=1)


def key(fig, models, without_flagged, extra=()):
    """The legend, with a line for each marking that is in use."""
    handles = [Line2D([], [], color=m["colour"], marker=m["marker"], ms=4, lw=1, mew=1,
                      mfc=m["colour"] if m["control_passed"] else "white") for m in models]
    notes = list(extra)
    if not all(m["control_passed"] for m in models):
        notes.append("Open marker: positive control not passed.")
    if any(m["flagged"] for m in models):
        notes.append("* " + ("Without the flagged wording (\"both flagged\": nothing is left)." if without_flagged else
                             "Includes a flagged wording (low probability on digits)."))
    fig.legend(handles, [m["name"] + "*" * bool(m["flagged"]) for m in models], loc="outside upper center",
               ncols=3, frameon=False, handlelength=1.6, columnspacing=1, handletextpad=0.4, borderpad=0,
               title="\n".join(notes) or None, title_fontsize=SMALL)


def primary_figure(models, without_flagged):
    fig, ax = plt.subplots(figsize=(WIDTH, 0.55 + 0.52 * len(models)))
    tau_axis(ax)
    values, left, right = [-0.15, 0.15], [], []
    for y, m in enumerate(models):
        res = result(m, "primary")
        values += draw(ax, y, m, res, primary=True, named=False)
        lines = [m["name"]]
        if m["analysis"]:
            p = m["analysis"]["primary"]
            lines.append(f"n = {p['n']}" + (f" ({p['undefined']} undefined)" if p["undefined"] else ""))
        if not m["control_passed"]:
            lines.append("control not passed")
        if m["flagged"]:
            lines.append(", ".join(m["flagged"]) + (" left out" if without_flagged else " flagged"))
        left.append("\n".join(lines))
        words = []
        if not isinstance(res, str):
            words.append(f"{res['estimate']:.2f} [{res['lo']:.2f}, {res['hi']:.2f}]".replace("-", "\u2212"))
        if without_flagged and m["flagged"]:
            words.append("sensitivity check")  # section 5: never replaces the decision
        else:
            words += textwrap.wrap(m["analysis"]["primary"]["interpretation"], 18)
        right.append("\n".join(words))
    lines = max(text.count("\n") + 1 for text in right)
    fig.set_figheight(0.55 + max(0.52, 0.1 * lines + 0.05) * len(models))  # long reasons must not overlap
    fit(ax, values)
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_yticks(range(len(models)), left, fontsize=SMALL)
    ax.set_xlabel("Mean within-question tau, E v P\n(98.33% interval; shaded: \u22120.10 to 0.10)")
    twin = ax.secondary_yaxis("right")
    twin.set_yticks(range(len(models)), right, fontsize=SMALL)
    twin.spines["right"].set_visible(False)
    return fig


def status_notes(models):
    """The primary results that must not be read as findings, named because their bars look like any other."""
    notes = []
    for words, start in (("no decision", "No decision on the primary"), ("not interpreted", "Primary not interpreted")):
        names = [m["name"] for m in models if words in m["analysis"]["primary"]["interpretation"]]
        if names:
            notes += textwrap.wrap(f"{start}: {', '.join(names)}.", 70)
    return notes


def comparison_figure(models, without_flagged):
    fig, ax = plt.subplots(figsize=(WIDTH, 4.7))
    tau_axis(ax)
    rows = [(0, "E v P (primary)", ("primary",))]
    rows += [(k + 1.6, label, ("secondary", *path)) for k, (label, path) in enumerate(COMPARISONS)]
    values = [-0.15, 0.15]
    for y, _, path in rows:
        for m, shift in zip(models, dodge(models)):
            values += draw(ax, y + shift, m, result(m, *path), primary=path == ("primary",))
    fit(ax, values)
    ax.axhline(0.8, color="0.35", lw=0.6)
    for y, text in ((-0.65, "Primary: 98.33% intervals (thick, capped)"), (1.03, "Secondary: 95% intervals (thin)")):
        ax.annotate(text, (0, y), xycoords=("axes fraction", "data"), xytext=(2, 0), textcoords="offset points",
                    va="center", fontsize=SMALL, style="italic", bbox=BACK)
    for y, _, _ in rows[2:]:
        ax.axhline(y - 0.5, color="0.8", lw=0.4, zorder=0.5)
    undefined = [m["analysis"]["primary"]["undefined"] if m["analysis"] else "\u2013" for m in models]
    ax.set_ylim(rows[-1][0] + 0.5, -0.9)
    ax.set_yticks([y for y, _, _ in rows], [label for _, label, _ in rows])
    ax.set_xlabel("Mean within-question tau (shaded: \u22120.10 to 0.10)")
    notes = [f"Questions with E v P undefined, in the order below: {', '.join(map(str, undefined))}."
             ] if any(u not in (0, "\u2013") for u in undefined) else []
    notes += ["Sensitivity check: no decision."] if without_flagged else status_notes(models)
    fig.set_figheight(4.7 + 0.1 * len(notes))  # the rows keep their height under a longer legend
    key(fig, models, without_flagged, notes)
    return fig


def calibration_figure(models, without_flagged):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True)
    for ax, stat, label, base in ((axes[0], "auroc", "AUROC (higher is better)", 0.5),
                                  (axes[1], "ece", "ECE (lower is better)", 0.0)):
        ax.axvline(base, color="0.35", lw=0.7, ls="--" if stat == "auroc" else "-", zorder=1)
        values = [base, base + 0.1]
        for y, (score, _) in enumerate(SCORES):
            for m, shift in zip(models, dodge(models)):
                values += draw(ax, y + shift, m, result(m, "secondary", "7 calibration", score, stat))
            if y:
                ax.axhline(y - 0.5, color="0.8", lw=0.4, zorder=0.5)
        fit(ax, values)
        ax.set_xlabel(label + ("\ndashed: chance" if stat == "auroc" else "\n95% intervals in both panels"))
    axes[0].set_ylim(len(SCORES) - 0.5, -0.5)
    axes[0].set_yticks(range(len(SCORES)), [label for _, label in SCORES])
    key(fig, models, without_flagged)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--watermark", help="text across every figure, for example SYNTHETIC")
    a = ap.parse_args(argv)
    summary = load(a.summary)
    if synthetic(summary) and not a.watermark:
        ap.error("the summary is marked synthetic, so --watermark is needed")
    a.out.mkdir(parents=True, exist_ok=True)
    any_flagged = any("without_flagged" in r for r in summary["models"].values())
    for without_flagged in (False, True)[:1 + any_flagged]:
        models = select(summary, without_flagged)
        for name, make in (("fig1_primary", primary_figure), ("fig2_comparisons", comparison_figure),
                           ("fig3_calibration", calibration_figure)):
            fig = make(models, without_flagged)
            if a.watermark:
                fig.text(0.5, 0.5, a.watermark, ha="center", va="center", rotation=25, fontsize=32, color="red",
                         alpha=0.25, zorder=10, in_layout=False)
            for ext, metadata in (("pdf", {"CreationDate": None}), ("png", None)):  # no date: same input, same file
                path = a.out / f"{name}{'_without_flagged' * without_flagged}.{ext}"
                fig.savefig(path, dpi=300, metadata=metadata)
                print(path)
            plt.close(fig)


if __name__ == "__main__":
    main()

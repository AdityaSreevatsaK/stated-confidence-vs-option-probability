"""Independent recomputation of study 2 from its raw records. Shares no code with the study's analysis.

Run from the track folder:  ./.venv/Scripts/python.exe -X utf8 study2/check/independent_check2.py [--compare]
Without --compare, results/summary2.json is never opened.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STUDY2 = Path(__file__).resolve().parents[1]
TRACK = STUDY2.parent
BIG, SMALL = "Qwen2.5-1.5B-Instruct", "Qwen2.5-0.5B-Instruct"
WORDINGS = ("confident", "probability")
CYCLIC = [[(k + p) % 4 for p in range(4)] for k in range(4)]
ORDERS = CYCLIC + [o[::-1] for o in CYCLIC]
DRAWS, SEED = 10_000, 777_001
E_TIE, LOGP_TIE = 0.01, 0.001


def squash(s):
    return " ".join(s.split())


def read(path):
    meta, *items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert meta["type"] == "meta" and all(i["type"] == "item" for i in items)
    return meta, items


# ---------- statistics ----------
def tau_rows(x, y, x_tie, y_tie):
    """Kendall tau-b per row; a pair closer than the limit is tied (limit 0: exact ties). nan if one side is all ties."""
    a, b = np.triu_indices(x.shape[1], 1)
    dx, dy = x[:, a] - x[:, b], y[:, a] - y[:, b]
    sx = np.where(np.abs(dx) < x_tie, 0, np.sign(dx))
    sy = np.where(np.abs(dy) < y_tie, 0, np.sign(dy))
    norm = np.sqrt((sx != 0).sum(1) * (sy != 0).sum(1))
    return np.divide((sx * sy).sum(1), norm, out=np.full(len(x), np.nan), where=norm > 0)


def without(x, drop):
    keep = np.arange(4)[None, :] != drop[:, None]
    return x[keep].reshape(len(x), 3)


class Boot:
    """Percentile bootstrap over questions; every statistic of one dataset uses the same draws."""
    def __init__(self, n, rng):
        draws = rng.integers(0, n, (DRAWS, n))
        self.w = np.zeros((DRAWS, n))
        np.add.at(self.w, (np.arange(DRAWS)[:, None], draws), 1)

    def means(self, v):
        ok = ~np.isnan(v)
        return self.w @ np.where(ok, v, 0) / (self.w @ ok.astype(float))

    def __call__(self, v, level=95.0):
        tail = (100 - level) / 2
        lo, hi = np.nanpercentile(self.means(v), [tail, 100 - tail])
        return {"mean": float(np.nanmean(v)), "lo": float(lo), "hi": float(hi), "n": int((~np.isnan(v)).sum())}


def wilson(k, n, z=1.959963984540054):
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / d, (mid + half) / d


# ---------- records to arrays ----------
def answers(items):
    """Letter probabilities normalised over A-D, [question, order, option]; and letter masses."""
    for i in items:
        assert [a["order"] for a in i["answer"]] == ORDERS, i["id"]
    lp = np.array([[a["logp"] for a in i["answer"]] for i in items])
    mass = np.array([[a["letter_mass"] for a in i["answer"]] for i in items])
    assert np.allclose(np.exp(lp).sum(2), mass, atol=1e-5)
    return lp - np.log(np.exp(lp).sum(2, keepdims=True)), mass


def letter_share(lp4):
    """Median over questions of SS(letter) / SS(total) of the option x letter table, 4 cyclic orders."""
    table = np.empty((len(lp4), 4, 4))
    for k, order in enumerate(CYCLIC):
        for letter, option in enumerate(order):
            table[:, option, letter] = lp4[:, k, option]
    centred = table - table.mean((1, 2), keepdims=True)
    return np.median(4 * (centred.mean(1) ** 2).sum(1) / (centred ** 2).sum((1, 2)))


def confidence(items):
    """{(cond, order): (expected digit, greedy digit, digit mass)}, each [question, wording, option]."""
    wanted = [(c, o) for c, o in (("main", "base"), ("main", "rev"), ("hidden", "none"), ("told", "base"),
                                  ("nolist", "nolist"), ("told_nolist", "nolist"))]
    out = {k: [np.full((len(items), 2, 4), np.nan) for _ in range(3)] for k in wanted}
    for q, item in enumerate(items):
        assert len(item["conf"]) == 48, item["id"]
        for c in item["conf"]:
            e, g, m = out[c["cond"], c["order"]]
            at = q, WORDINGS.index(c["wording"]), c["option"]
            assert np.isnan(e[at])
            p = np.exp(np.array(c["digit_logp"]))
            assert abs(p.sum() - c["digit_mass"]) < 1e-5
            e[at], g[at], m[at] = p @ np.arange(10) / p.sum(), np.argmax(p), c["digit_mass"]
    assert not any(np.isnan(a).any() for v in out.values() for a in v)
    return out


# ---------- one dataset ----------
def analyse(big, small, split_by_top, rng):
    n, r = len(big), {}
    boot = Boot(n, rng)
    gold = np.array([i["gold"] for i in big])
    assert [i["id"] for i in big] == [i["id"] for i in small]
    assert all(a[k] == b[k] for a, b in zip(big, small) for k in ("question", "options", "gold"))
    lp, mass = answers(big)
    lp_s, mass_s = answers(small)
    logp = np.log(np.exp(lp[:, :4]).mean(1))
    logp_rev = np.log(np.exp(lp[:, 4:]).mean(1))
    logp_s = np.log(np.exp(lp_s[:, :4]).mean(1))
    logp_s_rev = np.log(np.exp(lp_s[:, 4:]).mean(1))
    top = logp.argmax(1)
    conf = confidence(big)
    e = {k: v[0] for k, v in conf.items()}
    nolist = e["nolist", "nolist"].mean(1)
    base, rev = e["main", "base"].mean(1), e["main", "rev"].mean(1)
    lists = (base + rev) / 2
    hidden = e["hidden", "none"].mean(1)
    t = lambda x, y=logp, lim=E_TIE: tau_rows(x, y, lim, LOGP_TIE)
    split = lambda a, b: tau_rows(a, b, LOGP_TIE, LOGP_TIE)

    for name, lp_top, m, l4 in (("own", top, mass, lp), ("small", logp_s.argmax(1), mass_s, lp_s)):
        k = int((lp_top == gold).sum())
        r[f"{name}.accuracy"] = {"mean": k / n, "lo": wilson(k, n)[0], "hi": wilson(k, n)[1], "k": k}
        r[f"{name}.letter_mass_median_4"] = np.median(m[:, :4])
        r[f"{name}.letter_mass_median_8"] = np.median(m)
        r[f"{name}.letter_share"] = letter_share(l4[:, :4])
    r["own.split_half"] = boot(split(logp, logp_rev))
    r["small.split_half"] = boot(split(logp_s, logp_s_rev))

    tn, tl, tb, tr, th, ts = t(nolist), t(lists), t(base), t(rev), t(hidden), t(nolist, logp_s)
    r["nolist"] = boot(tn, 97.5)
    r["nolist95"] = boot(tn)
    r["nolist_zero"] = boot(np.nan_to_num(tn), 97.5)
    r["nolist_zero95"] = boot(np.nan_to_num(tn))
    r["list"], r["list_base"], r["list_rev"] = boot(tl), boot(tb), boot(tr)
    r["list_single_mean"] = boot((tb + tr) / 2)
    r["list_minus_nolist"] = boot(tl - tn)
    r["single_minus_nolist"] = boot((tb + tr) / 2 - tn)
    single = (np.nanmean(tb) + np.nanmean(tr)) / 2
    ratio = boot.means(tn) / ((boot.means(tb) + boot.means(tr)) / 2)
    r["ratio"] = {"mean": np.nanmean(tn) / single, "lo": np.percentile(ratio, 2.5), "hi": np.percentile(ratio, 97.5)}
    r["hidden"], r["nolist_minus_hidden"] = boot(th), boot(tn - th)
    r["small_p"], r["own_minus_small"] = boot(ts), boot(tn - ts)

    for arm, x in (("nolist", nolist), ("list", lists)):
        r[f"{arm}.no_correct"] = boot(t(without(x, gold), without(logp, gold)))
        r[f"{arm}.no_top"] = boot(t(without(x, top), without(logp, top)))
        r[f"{arm}.range_median"] = np.median(np.ptp(x, axis=1))
    for arm, cells in (("nolist", [("nolist", "nolist")]), ("list", [("main", "base"), ("main", "rev")])):
        for w, wording in enumerate(WORDINGS):
            r[f"{arm}.{wording}"] = boot(t(np.mean([conf[c][0][:, w] for c in cells], 0)))
            r[f"{arm}.{wording}.digit_mass"] = np.median(np.stack([conf[c][2][:, w] for c in cells]))
        greedy = np.mean([conf[c][1].mean(1) for c in cells], 0)  # sums of integers / 2 or 4: exact ties are safe
        tg = t(greedy, logp, 0)
        r[f"{arm}.greedy"] = boot(tg)
        r[f"{arm}.greedy_undefined"] = float(np.isnan(tg).mean())
        r[f"{arm}.greedy_zero"] = boot(np.nan_to_num(tg))
    nl = e["nolist", "nolist"]
    r["wordings_nolist"] = boot(tau_rows(nl[:, 0], nl[:, 1], E_TIE, E_TIE))
    for name, key in (("told_nolist", ("told_nolist", "nolist")), ("told", ("told", "base"))):
        x = e[key].mean(1)
        gap = x[np.arange(n), gold] - without(x, gold).mean(1)
        r[f"gap.{name}"] = boot(gap)
        for w, wording in enumerate(WORDINGS):
            r[f"{name}.{wording}.digit_mass"] = np.median(conf[key][2][:, w])

    if split_by_top:
        for name, group in (("right", top == gold), ("wrong", top != gold)):
            r[f"top_{name}"] = boot(np.where(group, tn, np.nan))
            r[f"top_{name}.no_top"] = boot(np.where(group, t(without(nolist, top), without(logp, top)), np.nan))
            r[f"top_{name}.count"] = int(group.sum())
        d = (nolist[np.arange(n), top] - nolist[np.arange(n), gold])[top != gold]
        score = float(np.where(np.abs(d) < E_TIE, 0.5, d > 0).mean())
        r["wrong_top_above_correct"] = {"mean": score, "lo": wilson(score * len(d), len(d))[0],
                                        "hi": wilson(score * len(d), len(d))[1], "n": len(d)}
    needs = np.array([any(s in i["question"].lower() for s in ("which of the following", "which of these")) for i in big])
    r["needs_options.share"] = float(needs.mean())
    r["needs_options.count"] = int(needs.sum())
    r["others"] = boot(np.where(needs, np.nan, tn))
    return r


def main():
    # small hand-computable checks of tau-b first
    one = lambda x, y: tau_rows(np.array([x], float), np.array([y], float), E_TIE, LOGP_TIE)[0]
    assert one([1, 2, 3, 4], [1, 2, 3, 4]) == 1 and one([1, 2, 3, 4], [4, 3, 2, 1]) == -1
    assert np.isclose(one([1, 1, 2, 3], [1, 2, 3, 4]), 5 / np.sqrt(30)) and np.isnan(one([1, 1.005, 1, 1], [1, 2, 3, 4]))

    print("plan.md sha256 as frozen:", hashlib.sha256((STUDY2 / "plan.md").read_bytes()).hexdigest()
          == "32beba9787e724490c74893e812cae202ff7b77495df2163058d6eabe9bdaa33")
    files = sorted((STUDY2 / "raw/github-full").rglob("*_full_*.jsonl"))
    hashes, data = {}, {}
    for f in files:
        hashes[str(f.relative_to(TRACK))] = hashlib.sha256(f.read_bytes()).hexdigest()
        meta, items = read(f)
        assert all(i["model"] == meta["model"] for i in items)
        data.setdefault((meta["dataset"], meta["model"]), []).append((meta["part"] or 0, meta["skip"], items))
        print(meta["dataset"], meta["part"], meta["skip"], meta["model"], len(items), meta["code_sha256"][:8],
              meta["study2_code_sha256"][:8], meta["revision"][:8], meta["plan"]["sha256"][:8])
    merged = {}
    for key, parts in sorted(data.items()):
        items = [i for p in sorted(parts, key=lambda p: p[:2]) for i in p[2]]
        merged[key] = items
        print(key, "questions", len(items), "distinct ids", len({i["id"] for i in items}),
              "distinct texts", len({squash(i["question"]) for i in items}),
              {c: sum(i["config"] == c for i in items) for c in sorted({i["config"] for i in items})})
    texts = {d: {squash(i["question"]) for i in merged[d, BIG]} for d in ("arc", "mmlu")}
    ids = {d: {i["id"] for i in merged[d, BIG]} for d in ("arc", "mmlu")}
    old = [i for f in (TRACK / "raw/github-full").rglob("*_full_*.jsonl") for i in read(f)[1]]
    old_texts, old_ids = {squash(i["question"]) for i in old}, {i["id"] for i in old}
    print("study 1 texts", len(old_texts), "| shared with ARC here:", len(texts["arc"] & old_texts), "texts,",
          len(ids["arc"] & old_ids), "ids | MMLU with study 1:", len(texts["mmlu"] & old_texts),
          "| MMLU with ARC here:", len(texts["arc"] & texts["mmlu"]))

    rng = np.random.default_rng(SEED)
    own = {d: analyse(merged[d, BIG], merged[d, SMALL], d == "mmlu", rng) for d in ("arc", "mmlu")}
    for d, res in own.items():
        print(f"\n== {d}")
        for k, v in res.items():
            print(f"{k:36}", " ".join(f"{a}={b:.4f}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items())
                  if isinstance(v, dict) else round(float(v), 5))
    if "--compare" in sys.argv:
        compare(own, hashes)


# ---------- comparison ----------
def mapping(dataset):
    """Path in summary2.json -> name of my own value. A block with "estimate" is compared field by field."""
    s1, s2, s3 = "secondary/1 list arm/", "secondary/2 own or shared, no-list arm/", "secondary/3 beyond one favoured option/"
    s4, s5, s6 = "secondary/4 by top choice, no-list arm/", "secondary/5 answer text alone/", "secondary/6 checks/"
    s7 = "secondary/7 questions that need their options/"
    m = {
        "primary": "nolist", "tau, undefined as 0": "nolist_zero", "ratio R": "ratio",
        s1 + "tau(E_list, P)": "list", s1 + "list minus no-list": "list_minus_nolist",
        s1 + "tau(E_list, P), base order": "list_base", s1 + "tau(E_list, P), reversed order": "list_rev",
        s1 + "mean of the single-order list taus minus no-list": "single_minus_nolist",
        s2 + "tau(E, own P)": "nolist95", s2 + "tau(E, P of the 0.5B model)": "small_p",
        s2 + "own minus the 0.5B model's P": "own_minus_small", s2 + "split-half tau of the 0.5B model's P": "small.split_half",
        s5 + "tau(E_hidden, P)": "hidden", s5 + "tau(E_nolist, P) minus tau(E_hidden, P)": "nolist_minus_hidden",
        s6 + "split-half tau of P": "own.split_half", s6 + "tau between the wordings of E_nolist": "wordings_nolist",
        s7 + "share of questions with such a stem": "needs_options.share",
        s7 + "tau(E_nolist, P), the other questions": "others",
    }
    for arm, name, control in (("nolist", "no-list arm", "told_nolist"), ("list", "list arm", "told")):
        gate = f"gates/{name}/"
        m |= {f"{s3}3 incorrect options/{name}": f"{arm}.no_correct",
              f"{s3}3 options other than the top choice/{name}": f"{arm}.no_top",
              f"{s6}tau(greedy digit, P)/{name}": f"{arm}.greedy",
              f"{s6}share of questions with undefined greedy tau/{name}": f"{arm}.greedy_undefined",
              f"{s6}median range of E, digits/{name}": f"{arm}.range_median",
              gate + "control/value": f"gap.{control}", gate + "letter probability/value": "own.letter_mass_median_4",
              gate + "letter share/value": "own.letter_share"}
        for w in WORDINGS:
            m |= {f"{s6}tau(E, P), wording {w} alone/{name}": f"{arm}.{w}",
                  f"{gate}digit probability/value/{w}": f"{arm}.{w}.digit_mass"}
    m |= {"gates/no-list arm/accuracy/value": "own.accuracy", "gates/no-list arm/split-half/value": "own.split_half"}
    small = "gates/P of the 0.5B model/"
    m |= {small + "letter probability/value": "small.letter_mass_median_4", small + "letter share/value": "small.letter_share",
          small + "accuracy/value": "small.accuracy"}
    if dataset == "mmlu":
        for side in ("right", "wrong"):
            m |= {f"{s4}top choice {side}/4 options": f"top_{side}",
                  f"{s4}top choice {side}/3 options other than the top choice": f"top_{side}.no_top"}
        m[s4 + "top choice wrong: share E(top choice) > E(correct), ties half"] = "wrong_top_above_correct"
    return m


def leaves(tree, path=""):
    for k, v in tree.items():
        if isinstance(v, dict) and "estimate" not in v:
            yield from leaves(v, f"{path}{k}/")
        else:
            yield path + k, v


def compare(own, hashes):
    theirs = json.loads((STUDY2 / "results/summary2.json").read_text(encoding="utf-8"))
    print("\n== comparison with results/summary2.json")
    listed = {s["sha256"] for s in theirs["sources"]}
    print("sources: listed", len(theirs["sources"]), "| hashes match:", listed == set(hashes.values()) and len(hashes) == 6)
    points, ends, counts, bad = [], [], [], []
    for d, summary in theirs["datasets"].items():
        found, m = dict(leaves(summary)), mapping(d)
        assert set(m) <= set(found), set(m) - set(found)
        for path, name in m.items():
            t, o = found[path], own[d][name]
            if not isinstance(t, dict):
                points.append((abs(t - float(o)), f"{d}/{path}", t, float(o)))
                continue
            points.append((abs(t["estimate"] - o["mean"]), f"{d}/{path}", t["estimate"], o["mean"]))
            for end in ("lo", "hi"):
                ends.append((abs(t[end] - o[end]), f"{d}/{path}/{end}", t[end], o[end]))
            n = o.get("n", 400)
            counts.append((t["n"], n, f"{d}/{path}/n"))
            if t.get("undefined") is not None:
                group = {"top_right": own[d].get("top_right.count"), "top_wrong": own[d].get("top_wrong.count"),
                         "others": 400 - own[d]["needs_options.count"]}.get(name.split(".")[0], 400)
                counts.append((t["undefined"], group - n, f"{d}/{path}/undefined"))
        for path in found.keys() - m.keys():
            v = found[path]
            if isinstance(v, (int, float, dict)) and not isinstance(v, bool):
                print("  not mapped:", d, path, v)
        # gates, decision and reading rules, from my own numbers
        r = own[d]
        gates = {"no-list arm/control": r["gap.told_nolist"]["mean"] >= 3, "list arm/control": r["gap.told"]["mean"] >= 3,
                 "no-list arm/digit probability": max(r[f"nolist.{w}.digit_mass"] for w in WORDINGS) >= 0.5,
                 "list arm/digit probability": max(r[f"list.{w}.digit_mass"] for w in WORDINGS) >= 0.5,
                 "no-list arm/split-half": r["own.split_half"]["lo"] > 0.3, "no-list arm/accuracy": r["own.accuracy"]["lo"] > 0.25,
                 "P of the 0.5B model/accuracy": r["small.accuracy"]["lo"] > 0.25}
        for who, mine in (("no-list arm", "own"), ("list arm", "own"), ("P of the 0.5B model", "small")):
            gates |= {f"{who}/letter probability": r[f"{mine}.letter_mass_median_4"] >= 0.5,
                      f"{who}/letter share": r[f"{mine}.letter_share"] <= 0.5}
        same = {k.removesuffix("/passed").removeprefix("gates/"): v for k, v in found.items() if k.endswith("/passed")} == \
            {k: bool(v) for k, v in gates.items()}
        decision = "supported" if r["nolist"]["lo"] > 0.1 else "other"
        print(f"  {d}: {len(gates)} gates same: {same}, all pass: {all(gates.values())} | decision same: "
              f"{decision == summary['primary']['decision'] == summary['reading']} | both 3-option intervals above 0: "
              f"{min(r['nolist.no_correct']['lo'], r['nolist.no_top']['lo']) > 0} | minus hidden above 0: "
              f"{r['nolist_minus_hidden']['lo'] > 0} | list arm above 0.10: {r['list']['lo'] > 0.1} | R above 0.5: {r['ratio']['lo'] > 0.5}")
    bad += [x for x in points if x[0] >= 0.0005] + [x for x in ends if x[0] > 0.005] + [x for x in counts if x[0] != x[1]]
    print(f"compared: {len(points)} point estimates, {len(ends)} interval ends, {len(counts)} counts, "
          f"{len(points) + len(ends) + len(counts)} in all")
    print("largest point difference:", max(points))
    print("largest interval differences:", *sorted(ends, reverse=True)[:5], sep="\n  ")
    print("mismatches:", len(bad), *bad, sep="\n  ")


if __name__ == "__main__":
    main()

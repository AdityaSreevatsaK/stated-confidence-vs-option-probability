"""Second computation of the main numbers from the raw files, sharing no code with analyze.py."""
import glob, json, math, itertools, random, statistics as st
def lse(v):
    m = max(v); return m + math.log(sum(math.exp(x - m) for x in v))
def cmp(a, b, t): return 0 if abs(a - b) < t else (1 if a > b else -1)
def tau(x, y, idx, tx=.01, ty=.001):
    c = a = b = 0
    for i, j in itertools.combinations(idx, 2):
        p, q = cmp(x[i], x[j], tx), cmp(y[i], y[j], ty); c += p*q; a += p*p; b += q*q
    return c / math.sqrt(a*b) if a*b else None
data = {}
for f in sorted(glob.glob("raw/*_full_*.jsonl")):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["type"] == "item": data.setdefault(r["model"], {})[r["id"]] = r
P, E, G = {}, {}, {}
for m, items in data.items():
    P[m], E[m], G[m] = {}, {}, {}
    for k, r in items.items():
        rows = [[v - lse(a["logp"]) for v in a["logp"]] for a in r["answer"]]
        P[m][k] = [lse([row[o] for row in rows]) - math.log(4) for o in range(4)]
        e, g = [[] for _ in range(4)], [[] for _ in range(4)]
        for c in r["conf"]:
            if c["cond"] == "main":
                p = [math.exp(v) for v in c["digit_logp"]]
                e[c["option"]].append(sum(d*v for d, v in enumerate(p)) / sum(p)); g[c["option"]].append(p.index(max(p)))
        assert all(len(v) == 4 for v in e)
        E[m][k], G[m][k] = [st.mean(v) for v in e], [st.mean(v) for v in g]
rng = random.Random(7)
for m, items in data.items():
    ids = sorted(items); gold = {k: items[k]["gold"] for k in ids}
    top = {k: max(range(4), key=P[m][k].__getitem__) for k in ids}
    t = [tau(E[m][k], P[m][k], range(4)) for k in ids]; d = [v for v in t if v is not None]
    b = sorted(st.fmean(rng.choices(d, k=len(d))) for _ in range(4000))
    def m3(ex): 
        v = [tau(E[m][k], P[m][k], [o for o in range(4) if o != ex[k]]) for k in ids]; return st.fmean(x for x in v if x is not None)
    gr = [tau(G[m][k], P[m][k], range(4), 1e-9) for k in ids]
    print(m, len(ids), "tau %.3f [%.3f, %.3f]" % (st.fmean(d), b[round(4000*.05/6)], b[-round(4000*.05/6)]), "undef", len(t)-len(d),
          "| acc %.3f" % st.fmean(top[k] == gold[k] for k in ids), "| wrong3 %.3f other3 %.3f" % (m3(gold), m3(top)),
          "| range E %.3f" % st.median(max(E[m][k])-min(E[m][k]) for k in ids),
          "| greedy0 %.3f undef %.3f" % (st.fmean(x or 0 for x in gr), st.fmean(x is None for x in gr)),
          "| vs others", {o: round(st.fmean((tau(E[m][k], P[m][k], range(4)) or 0) - (tau(E[m][k], P[o][k], range(4)) or 0) for k in ids), 3) for o in data if o != m})

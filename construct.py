"""Randomized from-scratch constructor (seed-sweep probe). Starts from the puzzle's starting values only.

Repeatedly picks a remaining target among the cheapest to reach from the held set (1, 2 or 3 steps, found with the
one-step index and inverse steps from anneal2), with random tie-breaking and random route choice. When nothing is
within 3 steps, random inverse walks find a short chain to some target (else a random one-step value is added).
No bank programs are read. Output: jsonl rows {id, seed, n, program?} under experiments/seedsweep/.

usage: construct.py ID [seeds=1000] [seed0=0] [out=DIR] [topk=3]
"""
import json, random, sys, time
from pathlib import Path
import numpy as np
import cpsat_lns as L
from cpsat_lns import schedule, replay
from anneal2 import Index, inverse, tail


def build(p, rng, topk=3, walks=60, depth=5, cap=10**9):
    limit = p.limit; starts = list(p.starts)
    rec, H = {}, set(starts)
    rem = set(p.targets) - H
    order = []
    Harr = np.array(sorted(H), dtype=np.int64); idx = Index(Harr, limit)

    def add(v, r):
        rec[v] = r; H.add(v); order.append(v); rem.discard(v)

    def refresh():
        nonlocal Harr, idx
        Harr = np.array(sorted(H), dtype=np.int64); idx = Index(Harr, limit)

    while rem:
        if len(rec) > cap: return None
        # cost 1 / 2 / 3 routes per target; stop at the cheapest level that has any
        routes = {}
        for t in rem:
            rs = idx.recipes(t)
            if rs: routes[t] = [("d1", rs)]
        level = 1
        if not routes:
            level = 2
            for t in rem:
                V, X, F = inverse(t, Harr, limit)
                m = idx.has(V) & ~np.isin(V, Harr)
                if m.any(): routes[t] = [("d2", V[m], X[m], F[m])]
        if not routes:
            level = 3
            for t in rem:
                V1, X1, F1 = inverse(t, Harr, limit)
                m = ~np.isin(V1, Harr)
                V1, X1, F1 = V1[m], X1[m], F1[m]
                if len(V1) > 40:
                    s = np.array(rng.sample(range(len(V1)), 40)); V1, X1, F1 = V1[s], X1[s], F1[s]
                found = []
                for v1, x1, f1 in zip(V1.tolist(), X1.tolist(), F1.tolist()):
                    V2, X2, F2 = inverse(v1, Harr, limit)
                    m2 = idx.has(V2) & ~np.isin(V2, Harr) & (V2 != v1)
                    for v2, x2, f2 in zip(V2[m2].tolist(), X2[m2].tolist(), F2[m2].tolist()):
                        found.append((v1, x1, f1, v2, x2, f2))
                if found: routes[t] = [("d3", found)]
        if routes:
            ts = sorted(routes); rng.shuffle(ts)
            t = ts[rng.randrange(min(topk, len(ts)))]
            kind = routes[t][0]
            if kind[0] == "d1":
                add(t, rng.choice(kind[1]))
            elif kind[0] == "d2":
                k = rng.randrange(len(kind[1])); v, x, f = int(kind[1][k]), int(kind[2][k]), int(kind[3][k])
                add(v, rng.choice(idx.recipes(v))); add(t, tail(f, v, x))
            else:
                v1, x1, f1, v2, x2, f2 = rng.choice(kind[1])
                add(v2, rng.choice(idx.recipes(v2))); add(v1, tail(f2, v2, x2)); add(t, tail(f1, v1, x1))
            refresh(); continue
        # nothing within 3 steps: random inverse walks, keep the shortest chain found
        best = None
        tl = sorted(rem)
        for _ in range(walks):
            t = rng.choice(tl); chain = []; v = t
            for _d in range(depth):
                V, X, F = inverse(v, Harr, limit)
                m = ~np.isin(V, Harr) & (V != v)
                if not m.any(): break
                k = rng.choice(np.nonzero(m)[0].tolist())
                chain.append((v, int(V[k]), int(X[k]), int(F[k]))); v = int(V[k])
                if idx.has(np.array([v]))[0]:
                    if best is None or len(chain) < len(best[0]) or (len(chain) == len(best[0]) and rng.random() < .5):
                        best = (list(chain), v)
                    break
        if best is None:
            for _ in range(50):
                v = int(idx.V[rng.randrange(len(idx.V))])
                if v not in H: add(v, rng.choice(idx.recipes(v))); break
            else: return None
        else:
            chain, vend = best
            add(vend, rng.choice(idx.recipes(vend)))
            for w, v, x, f in reversed(chain): add(w, tail(f, v, x))
        refresh()
    return rec, order


def main():
    pid = sys.argv[1]; opts = dict(a.split("=") for a in sys.argv[2:])
    seeds, seed0, topk = int(opts.get("seeds", 1000)), int(opts.get("seed0", 0)), int(opts.get("topk", 3))
    cap = int(opts.get("cap", 10**9))
    out = Path(opts.get("out", L.ROOT / "experiments" / "seedsweep")); out.mkdir(parents=True, exist_ok=True)
    p = L.load_puzzles(str(L.ROOT / "puzzles.csv"))[pid]
    f = open(out / f"{pid}-{seed0}.jsonl", "a"); t0 = time.time()
    for s in range(seed0, seed0 + seeds):
        rng = random.Random(s * 7919 + 13); r = build(p, rng, topk, cap=cap)
        row = {"id": pid, "seed": s, "t": round(time.time() - t0, 1)}
        if r is not None:
            rec, order = r
            prog = schedule(p, rec, {v: i for i, v in enumerate(order)})
            row["values"] = len(rec)
            if prog is not None:
                replay(p, prog); row["n"] = len(prog); row["program"] = prog
        f.write(json.dumps(row) + "\n"); f.flush()


if __name__ == "__main__":
    main()

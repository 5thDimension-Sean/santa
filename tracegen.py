"""Diverse near-best trace generator + CP-SAT union, for one puzzle.

Random walk over valid programs within +slack of the best: each step picks a stored trace, destroys a random region
(cpsat_lns.choose_D), rebuilds it with CP-SAT, and takes several distinct solutions (nogoods) rather than only the
optimum. Every distinct valid program (by value set) within +slack of the best is kept. Then one union solve over the
recipes of all traces (cpsat_lns.full_rebuild with the pooled recipes as the bank).

usage: tracegen.py ID [start=CSV] [seconds=600] [slack=4] [seed=1] [out=experiments/tracegen] [union=300] [sols=4] [forbid=0]
"""
import json, random, sys, time
from pathlib import Path
import cpsat_lns as L
from cpsat_lns import prog_graph, dce, consumers_of, choose_D, close_exclusive, canonical, generate, solve_model, schedule, replay
import cpsat_experiments as E

ARGS = E.parser().parse_args(["exp0"])
ARGS.deep = False; ARGS.hubs = 50; ARGS.ratio = True; ARGS.native_source = ""; ARGS.native_timeout = False; ARGS.native_seconds = 1


def load(path, pid):
    import csv
    csv.field_size_limit(1 << 28)
    for r in csv.DictReader(open(path, newline="", encoding="utf-8-sig")):
        if r["id"] == pid: return json.loads(r["program"])


def sig(p, prog):
    g, _ = prog_graph(p, prog)
    return frozenset(g)


def step(p, prog, pool, args, rng, seconds, slack, best_len, sols, forbid=0.0):
    """Yield distinct valid programs obtained by rebuilding one random region of prog."""
    g, order = prog_graph(p, prog); g = dce(p, g)
    rank = {v: i for i, v in enumerate(order)}
    cons = consumers_of(g)
    strategy = rng.choice(["region", "region", "hub", "output"])
    D = close_exclusive(p, g, choose_D(p, g, strategy, rng, pool, size=(args.dmin, args.dmax)), cons)
    targets = set(p.targets)
    R = {v for v in D if v in targets or (cons[v] - D)}
    K = {v: None for v in p.starts}; K.update({v: r for v, r in g.items() if v not in D})
    orig = {v: canonical(g[v]) for v in D}
    t0 = time.perf_counter()
    C = generate(p, K, R, pool, orig, args, rng, False)
    if forbid:
        helpers = sorted(v for v in D if v not in R)
        for v in rng.sample(helpers, int(len(helpers) * rng.uniform(.2, .4) + .5)): C.rec.pop(v, None)
    keptn = len(K) - len(set(p.starts))
    nogoods = []
    for _ in range(sols):
        left = seconds - (time.perf_counter() - t0)
        if left <= 0.05: break
        chosen, status, obj = solve_model(p, K, C.rec, R, orig, left, nogoods)
        if chosen is None: break
        nogoods.append([(v, r) for v, (r, t) in chosen.items()])
        if keptn + obj > best_len + slack: break
        rec = {v: r for v, r in g.items() if v not in D}
        rec.update({v: r for v, (r, t) in chosen.items()})
        new = schedule(p, rec, rank, prog)
        if new is not None: yield new


def main():
    pid = sys.argv[1]; o = dict(a.split("=") for a in sys.argv[2:])
    start = o.get("start", str(L.ROOT / "experiments/daily/2026-11-28-ozertuu/merged.csv"))
    seconds, slack, seed, union_s, sols = float(o.get("seconds", 600)), int(o.get("slack", 4)), int(o.get("seed", 1)), float(o.get("union", 300)), int(o.get("sols", 4))
    forbid = float(o.get("forbid", 0))
    out = Path(o.get("out", L.ROOT / "experiments/tracegen")); out.mkdir(parents=True, exist_ok=True)
    p = L.load_puzzles(str(L.ROOT / "puzzles.csv"))[pid]
    rng = random.Random(seed)
    prog0 = load(start, pid); replay(p, prog0)
    best_len = len(prog0)
    traces = {sig(p, prog0): prog0}
    pool = {}
    def absorb(prog):
        g, _ = prog_graph(p, prog)
        for v, r in dce(p, g).items(): pool.setdefault(v, set()).add(canonical(r))
    absorb(prog0)
    t0 = time.time(); stats = {"steps": 0, "new": 0, "better": 0}
    while time.time() - t0 < seconds:
        cand = [t for t in traces.values() if len(t) <= best_len + slack]
        base = rng.choice(cand)
        stats["steps"] += 1
        try:
            for new in step(p, base, {v: list(rs) for v, rs in pool.items()}, ARGS, rng, 20, slack, best_len, sols, forbid):
                try: replay(p, new)
                except Exception: continue
                if len(new) > best_len + slack: continue
                s = sig(p, new)
                if s in traces: continue
                traces[s] = new; absorb(new); stats["new"] += 1
                if len(new) < best_len: best_len = len(new); stats["better"] += 1
        except Exception as e:
            import traceback; stats["err"] = repr(e)[:100]; stats["errn"] = stats.get("errn", 0) + 1
            if stats["errn"] == 1: traceback.print_exc()
    lens = sorted(len(t) for t in traces.values())
    row = {"id": pid, "start": len(prog0), "best_trace": lens[0], "traces": len(traces), "lens": {l: lens.count(l) for l in sorted(set(lens))},
           "pool_values": len(pool), "pool_recipes": sum(map(len, pool.values())), "gen_s": round(time.time() - t0), **stats}
    sigs = list(traces); bestsig = sig(p, min(traces.values(), key=len))
    pairs = [(rng.choice(sigs), rng.choice(sigs)) for _ in range(2000)]
    row["single_values"] = len(bestsig); row["pool_over_single"] = round(len(pool) / len(bestsig), 3)
    row["mean_jaccard"] = round(sum(len(a & b) / len(a | b) for a, b in pairs) / len(pairs), 3)
    row["distinct_values_in_traces"] = len(set().union(*sigs))
    (out / f"{pid}-traces.json").write_text(json.dumps([t for t in traces.values()]))
    # union over pooled recipes
    g0, order = prog_graph(p, min(traces.values(), key=len)); g0 = dce(p, g0)
    r2 = {}
    best_prog = min(traces.values(), key=len)
    u = L.full_rebuild(p, best_prog, {v: list(rs) for v, rs in pool.items()}, ARGS, rng, union_s, r2)
    row["union"] = {k: r2.get(k) for k in ("status", "obj", "reason", "cands", "recipes")}
    row["union_len"] = len(u) if u is not None else None
    if u is not None and len(u) < best_len:
        replay(p, u); row["saving"] = best_len - len(u)
        (out / f"{pid}-union.json").write_text(json.dumps(u))
    with open(out / "results.jsonl", "a") as f: f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()

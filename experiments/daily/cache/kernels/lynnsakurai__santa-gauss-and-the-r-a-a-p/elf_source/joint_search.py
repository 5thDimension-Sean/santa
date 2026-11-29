"""Generate new shared helpers and select a minimum acyclic arithmetic DAG.

Only the search model uses floating-point coefficients (0, 1 and counts).
All arithmetic values, candidate generation and final replay use integers.
"""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from core import validate_program, read_submission
from experiment import load, fingerprint, choose_donors, save
from optimize import compile_graph
from milp_extract import cycles


def operations(a, b, limit):
    if a + b <= limit: yield '+', a, b, a + b
    if a * b <= limit: yield '*', a, b, a * b
    if a > b: yield '-', a, b, a - b
    if b > a: yield '-', b, a, b - a
    if a % b == 0: yield '/', a, b, a // b
    if b % a == 0: yield '/', b, a, b // a


def augment(p, programs, count=48, seed=0, structural=False):
    """Novel integers with independent arithmetic identities into the pool."""
    facts = set().union(*(fingerprint(p, c) for c in programs))
    initial = set(p.starting_values)
    old = initial | {x for f in facts for x in (f[0], f[2], f[3])}
    values = sorted(old)
    witnesses = defaultdict(set)
    for ia, a in enumerate(values):
        for b in values[:ia + 1]:
            for op, x, y, z in operations(a, b, p.value_limit):
                if z not in old and z not in (a, b):
                    witnesses[z].add((op, x, y))
    # Prefer potential elimination of long private cones, not merely helpers
    # with many identities among cheap small constants.
    weights = {}
    if structural:
        best = min(programs, key=len)
        fs = fingerprint(p, best)
        recipe = {out:(a,b) for out,op,a,b in fs}
        users = defaultdict(set)
        for out, (a,b) in recipe.items():
            users[a].add(out);users[b].add(out)
        protected = set(p.targets) | initial
        for out, (a,b) in recipe.items():
            cone = {out}; todo = [a,b]
            while todo:
                x = todo.pop()
                if x not in cone and x not in protected and x in recipe and users[x] <= cone:
                    cone.add(x);todo.extend(recipe[x])
            weights[out] = len(cone)-1
    ranked = []
    for v, edges in witnesses.items():
        # Different op identities on the same pair need not imply useful reuse.
        pairs = {tuple(sorted((a, b))) for _, a, b in edges}
        if len(pairs) < 2: continue
        consumers = {a for pair in pairs for a in pair if a not in initial}
        score = len(consumers)
        if structural: score = 10*sum(sorted((weights.get(x,0) for x in consumers),reverse=True)[:4])+math.log2(1+score)
        ranked.append((score, len(pairs), v))
    ranked.sort(key=lambda x: (-x[0], -x[1], x[2]))
    # Seeded rank perturbation provides different bounded catalogues on restarts.
    if seed:
        import random
        rng = random.Random(seed)
        ranked.sort(key=lambda x: -(x[0] + rng.random() * 4))
    selected = [v for _, _, v in ranked[:count]]
    vals = list(p.starting_values) + sorted(old - initial) + selected
    ids = {v: i for i, v in enumerate(vals)}
    k = len(p.starting_values)
    recipes = set()
    for ia, a in enumerate(vals):
        for ib in range(ia + 1):
            b = vals[ib]
            for op, x, y, z in operations(a, b, p.value_limit):
                if z not in ids or z in initial or z in (x, y): continue
                u, w = ids[x], ids[y]
                if op in ('+', '*'): u, w = sorted((u, w))
                recipes.add((ids[z], op, u, w))
    return vals, sorted(recipes), {ids[t] for t in p.targets}, k, len(ranked)


def ordered_recipes(p, baseline, vals, recipes, seed=0):
    """A constructive total order; only forward recipes survive (no cycles)."""
    import heapq
    import random
    rng = random.Random(seed)
    regs = list(p.starting_values) + [None] * (48-len(p.starting_values))
    priority = {x: -2 for x in p.starting_values}
    for i, (op, a, b, d) in enumerate(baseline):
        x, y = regs[a], regs[b]
        z = x+y if op == '+' else x-y if op == '-' else x*y if op == '*' else x//y
        regs[d] = z; priority.setdefault(z, i + (rng.random()*16 if seed else 0))
    k = len(p.starting_values)
    pending = []; uses = defaultdict(list); ready = []; scheduled = set(range(k)); rank = {v: -1 for v in scheduled}
    for e, (v, op, a, b) in enumerate(recipes):
        parents = {a, b} - scheduled; pending.append(len(parents))
        for parent in parents: uses[parent].append(e)
        if not parents: heapq.heappush(ready, (priority.get(vals[v], -1), v))
    while ready:
        _, v = heapq.heappop(ready)
        if v in scheduled: continue
        rank[v] = len(rank); scheduled.add(v)
        for e in uses[v]:
            pending[e] -= 1
            if pending[e] == 0:
                out = recipes[e][0]
                heapq.heappush(ready, (priority.get(vals[out], -1), out))
    return [r for r in recipes if all(x in rank for x in (r[0], r[2], r[3]))
            and rank[r[2]] < rank[r[0]] and rank[r[3]] < rank[r[0]]]


def search(p, programs, seconds=10., helpers=48, seed=0, max_rounds=64, ordered=False, structural=False):
    start = time.monotonic()
    best = min(programs, key=len)
    vals, recipes, roots, k, options = augment(p, programs, helpers, seed, structural)
    if ordered: recipes = ordered_recipes(p, best, vals, recipes, seed)
    N, M = len(vals), len(recipes)
    V = N + M
    rows, lower, upper = [], [], []
    makers, arcs = defaultdict(list), defaultdict(list)
    def add(entries, lo, hi):
        rows.append(entries); lower.append(lo); upper.append(hi)
    for e, (v, op, a, b) in enumerate(recipes):
        col = N + e
        makers[v].append(col)
        for x in {a, b}:
            if x >= k:
                add([(col, 1), (x, -1)], -np.inf, 0)
                arcs[v, x].append(col)
    for v in range(k, N):
        add([(e, 1) for e in makers[v]] + [(v, -1)], 0, 0)
    add([(v, 1) for v in range(k, N)], -np.inf, len(best) - 1)
    cuts = set()
    for (v, a), left in arcs.items():
        if v >= a: continue
        for x in left:
            for y in arcs.get((a, v), []):
                cut = tuple(sorted((x, y)))
                if cut not in cuts:
                    cuts.add(cut); add([(x, 1), (y, 1)], -np.inf, 1)
    lb = np.zeros(V); ub = np.ones(V)
    for v in set(range(k)) | roots: lb[v] = 1
    objective = np.r_[np.zeros(k), np.ones(N-k), np.zeros(M)]
    info = {'nodes': N, 'recipes': M, 'helper_options': options, 'ordered': ordered,
            'helpers': helpers, 'cycle_cuts': 0, 'solves': 0, 'schedule_rejections': 0}
    for iteration in range(max_rounds):
        remaining = seconds - (time.monotonic() - start)
        if remaining <= 0: break
        rr, cc, dd = [], [], []
        for r, entries in enumerate(rows):
            for col, val in entries: rr.append(r); cc.append(col); dd.append(val)
        A = coo_matrix((np.array(dd, dtype=float),
                        (np.array(rr, dtype=np.int32), np.array(cc, dtype=np.int32))),
                       shape=(len(rows), V)).tocsc()
        result = milp(objective, integrality=np.ones(V), bounds=Bounds(lb, ub),
                      constraints=LinearConstraint(A, np.array(lower), np.array(upper)),
                      options={'time_limit': max(.01, remaining), 'mip_rel_gap': 0., 'presolve': True})
        info['solves'] += 1; info['status'] = int(result.status)
        if result.x is None: break
        if np.max(np.abs(result.x - np.rint(result.x))) > 1e-5: break
        chosen = {v: (N+e, recipes[e]) for e, (v, op, a, b) in enumerate(recipes) if result.x[N+e] > .5}
        bad = cycles(chosen, set(chosen))
        if bad:
            for cut in bad:
                if cut not in cuts:
                    cuts.add(cut); add([(c, 1) for c in cut], -np.inf, len(cut)-1)
                    info['cycle_cuts'] += 1
            continue
        graph = [None] * N
        for v, (e, (_, op, a, b)) in chosen.items(): graph[v] = (op, a, b)
        for priority in ('demand', 'demand_reverse', 'release', 'original'):
            code = compile_graph(p, graph, roots, priority)
            if code is not None and len(code) < len(best):
                validate_program(p, code)
                info['seconds'] = time.monotonic() - start
                info['new_helpers_used'] = [vals[v] for v in chosen if v >= N-min(helpers, options)]
                return code, info
        active = [e for e, r in chosen.values()]
        add([(e, 1) for e in active], -np.inf, len(active)-1)
        info['schedule_rejections'] += 1
    info['seconds'] = time.monotonic() - start
    return best, info



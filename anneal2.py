"""Annealer v2: parallel tempering over value DAGs with valid-by-construction, generator-proposed moves.

Differences from anneal.py: a one-step index over the held values (all a op b) is rebuilt when the held
set changes; reroutes, compound insert+reroute (depth 1 and 2) and hub inserts are drawn from that index
instead of sampled at random and rejected. Hub scores count how many held values become recomputable
through a candidate, measured against the current program (no oracle information).
Never writes submission.csv; results go to experiments/anneal/.

usage: anneal2.py ID START.csv [seed=1] [secs=3600] [reps=8] [tmin=0.3] [tmax=1.5] [maxdead=4] [out=DIR]
"""
import json, math, random, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import cpsat_lns as L
from cpsat_lns import prog_graph, dce, schedule, replay, canonical

OPN = "+-*/"


class Index:
    """All one-step results a op b over a held set, sorted by result."""
    def __init__(self, H, limit):
        A, B = H[:, None], H[None, :]
        n = len(H)
        up = np.triu(np.ones((n, n), dtype=bool))
        parts = []
        with np.errstate(all="ignore"):
            s = A + B; m = up & (s <= limit); parts.append((s[m], 0, np.broadcast_to(A, s.shape)[m], np.broadcast_to(B, s.shape)[m]))
            d = A - B; m = d > 0; parts.append((d[m], 1, np.broadcast_to(A, d.shape)[m], np.broadcast_to(B, d.shape)[m]))
            m = up & (A <= limit // B); pr = A * B; parts.append((pr[m], 2, np.broadcast_to(A, pr.shape)[m], np.broadcast_to(B, pr.shape)[m]))
            q = A // B; m = (A % B == 0) & (q > 0); parts.append((q[m], 3, np.broadcast_to(A, q.shape)[m], np.broadcast_to(B, q.shape)[m]))
        V = np.concatenate([x[0] for x in parts]); O = np.concatenate([np.full(len(x[0]), x[1]) for x in parts])
        Aa = np.concatenate([x[2] for x in parts]); Bb = np.concatenate([x[3] for x in parts])
        o = np.argsort(V, kind="stable")
        self.V, self.O, self.A, self.B = V[o], O[o], Aa[o], Bb[o]

    def has(self, q):
        i = np.minimum(np.searchsorted(self.V, q), len(self.V) - 1)
        return self.V[i] == q

    def recipes(self, v):
        i, j = np.searchsorted(self.V, v, "left"), np.searchsorted(self.V, v, "right")
        return [(OPN[o], int(a), int(b)) for o, a, b in zip(self.O[i:j], self.A[i:j], self.B[i:j])]


def inverse(t, X, limit):
    """All (v, x, form) with t = form(v, x): 0 v+x, 1 v-x, 2 x-v, 3 v*x, 4 v/x, 5 x/v."""
    out = []
    with np.errstate(all="ignore"):
        v = t - X; m = v > 0; out.append((v[m], X[m], 0))
        v = t + X; m = v <= limit; out.append((v[m], X[m], 1))
        v = X - t; m = v > 0; out.append((v[m], X[m], 2))
        m = t % X == 0; out.append((t // X[m], X[m], 3))
        m = t <= limit // X; out.append((t * X[m], X[m], 4))
        m = X % t == 0; out.append((X[m] // t, X[m], 5))
    V = np.concatenate([o[0] for o in out]); Xs = np.concatenate([o[1] for o in out])
    F = np.concatenate([np.full(len(o[0]), o[2]) for o in out])
    m = (V > 0) & (V <= limit)
    return V[m], Xs[m], F[m]


def tail(f, v, x):
    return [("+", v, x), ("-", v, x), ("-", x, v), ("*", v, x), ("/", v, x), ("/", x, v)][f]


class State:
    __slots__ = ("rec", "idx", "hubs", "age")

    def __init__(self, rec): self.rec, self.idx, self.hubs, self.age = rec, None, None, 0


class Annealer:
    def __init__(self, p, rng, maxdead=4):
        self.p, self.rng, self.maxdead = p, rng, maxdead
        self.starts = set(p.starts); self.limit = p.limit
        self.targets = set(p.targets) - self.starts
        self.stats = Counter(); self.pinned = set()

    def live(self, rec):
        need, st = set(), list(self.targets)
        while st:
            v = st.pop()
            if v in need or v in self.starts: continue
            need.add(v); st.extend(rec[v][1:])
        return need

    def descendants(self, rec, w):
        cons = self.cons
        seen, st = {w}, [w]
        while st:
            for y in cons.get(st.pop(), ()):
                if y not in seen: seen.add(y); st.append(y)
        return seen

    def prepare(self, st):
        rec = st.rec
        self.live_set = self.live(rec)
        self.cons = {}
        for v, (_, a, b) in rec.items():
            self.cons.setdefault(a, []).append(v); self.cons.setdefault(b, []).append(v)
        self.Hset = set(rec) | self.starts
        if st.idx is None:
            self.Harr = np.fromiter(sorted(self.Hset), dtype=np.int64)
            st.idx = Index(self.Harr, self.limit)
        self.idx = st.idx
        self.Harr = np.fromiter(self.Hset, dtype=np.int64, count=len(self.Hset))

    def free_X(self, banned):
        return np.fromiter((x for x in self.Hset if x not in banned), dtype=np.int64)

    # --- moves return (new_rec, held_set_changed) or None
    def reroute(self, rec):
        rng = self.rng
        keys = list(rec)
        for _ in range(12):
            w = rng.choice(keys)
            banned = self.descendants(rec, w)
            alts = [r for r in self.idx.recipes(w) if r[1] not in banned and r[2] not in banned
                    and canonical(r) != canonical(rec[w])]
            if alts:
                new = dict(rec); new[w] = rng.choice(alts)
                return new, False
        return None

    def compound1(self, rec):
        rng = self.rng
        keys = list(rec)
        for _ in range(8):
            w = rng.choice(keys)
            banned = self.descendants(rec, w)
            X = self.free_X(banned)
            V, Xs, F = inverse(w, X, self.limit)
            m = self.idx.has(V) & ~np.isin(V, self.Harr)
            if not m.any(): continue
            k = rng.choice(np.nonzero(m)[0].tolist())
            v, x, f = int(V[k]), int(Xs[k]), int(F[k])
            rs = [r for r in self.idx.recipes(v) if r[1] not in banned and r[2] not in banned]
            if not rs: continue
            new = dict(rec); new[v] = rng.choice(rs); new[w] = tail(f, v, x)
            return new, True
        return None

    def compound2(self, rec):
        rng = self.rng
        keys = list(rec)
        for _ in range(4):
            w = rng.choice(keys)
            banned = self.descendants(rec, w)
            X = self.free_X(banned)
            V1, X1, F1 = inverse(w, X, self.limit)
            m = ~np.isin(V1, self.Harr)
            cand = np.nonzero(m)[0].tolist()
            rng.shuffle(cand)
            for k in cand[:25]:
                v1, x, f1 = int(V1[k]), int(X1[k]), int(F1[k])
                V2, Y, F2 = inverse(v1, X, self.limit)
                m2 = self.idx.has(V2) & ~np.isin(V2, self.Harr) & (V2 != v1)
                if not m2.any(): continue
                j = rng.choice(np.nonzero(m2)[0].tolist())
                h, y, f2 = int(V2[j]), int(Y[j]), int(F2[j])
                rs = [r for r in self.idx.recipes(h) if r[1] not in banned and r[2] not in banned]
                if not rs: continue
                new = dict(rec); new[h] = rng.choice(rs); new[v1] = tail(f2, h, y); new[w] = tail(f1, v1, x)
                return new, True
        return None

    def hub_scores(self, st):
        """Candidates h (one step from held values) scored by how many held values they let us recompute."""
        rec, rng = st.rec, self.rng
        score = Counter()
        keys = list(rec)
        for w in keys:
            banned = self.descendants(rec, w)
            V, _, _ = inverse(w, self.free_X(banned), self.limit)
            V = np.unique(V)
            for h in V[self.idx.has(V) & ~np.isin(V, self.Harr)].tolist():
                score[h] += 1
        for w in rng.sample(sorted(self.targets), min(8, len(self.targets))):
            banned = self.descendants(rec, w)
            X = self.free_X(banned)
            V1, _, _ = inverse(w, X, self.limit)
            V1 = np.unique(V1[~np.isin(V1, self.Harr)])
            for v1 in rng.sample(V1.tolist(), min(25, len(V1))):
                V2, _, _ = inverse(v1, X, self.limit)
                V2 = np.unique(V2)
                for h in V2[self.idx.has(V2) & ~np.isin(V2, self.Harr)].tolist():
                    score[h] += 1
        st.hubs = score

    def hub_insert(self, rec, st):
        if st.hubs is None or st.age > 1500:
            self.hub_scores(st); st.age = 0
        if sum(1 for u in rec if u not in self.live_set and u not in self.pinned) >= self.maxdead or not st.hubs: return None
        hs = [h for h in st.hubs if h not in self.Hset]
        if not hs: return None
        h = self.rng.choices(hs, weights=[st.hubs[h] ** 2 for h in hs])[0]
        rs = self.idx.recipes(h)
        if not rs: return None
        new = dict(rec); new[h] = self.rng.choice(rs)
        return new, True

    def closure_insert(self, rec):
        if sum(1 for u in rec if u not in self.live_set and u not in self.pinned) >= self.maxdead: return None
        for _ in range(20):
            v = int(self.idx.V[self.rng.randrange(len(self.idx.V))])
            if v not in self.Hset:
                new = dict(rec); new[v] = self.rng.choice(self.idx.recipes(v))
                return new, True
        return None

    def delete_dead(self, rec):
        used = {x for _, a, b in rec.values() for x in (a, b)}
        dead = [v for v in rec if v not in self.live_set and v not in used and v not in self.pinned]
        if not dead: return None
        new = dict(rec); del new[self.rng.choice(dead)]
        return new, True

    def remove_live(self, rec):
        rng = self.rng
        cands = [v for v in self.live_set if v not in self.targets and v not in self.pinned]
        if not cands: return None
        v = rng.choice(cands)
        new = dict(rec); del new[v]
        for c in list(self.cons.get(v, ())):
            cons = {}
            for u, (_, a, b) in new.items():
                cons.setdefault(a, []).append(u); cons.setdefault(b, []).append(u)
            banned, st = {c}, [c]
            while st:
                for y in cons.get(st.pop(), ()):
                    if y not in banned: banned.add(y); st.append(y)
            alts = [r for r in self.idx.recipes(c) if v not in r[1:] and r[1] not in banned and r[2] not in banned]
            if not alts: return None
            new[c] = rng.choice(alts)
        return new, True

    MOVES = (("compound1", .25), ("reroute", .25), ("hub", .08), ("compound2", .04), ("closure", .02),
             ("delete_dead", .20), ("remove_live", .16))

    def step(self, st, T):
        rng = self.rng
        self.prepare(st)
        r, acc = rng.random(), 0
        for name, w in self.MOVES:
            acc += w
            if r < acc: break
        rec = st.rec; st.age += 1
        res = {"compound1": self.compound1, "reroute": self.reroute, "compound2": self.compound2,
               "closure": self.closure_insert, "delete_dead": self.delete_dead,
               "remove_live": self.remove_live}.get(name)
        out = self.hub_insert(rec, st) if name == "hub" else res(rec)
        self.stats[(name, "proposed" if out else "none")] += 1
        if out is None: return False
        new, changed = out
        d = len(new) - len(rec)
        if d <= 0 or rng.random() < math.exp(-d / T):
            st.rec = new
            if changed: st.idx = None
            self.stats[(name, "accepted")] += 1
            return True
        return False


def main():
    opts = dict(a.split("=") for a in sys.argv[3:])
    pid, start_csv = sys.argv[1], sys.argv[2]
    seed, secs = int(opts.get("seed", 1)), float(opts.get("secs", 3600))
    reps, tmin, tmax = int(opts.get("reps", 8)), float(opts.get("tmin", .3)), float(opts.get("tmax", 1.5))
    out = Path(opts.get("out", L.ROOT / "experiments" / "anneal")); out.mkdir(parents=True, exist_ok=True)
    puzzles = L.load_puzzles(str(L.ROOT / "puzzles.csv")); p = puzzles[pid]
    prog0 = L.read_progs(start_csv, puzzles)[pid]
    g0, order = prog_graph(p, prog0); g0 = dce(p, g0)
    rank = {v: i for i, v in enumerate(order)}
    rng = random.Random(seed); A = Annealer(p, rng, int(opts.get("maxdead", 4)))
    if opts.get("give"):  # calibration only: pin known-108 values (recipes from GIVE_CSV) as extra dead values
        pg, _ = prog_graph(p, L.read_progs(opts.get("givecsv", str(L.ROOT / "submission.csv")), puzzles)[pid]); pg = dce(p, pg)
        for v in map(int, opts["give"].split(",")):
            g0[v] = pg[v]; A.pinned.add(v)
    tag = opts.get("tag", "v2")
    temps = [tmin * (tmax / tmin) ** (i / max(1, reps - 1)) for i in range(reps)]
    states = [State(dict(g0)) for _ in temps]
    best_len, tried = len(prog0), set()
    t0 = time.time(); sweeps = moves = swaps = 0; last = t0
    print(f"{pid} {tag} give={opts.get('give')} start {best_len} seed {seed} temps {[round(t,2) for t in temps]}", flush=True)
    while time.time() - t0 < secs:
        for st, T in zip(states, temps):
            for _ in range(100):
                moves += 1
                if A.step(st, T):
                    lv = A.live(st.rec)
                    if len(lv) < best_len:
                        live = {v: r for v, r in st.rec.items() if v in lv}
                        key = frozenset(live.items())
                        if key not in tried:
                            tried.add(key)
                            prog = schedule(p, live, rank)
                            if prog is None: print(f"   unschedulable live={len(live)} t={time.time()-t0:.0f}s", flush=True)
                            if prog is not None and len(prog) < best_len:
                                replay(p, prog); best_len = len(prog)
                                print(f"[{time.time()-t0:.0f}s moves={moves}] NEW BEST {best_len}", flush=True)
                                (out / f"{pid}-{tag}-seed{seed}-{best_len}.json").write_text(json.dumps(prog))
        sweeps += 1
        for i in range(sweeps % 2, reps - 1, 2):
            a, b = states[i], states[i + 1]
            x = (1 / temps[i] - 1 / temps[i + 1]) * (len(a.rec) - len(b.rec))
            if x >= 0 or rng.random() < math.exp(x):
                states[i], states[i + 1] = b, a; swaps += 1
        if time.time() - last > 60:
            last = time.time()
            print(f"[{last-t0:.0f}s] moves={moves} swaps={swaps} energies={[len(s.rec) for s in states]} "
                  f"best={best_len}", flush=True)
            print("   ", {f"{k[0]}:{k[1]}": v for k, v in sorted(A.stats.items())}, flush=True)
    print("done best", best_len, "moves", moves)


if __name__ == "__main__":
    main()

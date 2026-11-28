"""Simulated annealing with parallel tempering over value DAGs (Santa 2026).

State: value -> (op,a,b) recipes, dead (speculative) values included; energy = number of recipes.
Moves: insert a one-step value, reroute a value through other held values, delete dead, remove a
live value by rerouting its consumers. Best live DAGs are scheduled and replay-verified.
Never writes submission.csv; results go to experiments/anneal/.

usage: anneal.py ID START.csv [seed=1] [secs=3600] [reps=8] [tmin=0.3] [tmax=1.5] [out=DIR]
"""
import json, math, random, sys, time
from pathlib import Path
import cpsat_lns as L
from cpsat_lns import OPS, prog_graph, dce, schedule, replay


class State:
    __slots__ = ("rec",)

    def __init__(self, rec): self.rec = rec

    def copy(self): return State(dict(self.rec))


class Annealer:
    def __init__(self, p, rng):
        self.p, self.rng = p, rng
        self.starts = set(p.starts)
        self.targets = set(p.targets) - self.starts
        self.limit = p.limit
        self.maxdead = 4

    def live(self, rec):
        need, st = set(), list(self.targets)
        while st:
            v = st.pop()
            if v in need or v in self.starts: continue
            need.add(v); st.extend(rec[v][1:])
        return need

    def descendants(self, rec, w):
        cons = {}
        for v, (_, a, b) in rec.items():
            cons.setdefault(a, []).append(v); cons.setdefault(b, []).append(v)
        seen, st = {w}, [w]
        while st:
            for y in cons.get(st.pop(), ()):
                if y not in seen: seen.add(y); st.append(y)
        return seen

    def recipes_for(self, w, H):
        """All (op,a,b) with a,b in H producing w."""
        out = []
        for a in H:
            b = w - a
            if b > 0 and b in H and a <= b: out.append(("+", a, b))
            b = a - w
            if b > 0 and b in H: out.append(("-", a, b))
            if w % a == 0:
                b = w // a
                if b in H and a <= b: out.append(("*", a, b))
            if a % w == 0:
                b = a // w
                if b in H: out.append(("/", a, b))
        return out

    def one_step(self, v, H):
        return self.recipes_for(v, H)

    # -- moves; each returns a new rec dict or None
    def insert(self, rec):
        rng, H = self.rng, set(rec) | self.starts
        if rng.random() < .6:
            w = rng.choice(list(rec)); x = rng.choice(list(H))
            cands = {w - x, w + x, x - w, x + w, w * x, x * w}
            if x and w % x == 0: cands.add(w // x)
            if w and x % w == 0: cands.add(x // w)
            cands = [v for v in cands if 0 < v <= self.limit and v not in H]
            if not cands: return None
            v = rng.choice(cands)
            rs = self.one_step(v, H)
            if not rs: return None
            op, a, b = rng.choice(rs)
        else:
            Hl = list(H); a, b = rng.choice(Hl), rng.choice(Hl)
            op = rng.choice("+-*/")
            if op == "/" and (a % b): return None
            v = OPS[op](a, b)
            if not (0 < v <= self.limit) or v in H: return None
        if sum(1 for u in rec if u not in self.live_cache) >= self.maxdead: return None
        new = dict(rec); new[v] = (op, a, b)
        return new

    def reroute(self, rec):
        rng = self.rng
        w = rng.choice(list(rec))
        banned = self.descendants(rec, w)
        H = (set(rec) | self.starts) - banned
        alts = [r for r in self.recipes_for(w, H) if r != rec[w] and L.canonical(r) != L.canonical(rec[w])]
        if not alts: return None
        new = dict(rec); new[w] = rng.choice(alts)
        return new

    def compound(self, rec):
        rng = self.rng
        w = rng.choice(list(rec))
        banned = self.descendants(rec, w)
        H = (set(rec) | self.starts) - banned
        x = rng.choice(list(H))
        forms = [("+", w - x, 0), ("-", w + x, 0), ("-", x - w, 1), ("*", w // x if w % x == 0 else 0, 0),
                 ("/", w * x, 0), ("/", x // w if x % w == 0 else 0, 1)]
        op, v, flip = rng.choice(forms)
        if not (0 < v <= self.limit) or v in H or v in banned or v in self.starts or v in rec: return None
        if (OPS[op](x, v) if flip else OPS[op](v, x)) != w: return None
        rs = self.recipes_for(v, H)
        if not rs: return None
        new = dict(rec); new[v] = rng.choice(rs); new[w] = (op, x, v) if flip else (op, v, x)
        return new

    def reroute_via(self, rec):
        rng = self.rng
        dead = [v for v in rec if v not in self.live_cache]
        u = rng.choice(dead) if dead and rng.random() < .8 else rng.choice(list(rec))
        H = list(set(rec) | self.starts)
        x = rng.choice(H)
        forms = [("+", u, x), ("-", u, x), ("-", x, u), ("*", u, x)]
        if x and u % x == 0: forms.append(("/", u, x))
        if u and x % u == 0: forms.append(("/", x, u))
        op, a, b = rng.choice(forms)
        w = OPS[op](a, b)
        if w not in rec or w in (u, x) or L.canonical((op, a, b)) == L.canonical(rec[w]): return None
        if a in self.descendants(rec, w) or b in self.descendants(rec, w): return None
        new = dict(rec); new[w] = (op, a, b)
        return new

    def delete_dead(self, rec):
        used = {x for _, a, b in rec.values() for x in (a, b)}
        dead = [v for v in rec if v not in self.live_cache and v not in used]
        if not dead: return None
        new = dict(rec); del new[self.rng.choice(dead)]
        return new

    def remove_live(self, rec):
        rng = self.rng
        cands = [v for v in self.live_cache if v not in self.targets]
        if not cands: return None
        v = rng.choice(cands)
        banned = self.descendants(rec, v)
        H = (set(rec) | self.starts) - banned
        new = dict(rec); del new[v]
        for c, (_, a, b) in rec.items():
            if c != v and v in (a, b):
                alts = [r for r in self.recipes_for(c, H) if v not in r[1:]]
                if not alts: return None
                new[c] = rng.choice(alts)
        return new

    def step(self, st, T):
        rec, rng = st.rec, self.rng
        self.live_cache = self.live(rec)
        r = rng.random()
        if r < .35: new = self.compound(rec)
        elif r < .43: new = self.insert(rec)
        elif r < .63: new = self.reroute(rec)
        elif r < .68: new = self.reroute_via(rec)
        elif r < .88: new = self.delete_dead(rec)
        else: new = self.remove_live(rec)
        if new is None: return False
        d = len(new) - len(rec)
        if d <= 0 or rng.random() < math.exp(-d / T):
            st.rec = new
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
    rng = random.Random(seed); A = Annealer(p, rng)
    temps = [tmin * (tmax / tmin) ** (i / max(1, reps - 1)) for i in range(reps)]
    states = [State(dict(g0)) for _ in temps]
    best_len, best_prog, tried = len(prog0), prog0, set()
    t0 = time.time(); sweeps = moves = swaps = 0; last = t0
    print(f"{pid} start {best_len} seed {seed} temps {[round(t,2) for t in temps]}", flush=True)
    while time.time() - t0 < secs:
        for st, T in zip(states, temps):
            for _ in range(200):
                moves += 1
                if A.step(st, T):
                    lv = A.live(st.rec)
                    if len(lv) < best_len:
                        live = {v: r for v, r in st.rec.items() if v in lv}
                        key = frozenset(live.items())
                        if len(live) < best_len and key not in tried:
                            tried.add(key)
                            prog = schedule(p, live, rank)
                            if prog is not None and len(prog) < best_len:
                                replay(p, prog); best_len, best_prog = len(prog), prog
                                print(f"[{time.time()-t0:.0f}s moves={moves}] NEW BEST {best_len}", flush=True)
                                (out / f"{pid}-seed{seed}-{best_len}.json").write_text(json.dumps(prog))
        sweeps += 1
        for i in range(sweeps % 2, reps - 1, 2):
            a, b = states[i], states[i + 1]
            x = (1 / temps[i] - 1 / temps[i + 1]) * (len(a.rec) - len(b.rec))
            if x >= 0 or rng.random() < math.exp(x):
                states[i], states[i + 1] = b, a; swaps += 1
        if time.time() - last > 60:
            last = time.time()
            print(f"[{last-t0:.0f}s] moves={moves} swaps={swaps} energies={[len(s.rec) for s in states]} "
                  f"live={[len(A.live(s.rec)) for s in states]} best={best_len}", flush=True)
    print("done best", best_len, "moves", moves)


if __name__ == "__main__":
    main()

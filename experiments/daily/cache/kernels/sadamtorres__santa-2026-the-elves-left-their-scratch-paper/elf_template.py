"""Template fit for the Elf Calculator (Santa 2026): recover the hidden value reserve from the targets alone.

In the `shared` family (and partly in `mixed`) the targets have the shape

        t = (a*b + c1) * m + c2

where a, b are mid-size "helpers" (10-20 bits) and m, c1, c2 are small constants that repeat across targets.
A greedy constructive solver that is handed those helpers and constants up front builds programs 10-25% shorter,
because it no longer has to stumble on them one target at a time.

No program search happens here, only arithmetic on the targets:
  1. residue vote     S(d) = sum_t ln(d / (2|r_t(d)| + 1)),  r_t(d) the centred residue of t mod d;
                      under the null each term is Exp(1), real helpers and their multiples/divisors stand out.
  2. pair scan        for every pair (a, b) of the top candidates, the description length (bits of m, c1, c2) of the
                      best form of each target; candidates are grouped into divisibility families by support.
  3. dictionary pick  one form per target minimising the cost of the UNION of ingredients (CP-SAT if ortools is
                      installed, coordinate descent otherwise). Consistency of the dictionary is what selects the
                      natural helper inside each family.
`fit()` returns the helpers and constants to pre-build.

Stage 2 (`fit_nested`) refines the constants with the helpers fixed. The generator nests its corrections,
        t = (P*m1 + c1)*m2 + c2,   P = a*b,
and builds everything from one trunk of small values. For every m2 the pair (c2, u) is forced by t mod m2 and
(m1, c1) by u divmod P, and a small c1 only appears when the structure is real, so the survivors are the true form
and the factorizations of its multiplier. One form per target is chosen by local search on a constructive chain
cost: a constant costs one instruction when it is one operation away from values already available.
"""
import random
import time
import numpy as np

try:
    from ortools.sat.python import cp_model
    HAVE_ORTOOLS = True
except Exception:                                      # pragma: no cover
    cp_model = None
    HAVE_ORTOOLS = False

LO, HI = 1 << 10, 1 << 20          # range scanned for helpers
BIG = 1 << 26                      # targets below this are left to the ordinary search
NTOP, NCAP = 500, 1400             # candidates kept after the residue vote
NFAM, PER_FAMILY = 16, 4           # divisibility families and members per family given to the dictionary step
GOOD = 0.42                        # a pair "supports" a target if its form needs <= GOOD * bits(target)
KEEP, FRAC = 80, 0.72              # forms kept per target, and their maximum relative description length
CMAX, MMAX = 1 << 22, 1 << 27      # bounds on |c1|, |c2| and m
NONE_COST = 16                     # cost (half-instructions) of leaving a target without a form
CP_TIME = 15.0


def bl(x):
    return abs(int(x)).bit_length()


def _nbits(x):
    return np.ceil(np.log2(np.abs(x).astype(np.float64) + 1.0))


def _divisors(n, lo):
    out = set()
    i = 1
    while i * i <= n:
        if n % i == 0:
            if i >= lo:
                out.add(i)
            if n // i >= lo:
                out.add(n // i)
        i += 1
    return out


def vote(targets, lo=LO, hi=HI):
    """Residue-vote score of every d in [lo, hi)."""
    d = np.arange(lo, hi, dtype=np.int64)
    lnd = np.log(d.astype(np.float64))
    S = np.zeros(len(d))
    for t in targets:
        if t < 4 * hi:
            continue
        r = np.int64(t) % d
        r = np.minimum(r, d - r)
        S += lnd - np.log(2.0 * r + 1.0)
    return S


def candidates(targets, lo=LO, hi=HI):
    S = vote(targets, lo, hi)
    top = [int(i) + lo for i in np.argsort(-S)[:NTOP]]
    pool = set(top)
    for x in top[:NTOP // 2]:
        pool |= _divisors(x, lo)
    pool = [x for x in pool if lo <= x < hi]
    ranked = sorted(pool, key=lambda x: -float(S[x - lo]))[:NCAP]
    return np.array(sorted(ranked), dtype=np.int64)


def pair_bits(t, A):
    """Matrix [i, j] (i <= j): bits needed to write t as (A[i]*A[j] + c1)*m + c2; 1e9 where no form exists."""
    P = A[:, None] * A[None, :]
    best = np.full(P.shape, 1e9)
    m0 = t // P
    for dm in (0, 1):
        m = m0 + dm
        ok = (m >= 1) & (m < MMAX)
        mm = np.where(ok, m, 1)
        R = t - P * mm
        b0 = _nbits(mm) * (mm > 1) + _nbits(R)
        q = R // mm
        b1 = _nbits(mm) + _nbits(q) + _nbits(R - q * mm)
        b2 = _nbits(mm) + _nbits(q + 1) + _nbits(R - (q + 1) * mm)
        b = np.minimum(b0, np.where(mm > 1, np.minimum(b1, b2), 1e9))
        best = np.minimum(best, np.where(ok, b, 1e9))
    best[np.tril_indices(len(A), -1)] = 1e9
    return best


def forms_for(t, C):
    """Candidate forms (a, b, m, c1, c2) of one target over the helper list C, shortest first."""
    out = {}
    for i, a in enumerate(C):
        for b in C[i:]:
            P = a * b
            if P > t + CMAX:
                continue
            m0 = t // P
            for m in (m0, m0 + 1):
                if m < 1 or m > MMAX:
                    continue
                R = t - P * m
                opts = [(0, R)]
                if m > 1:
                    q = R // m
                    opts += [(q, R - q * m), (q + 1, R - (q + 1) * m)]
                for c1, c2 in opts:
                    if abs(c1) > CMAX or abs(c2) > CMAX:
                        continue
                    out[(a, b, m, c1, c2)] = bl(m) * (m > 1) + bl(c1) + bl(c2)
    best = sorted(out.items(), key=lambda kv: kv[1])[:KEEP]
    return [k for k, bits in best if bits <= FRAC * bl(t)]


def _atom_cost(kind, v, starts):
    """Rough build cost in half-instructions."""
    if v in starts or v <= 1:
        return 0
    if kind == 'prod':
        return 2
    if kind == 'helper':
        return 7
    return 2 if v < 256 else 3 if v < (1 << 14) else 4


def _atoms_of(f):
    a, b, m, c1, c2 = f
    need = [('helper', a), ('helper', b), ('prod', a * b)]
    priv = 0
    if m > 1:
        need.append(('const', m)); priv += 2
    if c1:
        need.append(('const', abs(c1))); priv += 2
    if c2:
        need.append(('const', abs(c2))); priv += 2
    return need, priv


def _pick_cpsat(forms, starts):
    model = cp_model.CpModel()
    atoms, obj, X = {}, [], {}
    for t, F in forms.items():
        z = model.NewBoolVar('z')
        xs = [z]
        obj.append(NONE_COST * z)
        for f in F:
            x = model.NewBoolVar('x')
            xs.append(x)
            X[(t, f)] = x
            need, priv = _atoms_of(f)
            for k in need:
                if k not in atoms:
                    atoms[k] = model.NewBoolVar('y')
                    obj.append(_atom_cost(k[0], k[1], starts) * atoms[k])
                model.AddImplication(x, atoms[k])
            obj.append(priv * x)
        model.AddExactlyOne(xs)
    model.Minimize(sum(obj))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = CP_TIME
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 0
    st = solver.Solve(model)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {}
    return {t: f for (t, f), x in X.items() if solver.Value(x)}


def _pick_greedy(forms, starts):
    """Coordinate descent on the same objective (used when ortools is not installed)."""
    chosen = {t: None for t in forms}
    use = {}

    def marginal(f):
        need, priv = _atoms_of(f)
        return priv + sum(_atom_cost(k[0], k[1], starts) for k in need if use.get(k, 0) == 0)

    def add(f, s):
        for k in _atoms_of(f)[0]:
            use[k] = use.get(k, 0) + s

    for t, F in forms.items():                     # start from the shortest form of every target
        if F:
            chosen[t] = F[0]
            add(F[0], +1)
    for _ in range(12):
        changed = False
        for t, F in forms.items():
            cur = chosen[t]
            if cur is not None:
                add(cur, -1)
            best, bc = None, NONE_COST
            for f in F:
                c = marginal(f)
                if c < bc:
                    best, bc = f, c
            if best is not None:
                add(best, +1)
            if best != cur:
                changed = True
            chosen[t] = best
        if not changed:
            break
    return {t: f for t, f in chosen.items() if f is not None}


def fit(starts, targets):
    """Returns (helpers, constants, chosen_forms, n_big_targets)."""
    starts = set(starts)
    T = sorted(set(targets) - starts)
    big = [t for t in T if t >= BIG]
    if len(big) < 4:
        return [], [], {}, len(big)
    A = candidates(T)
    if len(A) < 2:
        return [], [], {}, len(big)
    support = np.zeros(len(A))
    for t in big:
        g = pair_bits(np.int64(t), A) <= GOOD * bl(t)
        ii, jj = np.nonzero(g)
        hit = np.zeros(len(A), bool)
        hit[ii] = True
        hit[jj] = True
        support += hit
    order = sorted(range(len(A)), key=lambda i: (-support[i], -int(A[i])))
    fams = []                                      # divisibility families, led by the member with most support
    for i in order:
        x = int(A[i])
        if support[i] < 2:
            break
        for f in fams:
            if x % f[0][0] == 0 or f[0][0] % x == 0:
                if support[i] >= f[0][1] - 2 and len(f) < PER_FAMILY:
                    f.append((x, support[i]))
                break
        else:
            if len(fams) < NFAM:
                fams.append([(x, support[i])])
    C = sorted({x for f in fams for x, _ in f})
    if not C:
        return [], [], {}, len(big)
    forms = {t: forms_for(t, C) for t in big}
    chosen = _pick_cpsat(forms, starts) if HAVE_ORTOOLS else _pick_greedy(forms, starts)
    helpers, consts = set(), set()
    for f in chosen.values():
        a, b, m, c1, c2 = f
        helpers.update((a, b))
        for c in (m, abs(c1), abs(c2)):
            if c > 1 and c not in starts:
                consts.add(c)
    return sorted(helpers), sorted(consts - helpers), chosen, len(big)


# ----------------------------------------------------------------------------- stage 2: nested forms + chain cost
M2MAX = 4096
C1MAX = 1 << 14
NESTED_KEEP = 24
UNFIT_COST = 8.0
HELPER_FREE = 3.5
SMALL = 1 << 13
NESTED_BUDGET = 6.0                # seconds of local search per call


def _extra(z):
    return 0.5 if z < 64 else 1.0 if z < 4096 else 1.5 if z < (1 << 14) else 2.0


def chain_cost(need, base):
    """Instructions to build every value of `need` starting from `base`, in greedy waves."""
    pool = set(base)
    rem = set(need) - pool
    cost = 0.0
    while rem:
        got = []
        for z in rem:
            if z == 1:
                got.append(z)
                continue
            for x in pool:
                if (z - x) in pool or (z + x) in pool or (x - z) in pool or (z * x) in pool \
                        or (x > 1 and z % x == 0 and (z // x) in pool):
                    got.append(z)
                    break
        if got:
            cost += len(got)
            pool.update(got)
            rem.difference_update(got)
        else:
            z = min(rem)
            cost += 1.0 + _extra(z)
            pool.add(z)
            rem.discard(z)
    return cost


def nested_forms(t, H):
    """Forms (a, b, m1, c1, m2, c2) with t = (a*b*m1 + c1)*m2 + c2, shortest description first."""
    out = {}
    m2 = np.arange(1, M2MAX + 1, dtype=np.int64)
    r = np.int64(t) % m2
    u0 = (np.int64(t) - r) // m2
    for i, a in enumerate(H):
        for b in H[i:]:
            P = a * b
            if P > t:
                continue
            c1max = min(C1MAX, P >> 11)
            for u, c2 in ((u0, r), (u0 + 1, r - m2)):
                q = u // P
                for mm in (q, q + 1):
                    c1 = u - P * mm
                    ok = (mm >= 1) & (mm <= MMAX) & (np.abs(c1) <= c1max)
                    if c2 is not r:
                        ok &= (m2 > 1)
                    for k in np.nonzero(ok)[0]:
                        f = (a, b, int(mm[k]), int(c1[k]), int(m2[k]), int(c2[k]))
                        out[f] = bl(f[2]) * (f[2] > 1) + bl(f[3]) + bl(f[4]) * (f[4] > 1) + bl(f[5])
    best = sorted(out.items(), key=lambda kv: kv[1])
    return [k for k, bits in best if bits <= FRAC * bl(t)][:NESTED_KEEP]


def helper_options(h, H, univ, keep=14):
    """Decompositions h = x*y + z whose ingredients are mostly values the targets already need."""
    out = {}
    for x in range(2, SMALL):
        if x * x > h + SMALL:
            break
        y0 = h // x
        for y in (y0, y0 + 1):
            z = h - x * y
            if y < x or y >= (1 << 16) or abs(z) >= SMALL:
                continue
            known = (x in univ) + (y in univ) + (z == 0 or abs(z) in univ)
            out[(x, y, z)] = (-known, bl(x) + bl(y) + bl(z))
    for g in H:                                        # a helper built on a smaller helper
        if g >= h:
            continue
        q0 = h // g
        for q in (q0, q0 + 1):
            z = h - g * q
            if 1 < q < SMALL and abs(z) < SMALL:
                out[(q, g, z)] = (-3 if (q in univ and (z == 0 or abs(z) in univ)) else -2, bl(q) + bl(z))
    best = sorted(out.items(), key=lambda kv: kv[1])[:keep]
    return [k for k, sc in best if sc[0] <= -2]


def fit_nested(starts, targets, H, helper_forms=False, budget=None, seed=0):
    """Returns (constants, chosen_forms). `helper_forms` also lets the search pick how each helper is built."""
    budget = NESTED_BUDGET if budget is None else budget
    rng = random.Random(seed)
    S = set(starts)
    T = sorted(set(targets) - S)
    Hs = set(H)
    base = set(S) if helper_forms else (S | Hs)
    opts = {}
    for i, t in enumerate(T):
        if t < BIG:
            continue
        fs = []
        for a, b, m1, c1, m2, c2 in nested_forms(t, H):
            atoms = [c for c, on in ((m1, m1 > 1), (abs(c1), c1 != 0), (m2, m2 > 1), (abs(c2), c2 != 0)) if on]
            fs.append((float(len(atoms)), a * b, frozenset(c for c in atoms if c not in base and c not in Hs),
                       (a, b, m1, c1, m2, c2)))
        for c, u in sorted((t - u, u) for u in T[:i] if 0 < t - u <= CMAX)[:3]:      # t = smaller target + c
            fs.append((1.0, None, frozenset([c]) - base - Hs, ('near', u, c)))
        if fs:
            opts[('t', t)] = fs
    if helper_forms:
        univ = set(S) | set(range(1, 33))
        for fs in opts.values():
            for f in fs:
                univ |= f[2]
        for h in H:
            opts[('h', h)] = [
                (1.0 + (z != 0), None, frozenset(c for c in (x, y, abs(z)) if c > 0 and c not in base and c not in Hs),
                 ('helper', x, y, z))
                for x, y, z in helper_options(h, H, univ)]
    order = list(opts)
    if not order:
        return [], {}
    cache = {}

    def total(sel):
        priv, prods, need = 0.0, set(), set()
        for it in order:
            k = sel[it]
            if k < 0:
                priv += UNFIT_COST if it[0] == 't' else HELPER_FREE
                continue
            p, prod, nd, _ = opts[it][k]
            priv += p
            need |= nd
            if prod is not None:
                prods.add(prod)
        key = frozenset(need)
        if key not in cache:
            cache[key] = chain_cost(key, base)
        return priv + len(prods) + cache[key]

    sel = {it: (0 if it[0] == 't' else -1) for it in order}
    best = dict(sel)
    best_c = cur_c = total(sel)
    t0 = time.time()
    while time.time() - t0 < budget:
        improved = False
        its = order[:]
        rng.shuffle(its)
        for it in its:
            k0 = sel[it]
            bk, bc = k0, cur_c
            for k in range(-1, len(opts[it])):
                if k == k0:
                    continue
                sel[it] = k
                c = total(sel)
                if c < bc - 1e-9:
                    bk, bc = k, c
            sel[it] = bk
            if bk != k0:
                cur_c = bc
                improved = True
            if time.time() - t0 > budget:
                break
        if cur_c < best_c - 1e-9:
            best_c, best = cur_c, dict(sel)
        if not improved:                               # kick: re-randomise three items and descend again
            sel = dict(best)
            for it in rng.sample(order, min(3, len(order))):
                sel[it] = rng.randrange(-1, len(opts[it]))
            cur_c = total(sel)
    need, chosen = set(), {}
    for it in order:
        if best[it] >= 0:
            need |= opts[it][best[it]][2]
            if it[0] == 't':
                chosen[it[1]] = opts[it][best[it]][3]
    return sorted(need), chosen

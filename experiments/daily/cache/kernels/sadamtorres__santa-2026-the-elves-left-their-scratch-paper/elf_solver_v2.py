"""Elf Calculator solver v2 (Santa 2026) - Python + numba.

Upgrades over v1 (155,988):
  1. Cycle-safe solve_value/emit (fixes RecursionError on scored_0016/0192/0899).
  2. Two-phase best(): near-(t//A) scan across ALL A (including (1,2) and (2,2) around sqrt(t))
     + per-A capped wide scan + exact searchsorted neighbors for kind=4 (A+B) & kind=5 (A-B).
  3. 3x-5x faster enum_recipes(): min_x = t // (max_val + 1), dynamic cut, symmetry skip.
  4. Smarter joint_pick(): compares joint-adjusted score against be + joint_tol.
  5. Conditional PALETTE for independent puzzles (max(starts) > 50) + diverse portfolio configs
     varying (seed, cap, palette, E0, RBITS, joint_tol).
  6. Post-optimization ONLY ONCE on the winning program (or existing submission.csv):
     improve_deep (level 2 + wide) + targeted LNS (consecutive windows + top-8 expensive targets).
"""
import heapq
import math
import random
import numpy as np
from numba import njit

TBITS = 24
TSIZE = 1 << TBITS
TMASK = TSIZE - 1
VMASK = (1 << 60) - 1
TMAXN = 7500000
PAIRBUDGET = 6000000
ENTBUDGET = 7000000
HORNER_MAX = 150000
PRBUDGET = 500000
CAP = 100
IMPROVE_LEVEL = 1
IMPROVE_PASSES = 3
WIDE = True
DEEP_EXPIRE = 3
WIDE_EXPIRE = 3
LNS_POOL = 115
LNS_EXTRA = 20
PAL_POW = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 40, 48)
PAL_SMALL = (3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 31)
PAL_POW_SMALL = (1, 2, 3, 4, 5, 6, 8, 10)
PAL_SMALL_SMALL = (3, 5, 7)
PAL_MIN_LIMIT = 100000
JOINT = True
JOINT_SLACK = 1
JOINT_MAXREC = 4000
JOINT_LAMBDA = 0.75
JOINT_BMAX = 4.0
EXPIRE = 3
# (seed, cap, palette [False / 'small' / True], e0, rbits, joint_tol, use_joint_score, jlambda)
# Chosen from the family grid on the 184 practice puzzles (tune_by_family). Seeds are new on purpose: runs accumulate
# on the existing submission, and repeating a seed reproduces the same program.
_B = (4.0, 4.0, 0.0, False, 0.70)
PORTFOLIO_BY_FAMILY = {
    # pool 127: at 150 these puzzles need 51-54 live registers and were being re-solved at 127 anyway
    'independent':    [(2, 127, 'small') + _B, (3, 127, 'small') + _B],
    'mixed':          [(2, 150, False, 3.5, 6.0, 0.0, False, 0.70), (3, 150, False) + _B],
    'shared':         [(0, 150, 'small') + _B, (2, 150, False) + _B, (3, 150, False) + _B, (2, 150, 'small') + _B],
    'multiplicative': [(2, 150, False) + _B, (3, 150, False) + _B, (4, 150, False, 3.5, 6.0, 0.0, False, 0.70),
                       (5, 150, False) + _B, (0, 150, 'small') + _B],
}
PORTFOLIO_INDEP = PORTFOLIO_BY_FAMILY['independent']
PORTFOLIO_OTHER = PORTFOLIO_BY_FAMILY['shared']
SEED_SHIFT = 0   # added to every portfolio seed; the runner sets it
FAMILY_OF = {}   # puzzle id -> family (filled by the runner from the classifier's predictions)
ADD, SUB, MUL, DIV = 0, 1, 2, 3
OPS = "+-*/"


# ----------------------------------------------------------------------------- hash table
@njit(cache=True)
def _h(k):
    return np.int64((np.uint64(k) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - TBITS))


@njit(cache=True)
def _cand(t, w, c, L):
    if c == 0:
        if t > w:
            return True, t - w, t - w, w, ADD
    elif c == 1:
        if t <= L - w:
            return True, t + w, t + w, w, SUB
    elif c == 2:
        if w > t:
            return True, w - t, w, w - t, SUB
    elif c == 3:
        if w > 1 and t % w == 0:
            return True, t // w, t // w, w, MUL
    elif c == 4:
        if w > 1 and t <= L // w:
            return True, t * w, t * w, w, DIV
    else:
        if t > 1 and w > t and w % t == 0:
            return True, w // t, w, w // t, DIV
    return False, 0, 0, 0, 0


@njit(cache=True)
def tfind(keys, k):
    h = _h(k)
    while True:
        e = keys[h]
        if e == 0:
            return -1
        if (e & VMASK) == k:
            return (e >> 60) & 15
        h = (h + 1) & TMASK


@njit(cache=True)
def tins(keys, cnt, k, lvl):
    if cnt[0] > TMAXN:
        return False
    h = _h(k)
    while True:
        e = keys[h]
        if e == 0:
            break
        if (e & VMASK) == k:
            return False
        h = (h + 1) & TMASK
    keys[h] = k | (np.int64(lvl) << 60)
    cnt[cnt[0] + 1] = h
    cnt[0] += 1
    return True


@njit(cache=True)
def decomp(v, L, jmax, vals, offs, keys):
    lvl = tfind(keys, v)
    if lvl <= 0:
        return lvl, 0, 0, 0
    if v == 1:
        return lvl, vals[0], vals[0], DIV
    for i in range(0, jmax + 1):
        l = lvl - 1 - i
        if l < i:
            break
        for p in range(offs[i], offs[i + 1]):
            w = vals[p]
            for c in range(6):
                ok, z, a, b, op = _cand(v, w, c, L)
                if ok:
                    h = tfind(keys, z)
                    if h >= 0 and h <= l:
                        return lvl, a, b, op
    if v % 2 == 0:
        h = tfind(keys, v // 2)
        if h >= 0 and h < lvl:
            return lvl, v // 2, v // 2, ADD
    r = np.int64(math.sqrt(float(v)))
    for q in (r - 1, r, r + 1):
        if q > 1 and q * q == v:
            h = tfind(keys, q)
            if h >= 0 and h < lvl:
                return lvl, q, q, MUL
    return -2, 0, 0, 0


# ----------------------------------------------------------------------------- forward levels
@njit(cache=True)
def _gen2(x, y, lvl, L, keys, cnt, vals, n):
    if x <= L - y and tins(keys, cnt, x + y, lvl):
        vals[n] = x + y
        n += 1
    if x <= L // y and tins(keys, cnt, x * y, lvl):
        vals[n] = x * y
        n += 1
    if x > y:
        if tins(keys, cnt, x - y, lvl):
            vals[n] = x - y
            n += 1
        if y > 1 and x % y == 0 and tins(keys, cnt, x // y, lvl):
            vals[n] = x // y
            n += 1
    elif y > x:
        if tins(keys, cnt, y - x, lvl):
            vals[n] = y - x
            n += 1
        if x > 1 and y % x == 0 and tins(keys, cnt, y // x, lvl):
            vals[n] = y // x
            n += 1
    else:
        if tins(keys, cnt, 1, lvl):
            vals[n] = 1
            n += 1
    return n


@njit(cache=True)
def build(pool, L, keys, cnt, vals, offs, max_level):
    for q in range(cnt[0]):
        keys[cnt[q + 1]] = 0
    cnt[0] = 0
    n = 0
    for v in pool:
        if tins(keys, cnt, v, 0):
            vals[n] = v
            n += 1
    vals[:n].sort()
    offs[0] = 0
    offs[1] = n
    jmax = 0
    for j in range(1, max_level + 1):
        work = 0
        i = 0
        while 2 * i <= j - 1:
            l = j - 1 - i
            si = offs[i + 1] - offs[i]
            sl = offs[l + 1] - offs[l]
            if i == l:
                work += si * (si + 1) // 2
            else:
                work += si * sl
            i += 1
        if work > PAIRBUDGET or cnt[0] + work > ENTBUDGET:
            break
        start = n
        i = 0
        while 2 * i <= j - 1:
            l = j - 1 - i
            if i == l:
                for p in range(offs[i], offs[i + 1]):
                    for q in range(p, offs[i + 1]):
                        n = _gen2(vals[p], vals[q], j, L, keys, cnt, vals, n)
            else:
                for p in range(offs[i], offs[i + 1]):
                    for q in range(offs[l], offs[l + 1]):
                        n = _gen2(vals[p], vals[q], j, L, keys, cnt, vals, n)
            i += 1
        if j > 1:
            for p in range(offs[j - 1], offs[j]):
                x = vals[p]
                if x <= L - x and tins(keys, cnt, 2 * x, j):
                    vals[n] = 2 * x
                    n += 1
                if x <= L // x and tins(keys, cnt, x * x, j):
                    vals[n] = x * x
                    n += 1
        if cnt[0] > TMAXN:
            break
        vals[start:n].sort()
        offs[j + 1] = n
        jmax = j
        if cnt[0] > ENTBUDGET:
            break
    return jmax


# ----------------------------------------------------------------------------- backward search
@njit(cache=True)
def _scan_leaf(t, k, L, jmax, vals, offs, keys, steps, sp):
    h = tfind(keys, t)
    if h >= 0 and h <= k:
        return sp
    if k <= jmax:
        return -1
    for i in range(0, jmax + 1):
        if 2 * i + 1 > k:
            break
        l = k - 1 - i
        for p in range(offs[i], offs[i + 1]):
            w = vals[p]
            for c in range(6):
                ok, z, a, b, op = _cand(t, w, c, L)
                if ok:
                    h = tfind(keys, z)
                    if h >= 0 and h <= l:
                        steps[sp, 0] = t
                        steps[sp, 1] = a
                        steps[sp, 2] = b
                        steps[sp, 3] = op
                        return sp + 1
    return -1


@njit(cache=True)
def scan(t, k, L, jmax, vals, offs, keys, steps, sp):
    if k <= jmax + 1:
        return _scan_leaf(t, k, L, jmax, vals, offs, keys, steps, sp)
    h = tfind(keys, t)
    if h >= 0 and h <= k:
        return sp
    for i in range(0, jmax + 1):
        if 2 * i + 1 > k:
            break
        l = k - 1 - i
        for p in range(offs[i], offs[i + 1]):
            w = vals[p]
            for c in range(6):
                ok, z, a, b, op = _cand(t, w, c, L)
                if ok:
                    if l <= jmax:
                        h = tfind(keys, z)
                        sp2 = sp if (h >= 0 and h <= l) else -1
                    else:
                        sp2 = _scan_leaf(z, l, L, jmax, vals, offs, keys, steps, sp)
                    if sp2 >= 0:
                        steps[sp2, 0] = t
                        steps[sp2, 1] = a
                        steps[sp2, 2] = b
                        steps[sp2, 3] = op
                        return sp2 + 1
    return -1


@njit(cache=True)
def round_search(targets, skip, L, jmax, vals, offs, keys, steps):
    for k in range(1, jmax + 3):
        for ti in range(len(targets)):
            if k == jmax + 2 and skip[ti] != 0:
                continue
            sp = scan(targets[ti], k, L, jmax, vals, offs, keys, steps, 0)
            if sp >= 0:
                return ti, sp
            if k == jmax + 2:
                skip[ti] = 1
    return -1, 0


@njit(cache=True)
def scan_wide(t, k, L, jmax, vals, offs, keys, steps):
    for i in range(jmax, -1, -1):
        l = k - 1 - i
        if l > jmax:
            break
        if l < i:
            continue
        for p in range(offs[i], offs[i + 1]):
            w = vals[p]
            for c in range(6):
                ok, z, a, b, op = _cand(t, w, c, L)
                if ok:
                    h = tfind(keys, z)
                    if h >= 0 and h <= l:
                        steps[0, 0] = t
                        steps[0, 1] = a
                        steps[0, 2] = b
                        steps[0, 3] = op
                        return 1
    return -1


@njit(cache=True)
def wide_search(targets, skip, L, jmax, vals, offs, keys, steps):
    for k in range(jmax + 3, 2 * jmax + 2):
        for ti in range(len(targets)):
            if skip[ti] >= k:
                continue
            if scan_wide(targets[ti], k, L, jmax, vals, offs, keys, steps) >= 0:
                return ti
            skip[ti] = k
    return -1


@njit(cache=True)
def search_value(t, L, jmax, vals, offs, keys, steps):
    for k in range(1, jmax + 3):
        sp = scan(t, k, L, jmax, vals, offs, keys, steps, 0)
        if sp >= 0:
            return sp
    return -1


# ----------------------------------------------------------------------------- decomposition of big targets (V2)
@njit(cache=True)
def _ebits(y, jmax, keys, e0, rbits):
    h = tfind(keys, y)
    if h >= 0:
        return float(h)
    return max(float(jmax + 1), e0 + (math.log2(float(y)) - 20.0) / rbits)


@njit(cache=True)
def best(t, L, jmax, vals, offs, keys, e0, rbits):
    """Best reduction of t.
    kinds:
      0: t = A*B + C   1: t = A*B - C
      2: t = B*A + C   3: t = B*A - C (B subgoal)
      4: t = B + A     5: t = A - B   (B subgoal)
    """
    best_e = 1e18
    kind = -1
    bA = np.int64(0)
    bB = np.int64(0)
    bC = np.int64(0)
    exact = False

    sq_t = np.int64(math.sqrt(float(t)))
    budget = PRBUDGET

    # --- Phase 1: Tight near-(t//A) search across ALL (i, l), including (1, 2) and (2, 2) around sqrt(t)! ---
    for i in range(0, jmax + 1):
        X = vals[offs[i]:offs[i + 1]]
        nx = len(X)
        if nx == 0:
            continue
        # For level 2 (huge), center 50k window around sqrt(t)
        if nx > 50000:
            mid_x = np.searchsorted(X, sq_t)
            p_start = max(0, mid_x - 25000)
            p_end = min(nx, p_start + 50000)
        else:
            p_start = 0
            p_end = nx

        for l in range(i, jmax + 1):
            base = float(i + l + 2)
            if base >= best_e:
                continue
            Y = vals[offs[l]:offs[l + 1]]
            ny = len(Y)
            if ny == 0:
                continue
            for p in range(p_start, p_end):
                A = X[p]
                if A < 2:
                    continue
                q0 = t // A
                if q0 < 1:
                    break
                pos = np.searchsorted(Y, q0)
                q_lo = pos - 3 if pos >= 3 else 0
                q_hi = pos + 4 if pos + 4 <= ny else ny
                for q in range(q_lo, q_hi):
                    B = Y[q]
                    if B < 2 or (i == l and B < A) or A > L // B:
                        continue
                    P = A * B
                    if P == t:
                        continue
                    if P > t:
                        C = P - t
                        kd = 1
                    else:
                        C = t - P
                        kd = 0
                    h = tfind(keys, C)
                    if h >= 0:
                        c = base + h
                        ex = True
                    else:
                        if C > t // 4:
                            continue
                        c = base + max(float(jmax + 1), e0 + (math.log2(float(C)) - 20.0) / rbits)
                        ex = False
                    if c < best_e or (c == best_e and ex and not exact):
                        best_e = c
                        kind = kd
                        bA = A
                        bB = B
                        bC = C
                        exact = ex

    # --- Phase 2: Wide exact-C scan for i <= 1 with per-A cap so tiny A never starves big A! ---
    for i in range(0, min(jmax + 1, 2)):
        X = vals[offs[i]:offs[i + 1]]
        nx = len(X)
        if nx == 0:
            continue
        for l in range(i, jmax + 1):
            base = float(i + l + 2)
            if base >= best_e or budget <= 0:
                continue
            Y = vals[offs[l]:offs[l + 1]]
            ny = len(Y)
            if ny == 0:
                continue
            for p in range(nx):
                A = X[p]
                if A < 2:
                    continue
                if budget <= 0:
                    break
                lo = t // 2 // A
                hi = (L if t > L // 2 else 2 * t) // A
                if hi < 2:
                    break
                q_lo = np.searchsorted(Y, max(lo, np.int64(2)))
                q_hi = np.searchsorted(Y, hi + 1)
                # Cap per-A scan around t//A so one tiny A never burns PRBUDGET
                if q_hi - q_lo > 220:
                    mid = np.searchsorted(Y, t // A)
                    q_lo = max(q_lo, mid - 110)
                    q_hi = min(q_hi, q_lo + 220)
                for q in range(q_lo, q_hi):
                    B = Y[q]
                    if (i == l and B < A) or A > L // B:
                        continue
                    budget -= 1
                    if budget <= 0:
                        break
                    P = A * B
                    if P == t:
                        continue
                    if P > t:
                        C = P - t
                        kd = 1
                    else:
                        C = t - P
                        kd = 0
                    h = tfind(keys, C)
                    if h >= 0:
                        c = base + h
                        if c < best_e or (c == best_e and not exact):
                            best_e = c
                            kind = kd
                            bA = A
                            bB = B
                            bC = C
                            exact = True

    # --- Phase 3: Exact closest additive neighbors (kind=4: t=x+B, kind=5: t=x-B) without stride skipping! ---
    for i in range(0, jmax + 1):
        if float(i + 1) >= best_e:
            continue
        seg = vals[offs[i]:offs[i + 1]]
        ns = len(seg)
        if ns == 0:
            continue
        pos = np.searchsorted(seg, t)
        # 16 closest x < t (kind 4: t = x + (t - x))
        lo_k = pos - 16 if pos >= 16 else 0
        for q in range(lo_k, pos):
            x = seg[q]
            if x > t // 2 and x < t:
                c = float(i + 1) + _ebits(t - x, jmax, keys, e0, rbits)
                if c < best_e:
                    best_e = c
                    kind = 4
                    bA = x
                    bB = t - x
                    bC = 0
                    exact = False
        # 16 closest x > t (kind 5: t = x - (x - t), requiring x - t < t)
        hi_k = pos + 16 if pos + 16 <= ns else ns
        for q in range(pos, hi_k):
            x = seg[q]
            if x > t and x - t < t:
                c = float(i + 1) + _ebits(x - t, jmax, keys, e0, rbits)
                if c < best_e:
                    best_e = c
                    kind = 5
                    bA = x
                    bB = x - t
                    bC = 0
                    exact = False

    # --- Phase 4: Horner reduction (kind 2: t=y*x+r, kind 3: t=(y+1)*x-(x-r)) ---
    for i in range(0, jmax + 1):
        if i + 1 + jmax + 1 > best_e:
            continue
        stride = max(1, (offs[i + 1] - offs[i]) // HORNER_MAX)
        for p in range(offs[i], offs[i + 1], stride):
            x = vals[p]
            if x < 2 or x >= t:
                continue
            y = t // x
            r = t % x
            c = float(i + 1)
            ok = True
            if r != 0:
                h = tfind(keys, r)
                if h >= 0:
                    c += h + 1
                else:
                    ok = False
            if ok:
                c += _ebits(y, jmax, keys, e0, rbits)
                if c < best_e:
                    best_e = c
                    kind = 2
                    bA = x
                    bB = y
                    bC = r
                    exact = False
            if r != 0 and y + 1 <= L // x:
                h = tfind(keys, x - r)
                if h >= 0:
                    c = float(i + 1 + h + 1) + _ebits(y + 1, jmax, keys, e0, rbits)
                    if c < best_e:
                        best_e = c
                        kind = 3
                        bA = x
                        bB = y + 1
                        bC = x - r
                        exact = False
    return best_e, kind, bA, bB, bC, exact


@njit(cache=True)
def enum_recipes(t, L, jmax, vals, offs, keys, out, maxcost, jslack):
    """Fast exact enumeration of t = x*y +- r with x, y, r in the table."""
    n = 0
    cmin = 99
    # Max value in table: skips all tiny x where y = t // x > max_val!
    max_val = np.int64(1)
    for jj in range(jmax + 1):
        if offs[jj + 1] > offs[jj]:
            mv = vals[offs[jj + 1] - 1]
            if mv > max_val:
                max_val = mv
    min_x = t // (max_val + 1)
    if min_x < 2:
        min_x = np.int64(2)

    for i in range(0, jmax + 1):
        cut = min(maxcost, cmin + jslack)
        if i + 1 > cut:
            break
        seg = vals[offs[i]:offs[i + 1]]
        if len(seg) == 0:
            continue
        p0 = offs[i] + np.searchsorted(seg, min_x)
        p1 = offs[i] + np.searchsorted(seg, t)
        for p in range(p0, p1):
            x = vals[p]
            y = t // x
            r = t - x * y
            hy = tfind(keys, y)
            if hy >= 0:
                # Skip exact symmetric duplicate (y, x) already seen
                if not (r < y and (hy < i or (hy == i and y < x))):
                    if r == 0:
                        c = i + hy + 1
                        if c < cmin:
                            cmin = c
                            cut = min(maxcost, cmin + jslack)
                        if c <= cut and n < len(out):
                            out[n, 0] = x; out[n, 1] = y; out[n, 2] = 0; out[n, 3] = 0
                            out[n, 4] = c; out[n, 5] = i; out[n, 6] = hy; out[n, 7] = 0
                            n += 1
                    elif i + hy + 2 <= cut:
                        hr = tfind(keys, r)
                        if hr >= 0:
                            c = i + hy + hr + 2
                            if c < cmin:
                                cmin = c
                                cut = min(maxcost, cmin + jslack)
                            if c <= cut and n < len(out):
                                out[n, 0] = x; out[n, 1] = y; out[n, 2] = r; out[n, 3] = 0
                                out[n, 4] = c; out[n, 5] = i; out[n, 6] = hy; out[n, 7] = hr
                                n += 1
            if r != 0 and y + 1 <= L // x:
                y2 = y + 1
                hy = tfind(keys, y2)
                if hy >= 0 and i + hy + 2 <= cut:
                    r2 = x * y2 - t
                    if not (r2 < y2 and (hy < i or (hy == i and y2 < x))):
                        hr = tfind(keys, r2)
                        if hr >= 0:
                            c = i + hy + hr + 2
                            if c < cmin:
                                cmin = c
                                cut = min(maxcost, cmin + jslack)
                            if c <= cut and n < len(out):
                                out[n, 0] = x; out[n, 1] = y2; out[n, 2] = r2; out[n, 3] = 1
                                out[n, 4] = c; out[n, 5] = i; out[n, 6] = hy; out[n, 7] = hr
                                n += 1
    return n, cmin


def joint_pick(tl, L, jmax, T, jslack=JOINT_SLACK, jlambda=JOINT_LAMBDA):
    per = []
    cmins = []
    for ti, t in enumerate(tl):
        n, cmin = enum_recipes(t, L, jmax, T.vals, T.offs, T.keys, T.rec, 99, jslack)
        if n == 0:
            per.append(None)
            cmins.append(99)
            continue
        arr = T.rec[:n]
        arr = arr[arr[:, 4] <= cmin + jslack]
        if len(arr) > JOINT_MAXREC:
            arr = arr[np.argsort(arr[:, 4], kind="stable")[:JOINT_MAXREC]]
        per.append(arr.copy())
        cmins.append(int(cmin))
    if all(a is None for a in per):
        return None
    V = []
    for ti, arr in enumerate(per):
        if arr is None:
            continue
        for col, lcol in ((0, 5), (1, 6), (2, 7)):
            m = arr[:, lcol] >= 1
            if m.any():
                k = int(m.sum())
                V.append(np.stack([arr[m, col], np.full(k, ti, np.int64), arr[m, 4], arr[m, lcol]], axis=1))
    best_pick = None
    if V:
        V = np.concatenate(V)
        o = np.lexsort((V[:, 2] - V[:, 3], V[:, 1], V[:, 0]))
        V = V[o]
        first = np.ones(len(V), bool)
        first[1:] = (V[1:, 0] != V[:-1, 0]) | (V[1:, 1] != V[:-1, 1])
        V = V[first]
        cm = np.array(cmins, np.int64)[V[:, 1]]
        gain = np.maximum(0, cm - (V[:, 2] - V[:, 3]))
        key = V[:, 0]
        uniq, start = np.unique(key, return_index=True)
        tot = np.add.reduceat(gain, start)
        pair = {}
        for v, ti, g in zip(V[:, 0].tolist(), V[:, 1].tolist(), gain.tolist()):
            if g:
                pair[(v, ti)] = g
        total = dict(zip(uniq.tolist(), tot.tolist()))
    else:
        total = {}
        pair = {}
    for ti, arr in enumerate(per):
        if arr is None:
            continue
        cand = arr[arr[:, 4] <= cmins[ti] + jslack]
        for row in cand.tolist():
            x, y, r, sg, c, lx, ly, lr = row
            b = 0.0
            for v, lv in ((x, lx), (y, ly), (r, lr)):
                if lv >= 1:
                    b += total.get(v, 0) - pair.get((v, ti), 0)
            score = c - jlambda * min(b, JOINT_BMAX)
            if best_pick is None or score < best_pick[0]:
                best_pick = (score, tl[ti], x, y, r, sg, c)
    return best_pick


# ----------------------------------------------------------------------------- tables & helpers
class _Tables:
    def __init__(self):
        self.keys = np.zeros(TSIZE, np.int64)
        self.cnt = np.zeros(TMAXN + 4096, np.int64)
        self.vals = np.zeros(TMAXN + 4096, np.int64)
        self.offs = np.zeros(16, np.int64)
        self.steps = np.zeros((64, 4), np.int64)
        self.rec = np.zeros((400000, 8), np.int64)


_T = None


def _tables():
    global _T
    if _T is None:
        _T = _Tables()
    return _T


def _apply(a, b, op):
    return (a + b, a - b, a * b, a // b)[op]


def reg_to_values(starts, reg_prog, nreg=48):
    """Convert an existing register-level program back to value-level (res, a, b, op)."""
    reg = [None] * nreg
    for i, v in enumerate(starts):
        reg[i] = v
    out = []
    for op_s, i, j, d in reg_prog:
        a, b = reg[i], reg[j]
        op = OPS.index(op_s)
        v = _apply(a, b, op)
        out.append((v, a, b, op))
        reg[d] = v
    return out


def _palette(starts, L, small=False):
    have = set(starts)
    ops = []

    def make(v, a, b, op):
        if v not in have and 1 <= v <= L:
            ops.append((v, a, b, op))
            have.add(v)

    make(1, starts[0], starts[0], DIV)

    def power(k):
        v = 1 << k
        if v in have or v > L:
            return
        if k == 1:
            make(2, 1, 1, ADD)
            return
        power(k // 2)
        power(k - k // 2)
        make(v, 1 << (k // 2), 1 << (k - k // 2), MUL)

    for k in (PAL_POW_SMALL if small else PAL_POW):
        power(k)
    for v in (PAL_SMALL_SMALL if small else PAL_SMALL):
        if v in have or v > L:
            continue
        done = False
        for a in sorted(have):
            if a < v and (v - a) in have:
                make(v, a, v - a, ADD)
                done = True
                break
        if not done:
            for a in sorted(have):
                if a > v and (a - v) in have:
                    make(v, a, a - v, SUB)
                    break
    return ops, [v for v, a, b, op in ops]


def dce(starts, targets, prog):
    needed = set(targets)
    keep = []
    seen = set(starts)
    firsts = []
    for res, a, b, op in prog:
        if res in seen:
            continue
        seen.add(res)
        firsts.append((res, a, b, op))
    for res, a, b, op in reversed(firsts):
        if res in needed:
            keep.append((res, a, b, op))
            needed.add(a)
            needed.add(b)
    keep.reverse()
    return keep


# ----------------------------------------------------------------------------- greedy solver (cycle-safe)
def solve_values(
    starts, targets, L, cap=CAP, init_pool=None,
    seed=0, use_palette=False, e0=4.0, rbits=4.0,
    joint_tol=0.0, use_joint_score=False, jlambda=JOINT_LAMBDA
):
    T = _tables()
    pool = sorted(set(starts if init_pool is None else init_pool))
    prog = []
    if use_palette and init_pool is None and L >= PAL_MIN_LIMIT:
        pops, pvals = _palette(starts, L, small=(use_palette == 'small'))
        prog.extend(pops)
        pool = sorted(set(pool) | set(pvals))
    is_start = [True] * len(pool)
    last_used = [0] * len(pool)
    tset = set(targets)
    rem = set(targets) - set(pool)
    order_rng = random.Random(seed * 7919 + len(targets))
    estc = {}
    wide_skip = {}
    deep_skip = {}
    rnd = 0

    while rem:
        rnd += 1
        jmax = int(build(np.array(pool, np.int64), L, T.keys, T.cnt, T.vals, T.offs, 12))
        args = (L, jmax, T.vals, T.offs, T.keys)
        avail = set(pool)
        pidx = {v: i for i, v in enumerate(pool)}
        added = []
        defs = {}

        def touch(v):
            i = pidx.get(v)
            if i is not None:
                last_used[i] = rnd

        def emit(v, visiting):
            if v in avail:
                touch(v)
                return
            if v in visiting:
                raise RuntimeError("cycle on %d" % v)
            visiting.add(v)
            d = defs.get(v)
            if d is None:
                lvl, a, b, op = decomp(v, L, jmax, T.vals, T.offs, T.keys)
                if lvl <= 0:
                    raise RuntimeError("value %d undefined" % v)
                d = (int(a), int(b), int(op))
            emit(d[0], visiting)
            emit(d[1], visiting)
            visiting.discard(v)
            prog.append((v, d[0], d[1], d[2]))
            avail.add(v)
            added.append(v)

        def add_steps(sp):
            for s in range(sp):
                res, a, b, op = (int(x) for x in T.steps[s])
                defs.setdefault(res, (a, b, op))

        def solve_value(v, pending):
            if v in avail or v in defs:
                return
            if v in pending:
                raise RuntimeError("pending cycle on %d" % v)
            pending.add(v)
            try:
                sp = int(search_value(v, *args, T.steps))
                if sp >= 0:
                    ok_acyc = True
                    for s in range(sp):
                        a, b = int(T.steps[s, 1]), int(T.steps[s, 2])
                        if a in pending or b in pending:
                            ok_acyc = False
                            break
                    if ok_acyc:
                        add_steps(sp)
                        return
                if WIDE:
                    for k in range(jmax + 3, 2 * jmax + 2):
                        if scan_wide(v, k, *args, T.steps) >= 0:
                            a, b = int(T.steps[0, 1]), int(T.steps[0, 2])
                            if a not in pending and b not in pending:
                                add_steps(1)
                                return
                realize(v, best(v, *args, e0, rbits), pending)
            finally:
                pending.discard(v)

        def realize(t, c, pending):
            est, kind, A, B, C, exact = c
            A, B, C = int(A), int(B), int(C)
            if kind < 0:
                raise RuntimeError("no candidate for %d" % t)
            if kind <= 1:
                if not exact:
                    solve_value(C, pending)
                P = A * B
                if tfind(T.keys, P) < 0:
                    defs.setdefault(P, (A, B, MUL))
                defs.setdefault(t, (P, C, ADD if kind == 0 else SUB))
                return
            solve_value(B, pending)
            if kind == 4:
                defs.setdefault(t, (B, A, ADD))
                return
            if kind == 5:
                defs.setdefault(t, (A, B, SUB))
                return
            P = B * A
            if P != B and P != A and tfind(T.keys, P) < 0:
                defs.setdefault(P, (B, A, MUL))
            if kind == 2:
                if C:
                    defs.setdefault(t, (P, C, ADD))
            else:
                defs.setdefault(t, (P, C, SUB))

        tl = sorted(rem)
        if seed:
            order_rng.shuffle(tl)
        dskip = np.array([deep_skip.get(t, 0) for t in tl], np.int64)
        ti, sp = round_search(np.array(tl, np.int64), dskip, *args, T.steps)
        for t, sk in zip(tl, dskip):
            deep_skip[t] = int(sk)
        wi = -1
        if ti < 0 and WIDE:
            skip = np.array([wide_skip.get(t, 0) for t in tl], np.int64)
            wi = int(wide_search(np.array(tl, np.int64), skip, *args, T.steps))
            for t, sk in zip(tl, skip):
                wide_skip[t] = int(sk)
        if ti >= 0:
            chosen = tl[ti]
            add_steps(int(sp))
        elif wi >= 0:
            chosen = tl[wi]
            add_steps(1)
        else:
            be = 1e18
            chosen = tl[0]
            for t in tl:
                e = estc.get(t)
                if e is None:
                    e = best(t, *args, e0, rbits)[0]
                    estc[t] = e
                if e < be:
                    be = e
                    chosen = t
            jp = joint_pick(tl, L, jmax, T, JOINT_SLACK, jlambda) if JOINT else None
            jp_cmp = (jp[0] if use_joint_score else jp[6]) if jp is not None else 1e18
            if jp is not None and jp_cmp <= be + joint_tol:
                _, chosen, x, y, r, sg, c = jp
                P = x * y
                if r:
                    if y > 1 and tfind(T.keys, P) < 0:
                        defs.setdefault(P, (x, y, MUL))
                    defs.setdefault(chosen, (P, r, ADD if sg == 0 else SUB))
                else:
                    defs.setdefault(chosen, (x, y, MUL))
            else:
                realize(chosen, best(chosen, *args, e0, rbits), {chosen})
        if rnd % EXPIRE == 0:
            estc.clear()
        if rnd % WIDE_EXPIRE == 0:
            wide_skip.clear()
        if rnd % DEEP_EXPIRE == 0:
            deep_skip.clear()
        emit(chosen, set())
        for v in added:
            pool.append(v)
            is_start.append(False)
            last_used.append(rnd)
            rem.discard(v)
        while len(pool) > cap:
            bi = -1
            bk = None
            for i, v in enumerate(pool):
                if is_start[i]:
                    continue
                key = (last_used[i], 1 if v in tset else 0, -v)
                if bk is None or key < bk:
                    bk = key
                    bi = i
            if bi < 0:
                break
            pool.pop(bi)
            is_start.pop(bi)
            last_used.pop(bi)
    return prog


def regalloc(starts, prog, nreg=48):
    m = len(starts)
    n = len(prog)
    last_use = [-1] * (n + m)
    cur = {}
    for i, v in enumerate(starts):
        cur[v] = i
    src = []
    for i, (res, a, b, op) in enumerate(prog):
        ia, ib = cur[a], cur[b]
        src.append((ia, ib))
        last_use[ia] = i
        last_use[ib] = i
        cur[res] = i + m
    reg_of = [-1] * (n + m)
    free = list(range(nreg - 1, m - 1, -1))
    for i in range(m):
        reg_of[i] = i
        if last_use[i] < 0:
            free.append(i)
    out = []
    for i, (res, a, b, op) in enumerate(prog):
        ia, ib = src[i]
        ra, rb = reg_of[ia], reg_of[ib]
        if last_use[ia] == i:
            free.append(ra)
        if ib != ia and last_use[ib] == i:
            free.append(rb)
        if not free:
            return None
        d = free.pop()
        reg_of[i + m] = d
        out.append([OPS[op], ra, rb, d])
        if last_use[i + m] < 0:
            free.append(d)
    return out


def check_program(starts, targets, L, program, nreg=48):
    if len(program) > 4096:
        return False
    reg = [None] * nreg
    for i, v in enumerate(starts):
        reg[i] = v
    seen = set(starts)
    for op, i, j, d in program:
        if not (0 <= i < nreg and 0 <= j < nreg and 0 <= d < nreg):
            return False
        a, b = reg[i], reg[j]
        if a is None or b is None:
            return False
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            if a % b:
                return False
            v = a // b
        else:
            return False
        if v < 1 or v > L:
            return False
        reg[d] = v
        seen.add(v)
    return set(targets) <= seen


# ----------------------------------------------------------------------------- second pass & deep post-opt
def _normalize(starts, prog):
    seen = set(starts)
    out = []
    for res, a, b, op in prog:
        if res in seen:
            continue
        seen.add(res)
        out.append((res, a, b, op))
    return out


def _toposort(starts, defs, prio):
    startset = set(starts)
    indeg = {}
    users = {}
    for v, (a, b, op) in defs.items():
        d = 0
        for x in {a, b}:
            if x not in startset:
                d += 1
                users.setdefault(x, []).append(v)
        indeg[v] = d
    heap = [(prio[v], v) for v, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        _, v = heapq.heappop(heap)
        out.append((v,) + defs[v])
        for u in users.get(v, ()):
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(heap, (prio[u], u))
    if len(out) != len(defs):
        return None
    return out


def _select_deep_pool(startset, pool, v, max_sz=120):
    if len(pool) <= max_sz:
        return pool
    kept = set(startset)
    rest = [x for x in pool if x not in kept]
    rest.sort()
    # Keep smallest 30 + closest to v & sqrt(v) in log space
    for x in rest[:30]:
        kept.add(x)
    lv = math.log(max(v, 2))
    lsq = lv * 0.5
    rem = [x for x in rest[30:] if x not in kept]
    rem.sort(key=lambda x: min(abs(math.log(x) - lv), abs(math.log(x) - lsq)))
    for x in rem[: max(0, max_sz - len(kept))]:
        kept.add(x)
    return list(kept)


def improve(starts, targets, L, prog, max_pass=IMPROVE_PASSES, deep=False):
    T = _tables()
    startset = set(starts)
    tset = set(targets)
    base = _normalize(starts, prog)
    out = regalloc(starts, base)
    if out is None or not check_program(starts, targets, L, out):
        return prog
    prog = base
    for _ in range(max_pass):
        gained = False
        defs = {r: (a, b, op) for r, a, b, op in prog}
        prio = {r: float(i) for i, (r, a, b, op) in enumerate(prog)}
        for v in [r for r, a, b, op in prog][::-1]:
            if v not in defs:
                continue
            cnt = {}
            users = {}
            for r, (a, b, op) in defs.items():
                for x in {a, b}:
                    cnt[x] = cnt.get(x, 0) + 1
                    users.setdefault(x, []).append(r)
            removed = {v}
            stack = [v]
            while stack:
                x = stack.pop()
                a, b, op = defs[x]
                for y in {a, b}:
                    if y in startset:
                        continue
                    cnt[y] -= 1
                    if cnt[y] == 0 and y not in tset:
                        removed.add(y)
                        stack.append(y)
            e = len(removed)
            if e < 2:
                continue
            desc = set()
            stack = [v]
            while stack:
                x = stack.pop()
                for u in users.get(x, ()):
                    if u not in desc:
                        desc.add(u)
                        stack.append(u)
            pool = [x for x in list(startset) + list(defs) if x not in removed and x not in desc]
            # Fast level-1 attempt first
            jmax = int(build(np.array(pool, np.int64), L, T.keys, T.cnt, T.vals, T.offs, 1))
            sp = -1
            for k in range(1, min(jmax + 2, e - 1) + 1):
                sp = int(scan(v, k, L, jmax, T.vals, T.offs, T.keys, T.steps, 0))
                if sp >= 0:
                    break
            # Deep level-2 + wide attempt only when e >= 4 and level-1 failed
            if sp < 0 and deep and e >= 4:
                dpool = _select_deep_pool(startset, pool, v, max_sz=120)
                jmax = int(build(np.array(dpool, np.int64), L, T.keys, T.cnt, T.vals, T.offs, 2))
                for k in range(1, min(jmax + 2, e - 1) + 1):
                    sp = int(scan(v, k, L, jmax, T.vals, T.offs, T.keys, T.steps, 0))
                    if sp >= 0:
                        break
                if sp < 0 and e - 1 >= jmax + 3:
                    for k in range(jmax + 3, min(2 * jmax + 1, e - 1) + 1):
                        if scan_wide(v, k, L, jmax, T.vals, T.offs, T.keys, T.steps) >= 0:
                            sp = 1
                            break
                if sp >= 0:
                    pool = dpool
            if sp < 0:
                continue
            local = {}
            for s in range(sp):
                res, a, b, op = (int(x) for x in T.steps[s])
                local.setdefault(res, (a, b, op))
            avail = set(pool)
            newops = []

            def emit_imp(x, vis):
                if x in avail:
                    return
                if x in vis:
                    raise RuntimeError("cycle")
                vis.add(x)
                d = local.get(x)
                if d is None:
                    lvl, a, b, op = decomp(x, L, jmax, T.vals, T.offs, T.keys)
                    if lvl <= 0:
                        raise RuntimeError("undef")
                    d = (int(a), int(b), int(op))
                emit_imp(d[0], vis)
                emit_imp(d[1], vis)
                vis.discard(x)
                newops.append((x, d[0], d[1], d[2]))
                avail.add(x)

            try:
                emit_imp(v, set())
            except RuntimeError:
                continue
            if len(newops) >= e or any(x in desc for x, a, b, op in newops):
                continue
            defs2 = {r: d for r, d in defs.items() if r not in removed}
            prio2 = dict(prio)
            for n, (x, a, b, op) in enumerate(newops):
                defs2[x] = (a, b, op)
                prio2[x] = prio[v] + (n + 1) * 1e-3
            prog2 = _toposort(starts, defs2, prio2)
            if prog2 is None:
                continue
            out = regalloc(starts, prog2)
            if out is None or not check_program(starts, targets, L, out):
                continue
            defs = defs2
            prio = {r: float(i) for i, (r, a, b, op) in enumerate(prog2)}
            gained = True
        prog = _toposort(starts, defs, prio)
        if not gained:
            break
    return prog


def lns(starts, targets, L, prog, sizes=(4, 2), top_expensive=8):
    """Destroy-and-repair: consecutive windows + top expensive targets paired with nearest value neighbor."""
    startset = set(starts)
    tset = set(targets)
    base = _normalize(starts, prog)
    out = regalloc(starts, base)
    if out is None or not check_program(starts, targets, L, out):
        return prog
    prog = base
    rng = random.Random(1000003 * len(prog) + len(targets))
    defs = {r: (a, b, op) for r, a, b, op in prog}
    prio = {r: float(i) for i, (r, a, b, op) in enumerate(prog)}

    def try_group(G):
        nonlocal defs, prio
        G = [t for t in G if t in defs]
        if not G:
            return
        cnt = {}
        users = {}
        for r, (a, b, op) in defs.items():
            for x in {a, b}:
                cnt[x] = cnt.get(x, 0) + 1
                users.setdefault(x, []).append(r)
        removed = set(G)
        stack = list(G)
        while stack:
            x = stack.pop()
            a, b, op = defs[x]
            for y in {a, b}:
                if y in startset:
                    continue
                cnt[y] -= 1
                if cnt[y] == 0 and y not in tset and y not in removed:
                    removed.add(y)
                    stack.append(y)
        e = len(removed)
        if e <= len(G):
            return
        desc = set()
        stack = list(G)
        while stack:
            x = stack.pop()
            for u in users.get(x, ()):
                if u not in desc and u not in removed:
                    desc.add(u)
                    stack.append(u)
        cand = [x for x in defs if x not in removed and x not in desc]
        room = LNS_POOL - len(startset)
        if len(cand) > room:
            cand = rng.sample(cand, room)
        pool = list(startset) + cand
        try:
            new = solve_values(
                starts, G, L, cap=len(pool) + LNS_EXTRA, init_pool=pool,
                seed=rng.randint(0, 9999), e0=3.7, rbits=5.2, joint_tol=1.0, use_joint_score=True
            )
        except RuntimeError:
            return
        newdefs = {}
        ok = True
        for x, a, b, op in new:
            if x in defs and x not in removed:
                if x in desc:
                    ok = False
                    break
                continue
            newdefs.setdefault(x, (a, b, op))
        if not ok or len(newdefs) >= e or any(t not in newdefs and t not in defs for t in G):
            return
        defs2 = {r: d for r, d in defs.items() if r not in removed}
        prio2 = dict(prio)
        p0 = min(prio[x] for x in removed)
        for n, (x, d) in enumerate(newdefs.items()):
            defs2[x] = d
            prio2[x] = p0 + (n + 1) * 1e-4
        prog2 = _toposort(starts, defs2, prio2)
        if prog2 is None:
            return
        out2 = regalloc(starts, prog2)
        if out2 is None or not check_program(starts, targets, L, out2):
            return
        defs = defs2
        prio = {r: float(i) for i, (r, a, b, op) in enumerate(prog2)}

    # 1. Consecutive windows in program order
    for size in sizes:
        order = [r for r, d in sorted(defs.items(), key=lambda kv: prio[kv[0]]) if r in tset]
        step = max(1, size // 2)
        for s0 in range(0, max(1, len(order) - size + 1), step):
            try_group(order[s0:s0 + size])

    # 2. Targeted pass on the most expensive single targets + their closest value neighbor
    if top_expensive > 0:
        cnt = {}
        for r, (a, b, op) in defs.items():
            for x in {a, b}:
                cnt[x] = cnt.get(x, 0) + 1
        t_costs = []
        t_sorted = sorted(r for r in defs if r in tset)
        for t in t_sorted:
            c_loc = dict(cnt)
            rem_s = {t}
            st = [t]
            while st:
                x = st.pop()
                a, b, op = defs[x]
                for y in {a, b}:
                    if y in startset:
                        continue
                    c_loc[y] -= 1
                    if c_loc[y] == 0 and y not in tset and y not in rem_s:
                        rem_s.add(y)
                        st.append(y)
            t_costs.append((len(rem_s), t))
        t_costs.sort(reverse=True)
        for cost_t, t in t_costs[:top_expensive]:
            if cost_t <= 2:
                break
            try_group([t])
            # Also try pair with closest value neighbor in t_sorted
            idx = t_sorted.index(t)
            if idx + 1 < len(t_sorted):
                try_group([t, t_sorted[idx + 1]])

    return _toposort(starts, defs, prio)


def postopt_program(starts, targets, L, val_prog, run_lns=True):
    """Deep post-optimization once on the winning program."""
    p = dce(starts, targets, val_prog)
    p = improve(starts, targets, L, p, max_pass=3, deep=True)
    if run_lns and L >= 1000:
        p = lns(starts, targets, L, p, sizes=(4, 2), top_expensive=8)
        p = improve(starts, targets, L, p, max_pass=2, deep=True)
    return p


# ----------------------------------------------------------------------------- puzzle workers
def postopt_existing_puzzle(job):
    """Fast mode: take existing submission program (register-level), run deep improve + LNS."""
    pid, starts, targets, L, existing_reg = job
    best_reg = existing_reg
    try:
        vprog = reg_to_values(starts, existing_reg)
        vprog = postopt_program(starts, targets, L, vprog, run_lns=True)
        out = regalloc(starts, vprog)
        if out is not None and len(out) < len(best_reg) and check_program(starts, targets, L, out):
            best_reg = out
    except Exception as e:
        print("postopt", pid, "failed:", repr(e))
    return pid, best_reg


def solve_puzzle_v2(job):
    """Full V2 solver: diverse portfolio + monotonic merge with existing + deep post-opt on winner.
    job = (id, starts, targets, value_limit, existing_reg_or_None)
    """
    pid, starts, targets, L, existing_reg = job
    best_reg = existing_reg
    best_val = None

    if existing_reg is not None:
        try:
            best_val = reg_to_values(starts, existing_reg)
        except Exception:
            best_val = None

    is_indep = max(starts) > 50

    # Portfolio: (seed, cap, palette, e0, rbits, joint_tol, use_joint_score, jlambda)
    # A pool of 150 beats extra runs at pool ~105 for the same compute (edit PORTFOLIO_* to change it).
    if L < 1000:
        configs = [(0, 100, False, 4.0, 4.0, 0.0, False, 0.75)]
    elif FAMILY_OF.get(pid) in PORTFOLIO_BY_FAMILY:
        configs = PORTFOLIO_BY_FAMILY[FAMILY_OF[pid]]
    elif is_indep:
        configs = PORTFOLIO_INDEP
    else:
        configs = PORTFOLIO_OTHER

    for seed, cap_init, use_pal, e0, rbits, jtol, ujscore, jlam in configs:
        seed += SEED_SHIFT          # new seeds for every accumulated run
        cap = cap_init
        try:
            while cap >= 8:
                prog = dce(
                    starts, targets,
                    solve_values(
                        starts, targets, L, cap=cap, seed=seed,
                        use_palette=use_pal, e0=e0, rbits=rbits,
                        joint_tol=jtol, use_joint_score=ujscore, jlambda=jlam
                    )
                )
                prog = improve(starts, targets, L, prog, max_pass=2, deep=False)
                out = regalloc(starts, prog)
                if out is not None and check_program(starts, targets, L, out):
                    if best_reg is None or len(out) < len(best_reg):
                        best_reg = out
                        best_val = prog
                    break
                cap = cap * 85 // 100
        except Exception as e:
            print("puzzle", pid, "cfg", seed, "failed:", repr(e))

    # Deep post-optimization (level 2 + wide + LNS) ONLY ONCE on the winning program!
    if best_val is not None:
        try:
            p_opt = postopt_program(starts, targets, L, best_val, run_lns=True)
            out_opt = regalloc(starts, p_opt)
            if out_opt is not None and (best_reg is None or len(out_opt) < len(best_reg)):
                if check_program(starts, targets, L, out_opt):
                    best_reg = out_opt
        except Exception as e:
            print("postopt", pid, "failed:", repr(e))

    return pid, best_reg


# ----------------------------------------------------------------------------- template worker (v8)
# Pre-build the hidden reserve (helpers + small constants recovered by elf_template.fit) as pseudo-targets,
# then let the ordinary greedy solve the real targets. Whatever the real targets do not use is removed by dce().
TEMPLATE_GATE = 0.30               # run the template only if it fits at least this share of the targets
TEMPLATE_VARIANTS = ('nested', 'nested+h')   # reserves to try: 'flat' (stage 1), 'nested', 'nested+h' (see elf_template)
TEMPLATE_CONFIGS = [               # (seed, cap, palette, e0, rbits, joint_tol, use_joint_score, jlambda)
    (0, 150, False, 4.0, 4.0, 0.0, False, 0.70),
]
TEMPLATE_POSTOPT_SLACK = 1.03      # deep post-optimisation only if the template program is within 3% of the current best


def solve_with_reserve(starts, targets, L, reserve, cfg):
    seed, cap, use_pal, e0, rbits, jtol, ujscore, jlam = cfg
    tset, sset = set(targets), set(starts)
    extra = [v for v in reserve if v not in tset and v not in sset and 1 < v <= L]
    while cap >= 8:
        prog = solve_values(
            starts, list(targets) + extra, L, cap=cap, seed=seed,
            use_palette=use_pal, e0=e0, rbits=rbits,
            joint_tol=jtol, use_joint_score=ujscore, jlambda=jlam
        )
        prog = dce(starts, targets, prog)
        prog = improve(starts, targets, L, prog, max_pass=2, deep=False)
        out = regalloc(starts, prog)
        if out is not None and check_program(starts, targets, L, out):
            return out, prog
        cap = cap * 85 // 100
    return None, None


def solve_puzzle_template(job):
    """job = (id, starts, targets, value_limit, existing_reg_or_None) -> (id, best_reg, info)
    Never returns a longer program than the existing one."""
    pid, starts, targets, L, existing_reg = job
    best_reg = existing_reg
    info = {'fitted': 0, 'targets': len(set(targets) - set(starts)), 'tried': False, 'raw': None, 'polished': None}
    if L < 1000:
        return pid, best_reg, info
    try:
        import elf_template as et
        helpers, consts, chosen, nbig = et.fit(starts, targets)
    except Exception as e:
        print("template fit", pid, "failed:", repr(e))
        return pid, best_reg, info
    info['fitted'] = len(chosen)
    if len(chosen) < TEMPLATE_GATE * max(1, info['targets']):
        return pid, best_reg, info
    info['tried'] = True
    reserves = []
    for variant in TEMPLATE_VARIANTS:
        try:
            if variant == 'flat':
                reserves.append(helpers + consts)
            else:
                k2, _ = et.fit_nested(starts, targets, helpers, helper_forms=(variant == 'nested+h'), seed=SEED_SHIFT)
                reserves.append(helpers + k2)
        except Exception as e:
            print("template stage 2", pid, variant, "failed:", repr(e))
    cand_reg, cand_val = None, None
    for reserve in reserves:
        for cfg in TEMPLATE_CONFIGS:
            cfg = (cfg[0] + SEED_SHIFT,) + tuple(cfg[1:])
            try:
                out, prog = solve_with_reserve(starts, targets, L, reserve, cfg)
            except Exception as e:
                print("template", pid, "cfg", cfg[0], "failed:", repr(e))
                continue
            if out is not None and (cand_reg is None or len(out) < len(cand_reg)):
                cand_reg, cand_val = out, prog
    if cand_reg is None:
        return pid, best_reg, info
    info['raw'] = len(cand_reg)
    if best_reg is None or len(cand_reg) <= len(best_reg) * TEMPLATE_POSTOPT_SLACK:
        try:
            p_opt = postopt_program(starts, targets, L, cand_val, run_lns=True)
            out_opt = regalloc(starts, p_opt)
            if out_opt is not None and len(out_opt) < len(cand_reg) and check_program(starts, targets, L, out_opt):
                cand_reg = out_opt
        except Exception as e:
            print("postopt", pid, "failed:", repr(e))
        info['polished'] = len(cand_reg)
    if best_reg is None or len(cand_reg) < len(best_reg):
        best_reg = cand_reg
    return pid, best_reg, info


def warmup():
    return solve_puzzle_v2(("warmup", [3], [1, 2, 5, 8], 9, None))

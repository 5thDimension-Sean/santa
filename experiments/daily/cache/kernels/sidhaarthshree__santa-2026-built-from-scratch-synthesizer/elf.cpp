// Elf Calculator solver (Santa 2026) — own implementation.
// SSA program  ->  per-target backward quotient/remainder beam over a <=2-op dictionary,
// exact <=4-op meet-in-the-middle finishing, ruin & recreate post-optimisation,
// Belady register allocation with rematerialisation, exact replay check.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
typedef uint64_t u64;
typedef __int128 i128;

// ------------------------------------------------------------------ params
struct Params {
    int beam = 24;          // beam width in the backward search
    int depth = 9;          // max backward steps
    double alpha = 0.20;    // rank = cost + alpha*log2(residual)
    int leafCap = 80;       // max leaves (values treated as free) per target
    int smallBits = 16;     // values below 2^smallBits get priority as leaves
    int smallCap = 40;      // ...up to this many
    int order = 0;          // 0 asc, 1 desc, 2 greedy cheapest, 3 random, 4 greedy w/ random tie
    int finish = 4;         // max ops for exact finishing check (2,3,4)
    int rrIters = 2;        // ruin & recreate sweeps
    int seed = 1;
    int d1factors = 1;      // allow cost-1 values as factors
    int maxD2 = 4000000;    // cap on D2 entries
    int palette = 1;
    int evalBeam = 6;
    int laM = 6;
    int tailIters = 0, tailMin = 6, tailMax = 10;
    double laW = 0.4;
    int bigBits = 63;
    int finTop = 1 << 30;
    int rrVariants = 1;
    int pbeam = 1;
    int pvar = 3;
    int allocTries = 8;
    int allocClimb = 0;
    int finMid = 1 << 30;
    int lnsIters = 0;
    int lnsM = 6;
    int bigCap = 1000;
    int evalF = 400;
    double orderNoise = 0.0;
    int vzThresh = 12;      // try virtual-zero variant when a target costs more than this
    int virtMax = 3;        // virtual (unbuilt) nodes allowed as leaves up to this cost
    int d2maxc = 4;         // max cost of D2 entries
    int fmaxc = 3;          // max cost of factor entries
    int d2factors = 0;
    int d2fbits = 24;
};

// ------------------------------------------------------------------ hash map u64 -> int
struct HMap {
    vector<u64> keys;
    vector<int> vals;
    vector<uint32_t> used;
    u64 mask = 0;
    void init(int bits) {
        keys.assign(size_t(1) << bits, 0);
        vals.assign(size_t(1) << bits, 0);
        mask = (u64(1) << bits) - 1;
        used.clear();
    }
    inline size_t slot(u64 k) const {
        u64 h = k * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
        size_t i = h & mask;
        while (keys[i] && keys[i] != k) i = (i + 1) & mask;
        return i;
    }
    inline int get(u64 k) const {
        size_t i = slot(k);
        return keys[i] ? vals[i] : -1;
    }
    inline bool insert(u64 k, int v) {  // returns false if present
        size_t i = slot(k);
        if (keys[i]) return false;
        keys[i] = k;
        vals[i] = v;
        used.push_back(i);
        return true;
    }
    void clear() {
        for (auto i : used) keys[i] = 0;
        used.clear();
    }
    size_t size() const { return used.size(); }
};

// ------------------------------------------------------------------ program
struct Node {
    u64 v;
    char op;  // 0 = start value
    int a, b;
};

static inline bool mulok(u64 a, u64 b, u64 lim) { return a <= lim / b; }
static inline u64 applyop(char op, u64 a, u64 b) {
    switch (op) {
        case '+': return a + b;
        case '-': return a - b;
        case '*': return a * b;
        default: return a / b;
    }
}

struct Puzzle {
    string id;
    u64 lim;
    int regs;
    vector<u64> starts, targets;
};

// Dictionary entry: value built from refs. ref encoding: >=0 leaf index into L, <0 -> -(d1idx+1)
struct DEnt {
    u64 v;
    char op;
    int a, b;  // refs
    int c;     // cost
};

struct Solver {
    struct Ins { char op; int i, j, d; };
    const Puzzle& P;
    Params prm;
    u64 lim;
    vector<Node> nodes;
    HMap nodeIdx;      // value -> node id
    // per-target dictionaries
    vector<int> L;     // leaf node ids
    vector<u64> Lv;
    HMap Lmap;         // value -> leaf idx
    vector<DEnt> D1, D2;
    HMap D1map, D2map;
    vector<pair<u64, int>> F;  // factors: value, cost(0/1), ref  (ref packed separately)
    vector<int> Fref;
    int fCap = 1 << 30;
    mt19937_64 rng;

    Solver(const Puzzle& p, const Params& pr) : P(p), prm(pr), lim(p.lim), rng(pr.seed) {
        nodeIdx.init(12);
        Lmap.init(10);
        D1map.init(16);
        { int bits = 20; while ((1LL << bits) < 2LL * prm.maxD2) bits++; D2map.init(bits); }
    }

    int addNode(u64 v, char op, int a, int b) {
        int e = nodeIdx.get(v);
        if (e >= 0) return e;
        nodes.push_back({v, op, a, b});
        nodeIdx.insert(v, (int)nodes.size() - 1);
        return (int)nodes.size() - 1;
    }

    // ---------------------------------------------------------- leaves & dictionaries
    vector<int> Lc;          // leaf materialisation cost
    vector<int> nodeCost;    // per node: 0 if materialised (needed), else cost to build
    bool virtZero = false;
    void computeNodeCost() {
        auto need = neededMask();
        int n = nodes.size();
        nodeCost.assign(n, 0);
        for (int i = 0; i < n; i++) {
            if (nodes[i].op == 0 || need[i]) continue;
            int c = 1 + nodeCost[nodes[i].a];
            if (nodes[i].b != nodes[i].a) c += nodeCost[nodes[i].b];
            nodeCost[i] = virtZero ? 0 : min(c, 30);
        }
    }
    void chooseLeaves(const vector<char>* forbid) {
        computeNodeCost();
        L.clear();
        int n = nodes.size();
        vector<char> take(n, 0);
        int cnt = 0;
        auto ok = [&](int i) { return !(forbid && (*forbid)[i]); };
        for (int i = 0; i < n; i++)
            if (nodes[i].op == 0 && ok(i)) take[i] = 1, cnt++;
        int sc = 0;
        // palette / small values (cheap first)
        vector<int> smalls;
        for (int i = 0; i < n; i++)
            if (!take[i] && ok(i) && nodes[i].v < (u64(1) << prm.smallBits)) smalls.push_back(i);
        stable_sort(smalls.begin(), smalls.end(), [&](int a, int b) { return nodeCost[a] < nodeCost[b]; });
        for (int i : smalls)
            if (sc < prm.smallCap) take[i] = 1, cnt++, sc++;
        // palette big powers that are virtual: include those with cost <= 2
        int bigc = 0;
        u64 bigT = prm.bigBits >= 63 ? ~0ULL : (u64(1) << prm.bigBits);
        for (int i = n - 1; i >= 0 && cnt < prm.leafCap; i--)
            if (!take[i] && ok(i) && (nodeCost[i] == 0 || nodeCost[i] <= prm.virtMax)) {
                if (nodes[i].v >= bigT) { if (bigc >= prm.bigCap) continue; bigc++; }
                take[i] = 1, cnt++;
            }
        for (int i = 0; i < n; i++)
            if (take[i]) L.push_back(i);
        stable_sort(L.begin(), L.end(), [&](int a, int b) { return nodeCost[a] < nodeCost[b]; });
    }

    void buildDicts() {
        Lmap.clear();
        Lv.clear();
        Lc.clear();
        for (int i = 0; i < (int)L.size(); i++) {
            Lv.push_back(nodes[L[i]].v);
            Lc.push_back(nodeCost[L[i]]);
            Lmap.insert(nodes[L[i]].v, i);
        }
        D1.clear();
        D1map.clear();
        int n = L.size();
        auto add1 = [&](u64 v, char op, int a, int b) {
            if (v == 0 || v > lim) return;
            int li = Lmap.get(v);
            int c = 1 + Lc[a] + (a != b ? Lc[b] : 0);
            if (li >= 0 && Lc[li] <= c) return;
            size_t s = D1map.slot(v);
            if (D1map.keys[s]) {
                DEnt& e = D1[D1map.vals[s]];
                if (c < e.c) e = {v, op, a, b, c};
                return;
            }
            D1map.insert(v, (int)D1.size());
            D1.push_back({v, op, a, b, c});
        };
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++) {
                u64 a = Lv[i], b = Lv[j];
                if (a + b <= lim) add1(a + b, '+', i, j);
                if (mulok(a, b, lim)) add1(a * b, '*', i, j);
                if (a > b) add1(a - b, '-', i, j);
                else if (b > a) add1(b - a, '-', j, i);
                if (a % b == 0) add1(a / b, '/', i, j);
                else if (b % a == 0) add1(b / a, '/', j, i);
            }
        D2.clear();
        D2map.clear();
        auto add2 = [&](u64 v, char op, int a, int b, int c) {
            if (v == 0 || v > lim) return;
            if (c > prm.d2maxc) return;
            int li = Lmap.get(v);
            if (li >= 0 && Lc[li] <= c) return;
            int di = D1map.get(v);
            if (di >= 0 && D1[di].c <= c) return;
            size_t s = D2map.slot(v);
            if (D2map.keys[s]) {
                DEnt& e = D2[D2map.vals[s]];
                if (c < e.c) e = {v, op, a, b, c};
                return;
            }
            if ((int)D2.size() >= prm.maxD2) return;
            D2map.insert(v, (int)D2.size());
            D2.push_back({v, op, a, b, c});
        };
        int nd1 = D1.size();
        for (int k = 0; k < nd1; k++) {
            u64 a = D1[k].v;
            int ra = -(k + 1), ca = D1[k].c;
            for (int j = 0; j < n; j++) {
                u64 b = Lv[j];
                int c = ca + Lc[j] + 1;
                if (a + b <= lim) add2(a + b, '+', ra, j, c);
                if (mulok(a, b, lim)) add2(a * b, '*', ra, j, c);
                if (a > b) add2(a - b, '-', ra, j, c);
                else if (b > a) add2(b - a, '-', j, ra, c);
                if (a % b == 0) add2(a / b, '/', ra, j, c);
                if (b % a == 0) add2(b / a, '/', j, ra, c);
            }
        }
        // factors
        F.clear();
        Fref.clear();
        for (int i = 0; i < n; i++)
            if (Lv[i] >= 2) F.push_back({Lv[i], Lc[i]}), Fref.push_back(i);
        if (prm.d1factors)
            for (int k = 0; k < nd1; k++)
                if (D1[k].v >= 2 && D1[k].c <= prm.fmaxc) F.push_back({D1[k].v, D1[k].c}), Fref.push_back(-(k + 1));
        if (prm.d2factors) {
            int nd2 = D2.size();
            for (int k = 0; k < nd2; k++)
                if (D2[k].v >= (u64(1) << prm.d2fbits) && D2[k].c <= prm.fmaxc) F.push_back({D2[k].v, D2[k].c}), Fref.push_back(-(D2BASE + k));
        }
    }

    // ref code: leaf idx (>=0), D1: -(k+1), D2: -(D2BASE + k)
    static const int D2BASE = 1000000000;
    inline int dcost(u64 v, int& ref) const {
        int best = 99;
        int i = Lmap.get(v);
        if (i >= 0) { ref = i; best = Lc[i]; if (best == 0) return 0; }
        i = D1map.get(v);
        if (i >= 0 && D1[i].c < best) { ref = -(i + 1); best = D1[i].c; }
        i = D2map.get(v);
        if (i >= 0 && D2[i].c < best) { ref = -(D2BASE + i); best = D2[i].c; }
        return best;
    }
    inline int refCost(int ref) const {
        if (ref >= 0) return Lc[ref];
        if (ref > -D2BASE) return D1[-ref - 1].c;
        return D2[-ref - D2BASE].c;
    }

    struct Fin {
        int cost = 99;
        char op = 0;
        int ra = 0, rb = 0;
        bool direct = false;
        int dref = 0;
    };
    // can v be made with <= maxc ops (from leaves via D1/D2 + one combining op)?
    Fin finish(u64 v, int maxc, bool full = true) const {
        Fin f;
        int r;
        int c = dcost(v, r);
        if (c < 99) { f.cost = c; f.direct = true; f.dref = r; }
        if (f.cost <= 2 || maxc < 3) { if (f.cost > maxc) f.cost = 99; return f; }
        int n = Lv.size();
        auto tryc = [&](int a, int b, char op) {
            int tot = refCost(a) + refCost(b) + (a == b ? -refCost(b) : 0) + 1;
            if (tot < f.cost) { f.cost = tot; f.op = op; f.ra = a; f.rb = b; f.direct = false; }
        };
        // D2 (or D1) op leaf
        for (int j = 0; j < n; j++) {
            u64 l = Lv[j];
            int k, rr;
            if (v > l) { if (dcost(v - l, rr) < 99) tryc(rr, j, '+'); }
            if (v + l <= lim) { if (dcost(v + l, rr) < 99) tryc(rr, j, '-'); }
            if (l > v) { if (dcost(l - v, rr) < 99) tryc(j, rr, '-'); }
            if (l >= 2 && v % l == 0) { if (dcost(v / l, rr) < 99) tryc(rr, j, '*'); }
            if (l >= 2 && mulok(v, l, lim)) { if (dcost(v * l, rr) < 99) tryc(rr, j, '/'); }
            if (l % v == 0 && l > v) { if (dcost(l / v, rr) < 99) tryc(j, rr, '/'); }
            (void)k;
        }
        if (f.cost <= 3 || !full) { if (f.cost > maxc) f.cost = 99; return f; }
        // D1 op (D1|D2)
        int nd1 = D1.size();
        for (int i = 0; i < nd1; i++) {
            u64 y = D1[i].v;
            int ry = -(i + 1);
            int cy = D1[i].c;
            if (cy + 2 >= f.cost) continue;
            int rr;
            u64 w;
            if (v > y) { w = v - y; if (dcost(w, rr) < 99) tryc(rr, ry, '+'); }
            if (v + y <= lim) { w = v + y; if (dcost(w, rr) < 99) tryc(rr, ry, '-'); }
            if (y > v) { w = y - v; if (dcost(w, rr) < 99) tryc(ry, rr, '-'); }
            if (y >= 2 && v % y == 0) { w = v / y; if (dcost(w, rr) < 99) tryc(rr, ry, '*'); }
            if (y >= 2 && mulok(v, y, lim)) { w = v * y; if (dcost(w, rr) < 99) tryc(rr, ry, '/'); }
            if (y > v && y % v == 0) { w = y / v; if (dcost(w, rr) < 99) tryc(ry, rr, '/'); }
            if (f.cost <= 3) break;
        }
        if (f.cost > maxc) f.cost = 99;
        return f;
    }

    // emit dictionary ref as nodes, returns node id
    int emitRef(int ref) {
        if (ref >= 0) return L[ref];
        if (ref > -D2BASE) {
            const DEnt& e = D1[-ref - 1];
            int a = L[e.a], b = L[e.b];
            return addNode(e.v, e.op, a, b);
        }
        const DEnt& e = D2[-ref - D2BASE];
        int a = emitRef(e.a), b = emitRef(e.b);
        return addNode(e.v, e.op, a, b);
    }
    int emitFin(const Fin& f, u64 v) {
        if (f.direct) return emitRef(f.dref);
        int a = emitRef(f.ra), b = emitRef(f.rb);
        return addNode(v, f.op, a, b);
    }

    // ---------------------------------------------------------- backward beam for one target
    struct BState {
        u64 x;
        int cost;
        int parent;
        int fref;   // factor dict ref
        int rref;   // remainder dict ref (or 0 when exact)
        char kind;  // 'e' exact x=q*f ; 'p' x=q*f+r ; 'm' x=(q)*f-r  (q already incremented) ; 's' start
        double rank;
    };
    vector<BState> pool;

    // Solve for target value t; returns estimated cost and appends nodes if commit
    int solveTarget(u64 t, bool commit) {
        if (nodeIdx.get(t) >= 0) return 0;
        Fin best = finish(t, prm.finish);
        int bestCost = best.cost;
        int bestState = -1;  // -1 -> use 'best' fin directly on t
        Fin bestTail;
        pool.clear();
        pool.push_back({t, 0, -1, 0, 0, 's', 0});
        vector<int> beam = {0};
        unordered_map<u64, int> seen;
        seen.reserve(4096);
        vector<int> cand;
        for (int d = 0; d < prm.depth && !beam.empty(); d++) {
            cand.clear();
            for (int si : beam) {
                BState s = pool[si];
                u64 x = s.x;
                if (s.cost + 2 >= bestCost) continue;
                int nf = min((int)F.size(), fCap);
                for (int fi = 0; fi < nf; fi++) {
                    u64 f = F[fi].first;
                    if (f > x) continue;
                    int cf = F[fi].second;
                    int base = s.cost + cf;
                    if (base + 1 >= bestCost) continue;
                    u64 q = x / f, r = x - q * f;
                    if (r == 0) {
                        if (q == 1) continue;
                        int c = base + 1;
                        auto it = seen.find(q);
                        if (it != seen.end() && pool[it->second].cost <= c) continue;
                        pool.push_back({q, c, si, Fref[fi], 0, 'e', 0});
                        int id = pool.size() - 1;
                        seen[q] = id;
                        cand.push_back(id);
                    } else {
                        int rr;
                        int cr = dcost(r, rr);
                        if (cr < 99 && base + 2 + cr < bestCost) {
                            int c = base + 2 + cr;
                            if (q == 1) {
                                // x = f + r : done
                                if (c - 1 < bestCost) {
                                    pool.push_back({1, c - 1, si, Fref[fi], rr, 'P', 0});
                                    bestCost = c - 1;
                                    bestState = pool.size() - 1;
                                }
                            } else {
                                auto it = seen.find(q);
                                if (!(it != seen.end() && pool[it->second].cost <= c)) {
                                    pool.push_back({q, c, si, Fref[fi], rr, 'p', 0});
                                    int id = pool.size() - 1;
                                    seen[q] = id;
                                    cand.push_back(id);
                                }
                            }
                        }
                        u64 r2 = f - r;
                        u64 q2 = q + 1;
                        if (!mulok(q2, f, lim)) continue;
                        cr = dcost(r2, rr);
                        if (cr < 99 && base + 2 + cr < bestCost) {
                            int c = base + 2 + cr;
                            if (q2 == 1) continue;
                            auto it = seen.find(q2);
                            if (!(it != seen.end() && pool[it->second].cost <= c)) {
                                pool.push_back({q2, c, si, Fref[fi], rr, 'm', 0});
                                int id = pool.size() - 1;
                                seen[q2] = id;
                                cand.push_back(id);
                            }
                        }
                    }
                }
            }
            // evaluate candidates: terminal check
            for (int id : cand) pool[id].rank = pool[id].cost + prm.alpha * log2((double)pool[id].x);
            sort(cand.begin(), cand.end(), [&](int a, int b) { return pool[a].rank < pool[b].rank; });
            // dedupe stale (seen may point to better)
            vector<int> nb;
            int nfin = 0;
            for (int id : cand) {
                if (seen[pool[id].x] != id) continue;
                BState& s = pool[id];
                if (s.cost + 0 >= bestCost) continue;
                int lim2 = min(prm.finish, bestCost - s.cost - 1);
                int fc = 99;
                Fin fin;
                if (lim2 >= 0) {
                    nfin++;
                    if (nfin <= prm.finTop) fin = finish(s.x, lim2);
                    else if (nfin <= prm.finMid) fin = finish(s.x, min(lim2, 3), false);
                    else fin = finish(s.x, min(lim2, 2));
                    fc = fin.cost;
                }
                if (fc < 99 && s.cost + fc < bestCost) {
                    bestCost = s.cost + fc;
                    bestState = id;
                    bestTail = fin;
                }
                if ((int)nb.size() < prm.beam && s.cost + 2 < bestCost) nb.push_back(id);
            }
            beam = nb;
        }
        if (!commit) return bestCost;
        if (bestCost >= 99) { fallback(t); return 99; }
        // reconstruct
        if (bestState < 0) {
            emitFin(best, t);
            return bestCost;
        }
        // chain from bestState up to root
        vector<int> chain;
        for (int s = bestState; s >= 0; s = pool[s].parent) chain.push_back(s);
        // chain[0] = deepest. value of deepest
        int cur;
        int k0 = 0;
        if (pool[chain[0]].kind == 'P') {
            // x_parent = f + r
            const BState& s = pool[chain[0]];
            int fn = emitRef(s.fref), rn = emitRef(s.rref);
            cur = addNode(pool[chain[1]].x, '+', fn, rn);
            k0 = 1;
        } else {
            cur = emitFin(bestTail, pool[chain[0]].x);
        }
        for (int k = k0; k + 1 < (int)chain.size(); k++) {
            const BState& s = pool[chain[k]];
            u64 xp = pool[chain[k + 1]].x;
            int fn = emitRef(s.fref);
            if (s.kind == 'e') {
                cur = addNode(xp, '*', cur, fn);
            } else if (s.kind == 'p') {
                int m = addNode(s.x * nodes[fn].v, '*', cur, fn);
                int rn = emitRef(s.rref);
                cur = addNode(xp, '+', m, rn);
            } else if (s.kind == 'm') {
                int m = addNode(s.x * nodes[fn].v, '*', cur, fn);
                int rn = emitRef(s.rref);
                cur = addNode(xp, '-', m, rn);
            }
        }
        if (nodes[cur].v != t) {
            fprintf(stderr, "reconstruct mismatch %s\n", P.id.c_str());
            exit(1);
        }
        return bestCost;
    }

    // generic fallback: Horner in base b = largest leaf <= 2^20 (or 2), digits from dictionary
    void fallback(u64 t) {
        // find node with value 1 or make it
        int one = nodeIdx.get(1);
        if (one < 0) one = addNode(1, '/', 0, 0);
        // binary from top
        int cur = one;
        int hb = 63 - __builtin_clzll(t);
        for (int b = hb - 1; b >= 0; b--) {
            u64 v = nodes[cur].v;
            cur = addNode(v + v, '+', cur, cur);
            if ((t >> b) & 1) cur = addNode(nodes[cur].v + 1, '+', cur, one);
        }
    }

    // load an existing program as the SSA graph
    bool loadProgram(const vector<Ins>& prog) {
        initStarts();
        vector<int> rn(P.regs, -1);
        for (size_t i = 0; i < P.starts.size(); i++) rn[i] = nodeIdx.get(P.starts[i]);
        for (auto& in : prog) {
            int a = rn[in.i], b = rn[in.j];
            if (a < 0 || b < 0) return false;
            u64 v = applyop(in.op, nodes[a].v, nodes[b].v);
            int e = nodeIdx.get(v);
            if (e < 0) { nodes.push_back({v, in.op, a, b}); e = nodes.size() - 1; nodeIdx.insert(v, e); }
            rn[in.d] = e;
        }
        palette();
        return true;
    }

    // ---------------------------------------------------------- full solve
    vector<int> targetNode;  // node for each target
    void initStarts() {
        nodes.clear();
        nodeIdx.clear();
        for (u64 s : P.starts) {
            nodes.push_back({s, 0, -1, -1});
            nodeIdx.insert(s, nodes.size() - 1);
        }
    }

    // virtual palette: cheap constants that are free for the search; unused ones are dropped later
    void palette() {
        int one = nodeIdx.get(1);
        if (one < 0) one = addNode(1, '/', 0, 0);
        if (prm.palette == 0) return;
        vector<int> pw(64, -1);
        pw[0] = one;
        if (2 <= lim) pw[1] = addNode(2, '+', one, one);
        for (int k = 2; k < 63 && (u64(1) << k) <= lim; k++) {
            if (prm.palette == 2 && !(k <= 8 || k == 10 || k == 12 || k == 16 || k == 20 || k == 24 || k == 32 || k == 40 || k == 48)) continue;
            int a = k / 2, b = k - a;
            if (pw[a] < 0 || pw[b] < 0) { a = k - 1; b = 1; }
            if (pw[a] < 0) continue;
            pw[k] = addNode(u64(1) << k, '*', pw[a], pw[b]);
        }
        int keep[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 40, 48};
        // drop powers not in keep list by leaving them (they are cheap) — all kept as nodes
        (void)keep;
        for (u64 i : {3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 31}) {
            if (i > lim || nodeIdx.get(i) >= 0) continue;
            // i = 2^k +/- small
            int hb = 63 - __builtin_clzll(i);
            u64 lo = u64(1) << hb, hi = lo << 1;
            if (i - lo <= hi - i && nodeIdx.get(i - lo) >= 0) addNode(i, '+', pw[hb], nodeIdx.get(i - lo));
            else if (hi <= lim && nodeIdx.get(hi - i) >= 0) addNode(i, '-', pw[hb + 1], nodeIdx.get(hi - i));
            else if (nodeIdx.get(i - lo) >= 0) addNode(i, '+', pw[hb], nodeIdx.get(i - lo));
        }
    }

    // solve one target trying variants; keep the one adding fewest real ops
    int solveBest(u64 t) {
        if (nodeIdx.get(t) >= 0) return 0;
        int base = countOps();
        vector<Node> snap = nodes;
        int bestDelta = INT32_MAX;
        vector<Node> bestNodes;
        int nv = 0;
        for (int mode = 0; mode < 2; mode++) {
            if (mode == 1) {
                if (bestDelta <= prm.vzThresh) break;
                nodes = snap;
                rebuildIdx();
            }
            virtZero = (mode == 1);
            chooseLeaves(nullptr);
            buildDicts();
            solveTarget(t, true);
            // mark t as needed: countOps counts nodes reachable from solved targets; t now exists
            int d = countOps() - base;
            if (d < bestDelta) bestDelta = d, bestNodes = nodes;
            nv++;
        }
        virtZero = false;
        nodes = bestNodes;
        rebuildIdx();
        return bestDelta;
    }
    void rebuildIdx() {
        nodeIdx.clear();
        for (int i = 0; i < (int)nodes.size(); i++) nodeIdx.insert(nodes[i].v, i);
    }

    void solveAll() {
        initStarts();
        palette();
        int n = P.targets.size();
        vector<int> order(n);
        for (int i = 0; i < n; i++) order[i] = i;
        if (prm.order == 1) reverse(order.begin(), order.end());
        if (prm.order == 3) shuffle(order.begin(), order.end(), rng);
        vector<char> done(n, 0);
        if (prm.order == 5) {
            for (int step = 0; step < n; step++) {
                chooseLeaves(nullptr);
                buildDicts();
                int saveBeam = prm.beam;
                prm.beam = prm.evalBeam;
                int saveFin = prm.finish;
                prm.finish = 3;
                fCap = prm.evalF;
                int bi = -1;
                double bc = 1e18;
                for (int i = 0; i < n; i++) {
                    if (done[i]) continue;
                    int c = (nodeIdx.get(P.targets[i]) >= 0) ? 0 : solveTarget(P.targets[i], false);
                    double cc = c + 0.001 * log2((double)P.targets[i]) + uniform_real_distribution<double>(0, prm.orderNoise)(rng);
                    if (cc < bc) bc = cc, bi = i;
                }
                prm.beam = saveBeam;
                prm.finish = saveFin;
                fCap = 1 << 30;
                done[bi] = 1;
                solveBest(P.targets[bi]);
            }
        } else if (prm.order == 2 || prm.order == 4) {
            for (int step = 0; step < n; step++) {
                chooseLeaves(nullptr);
                buildDicts();
                int bi = -1, bc = 1 << 30;
                for (int i = 0; i < n; i++) {
                    if (done[i]) continue;
                    int c = (nodeIdx.get(P.targets[i]) >= 0) ? 0 : finish(P.targets[i], 4).cost;
                    if (c >= 99) c = 50 + (int)(log2((double)P.targets[i]));
                    double cc = c;
                    if (prm.order == 4) cc += uniform_real_distribution<double>(0, 0.9)(rng);
                    if (cc < bc) bc = cc, bi = i;
                }
                done[bi] = 1;
                solveBest(P.targets[bi]);
            }
        } else {
            for (int i : order) {
                int before = nodes.size();
                int c = solveBest(P.targets[i]);
                if (getenv("ELFDBG")) fprintf(stderr, "t=%llu bits=%.1f est=%d added=%d L=%zu D1=%zu D2=%zu\n", (unsigned long long)P.targets[i], log2((double)P.targets[i]), c, (int)nodes.size()-before, L.size(), D1.size(), D2.size());
            }
        }
    }

    // ---------------------------------------------------------- DAG utilities
    // live set: nodes needed for targets
    vector<char> neededMask() const {
        int n = nodes.size();
        vector<char> need(n, 0);
        for (u64 t : P.targets) {
            int i = nodeIdx.get(t);
            if (i >= 0) need[i] = 1;
        }
        for (int i = n - 1; i >= 0; i--)
            if (need[i] && nodes[i].op) need[nodes[i].a] = need[nodes[i].b] = 1;
        return need;
    }

    // compact: drop unneeded nodes, renumber, topological order kept by index (ensure a,b < i)
    void compact() {
        // index order is always topological (operands are created before users): just drop dead nodes
        vector<char> need = neededMask();
        applyOrder(need, {});
    }
    // keep nodes with mask (and starts); order: given list of node ids (topological) or index order
    void applyOrder(const vector<char>& need, const vector<int>& ord0) {
        int n = nodes.size();
        vector<int> ord;
        for (int i = 0; i < n; i++)
            if (nodes[i].op == 0) ord.push_back(i);
        if (ord0.empty()) {
            for (int i = 0; i < n; i++)
                if (nodes[i].op && need[i]) ord.push_back(i);
        } else
            for (int u : ord0)
                if (nodes[u].op) ord.push_back(u);
        vector<int> mp(n, -1);
        vector<Node> nn;
        for (int u : ord) { mp[u] = nn.size(); nn.push_back(nodes[u]); }
        for (auto& x : nn)
            if (x.op) x.a = mp[x.a], x.b = mp[x.b];
        nodes = nn;
        rebuildIdx();
    }
    // lazy order: targets in given order, each emitting its not-yet-emitted dependencies (DFS, operand order)
    vector<int> lazyOrder(vector<int> tnodes, bool swapOps) {
        int n = nodes.size();
        vector<char> em(n, 0);
        vector<int> ord;
        function<void(int)> dfs = [&](int u) {
            if (em[u]) return;
            em[u] = 1;
            if (nodes[u].op) {
                int a = nodes[u].a, b = nodes[u].b;
                if (swapOps) swap(a, b);
                dfs(a);
                dfs(b);
                ord.push_back(u);
            }
        };
        for (int t : tnodes) dfs(t);
        return ord;
    }

    int countOps() const {
        auto need = neededMask();
        int c = 0;
        for (size_t i = 0; i < nodes.size(); i++)
            if (need[i] && nodes[i].op) c++;
        return c;
    }

    // ---------------------------------------------------------- ruin & recreate
    // remove target's exclusive construction, re-solve with all other values as leaves
    bool ruinRecreate(int ti) {
        u64 t = P.targets[ti];
        compact();
        int n = nodes.size();
        int tn = nodeIdx.get(t);
        if (tn < 0 || nodes[tn].op == 0) return false;
        int before = countOps();
        // reference counts from needed nodes excluding t's own subtree
        // Compute nodes needed when t is NOT required as a target (but still required if used by others)
        vector<char> need(n, 0);
        for (int k = 0; k < (int)P.targets.size(); k++) {
            if (k == ti) continue;
            int i = nodeIdx.get(P.targets[k]);
            if (i >= 0) need[i] = 1;
        }
        for (int i = n - 1; i >= 0; i--)
            if (need[i] && nodes[i].op) need[nodes[i].a] = need[nodes[i].b] = 1;
        if (need[tn]) return false;  // t used by others; skip (could handle later)
        // backup
        vector<Node> backup = nodes;
        // drop nodes not needed (t's exclusive chain)
        vector<Node> keep;
        vector<int> mp(n, -1);
        for (int i = 0; i < n; i++)
            if (need[i] || nodes[i].op == 0) {
                mp[i] = keep.size();
                keep.push_back(nodes[i]);
            }
        for (auto& x : keep)
            if (x.op) x.a = mp[x.a], x.b = mp[x.b];
        nodes = keep;
        nodeIdx.clear();
        for (int i = 0; i < (int)nodes.size(); i++) nodeIdx.insert(nodes[i].v, i);
        // leaves: all nodes (up to cap: prefer ... ) use larger cap here
        Params savedP = prm;
        vector<Node> mid = nodes;
        int bestAfter = INT32_MAX;
        vector<Node> bestN;
        for (int v = 0; v < prm.rrVariants; v++) {
            nodes = mid;
            rebuildIdx();
            prm = savedP;
            if (v == 1) prm.alpha += 0.05, prm.leafCap -= 24;
            if (v == 2) prm.alpha -= 0.03, prm.leafCap += 24, prm.smallCap -= 10;
            if (v == 3) prm.beam *= 2;
            solveBest(t);
            int a = countOps();
            if (a < bestAfter) bestAfter = a, bestN = nodes;
        }
        prm = savedP;
        nodes = bestN;
        rebuildIdx();
        int after = countOps();
        if (after < before) return true;
        nodes = backup;
        nodeIdx.clear();
        for (int i = 0; i < (int)nodes.size(); i++) nodeIdx.insert(nodes[i].v, i);
        return false;
    }

    // large neighbourhood search: drop a group of targets with their private helpers, re-solve jointly
    void lns(int iters) {
        int nt = P.targets.size();
        Params base = prm;
        uniform_real_distribution<double> U(0, 1);
        for (int it = 0; it < iters; it++) {
            compact();
            int cur = countOps();
            vector<Node> backup = nodes;
            int m = 1 + rng() % max(1, min(prm.lnsM, nt));
            vector<int> ids(nt);
            for (int i = 0; i < nt; i++) ids[i] = i;
            vector<int> R;
            if (U(rng) < 0.5) {  // contiguous block in creation order
                vector<pair<int,int>> pos;
                for (int i = 0; i < nt; i++) pos.push_back({nodeIdx.get(P.targets[i]), i});
                sort(pos.begin(), pos.end());
                int st = rng() % nt;
                for (int k = 0; k < m && st + k < nt; k++) R.push_back(pos[st + k].second);
            } else {
                shuffle(ids.begin(), ids.end(), rng);
                R.assign(ids.begin(), ids.begin() + m);
            }
            vector<char> inR(nt, 0);
            for (int i : R) inR[i] = 1;
            int n = nodes.size();
            vector<char> need(n, 0);
            for (int k = 0; k < nt; k++) {
                if (inR[k]) continue;
                int i = nodeIdx.get(P.targets[k]);
                if (i >= 0) need[i] = 1;
            }
            for (int i = n - 1; i >= 0; i--)
                if (need[i] && nodes[i].op) need[nodes[i].a] = need[nodes[i].b] = 1;
            vector<Node> keep;
            vector<int> mp(n, -1);
            for (int i = 0; i < n; i++)
                if (need[i] || nodes[i].op == 0) { mp[i] = keep.size(); keep.push_back(nodes[i]); }
            for (auto& x : keep) if (x.op) x.a = mp[x.a], x.b = mp[x.b];
            nodes = keep;
            rebuildIdx();
            palette();
            prm.alpha = 0.14 + 0.16 * U(rng);
            prm.beam = 12 + rng() % 30;
            prm.leafCap = 64 + rng() % 32;
            prm.smallCap = 30 + rng() % 20;
            shuffle(R.begin(), R.end(), rng);
            if (U(rng) < 0.5) sort(R.begin(), R.end());
            for (int i : R) solveBest(P.targets[i]);
            prm = base;
            int nw = countOps();
            if (nw > cur || (nw == cur && U(rng) < 0.3)) {
                if (nw > cur) { nodes = backup; rebuildIdx(); }
            }
        }
        compact();
    }

    void ruinRecreateAll() {
        int n = P.targets.size();
        for (int it = 0; it < prm.rrIters; it++) {
            bool any = false;
            vector<int> ord(n);
            for (int i = 0; i < n; i++) ord[i] = i;
            shuffle(ord.begin(), ord.end(), rng);
            for (int i : ord) any |= ruinRecreate(i);
            if (!any) break;
        }
        compact();
    }

    // ---------------------------------------------------------- register allocation
    // returns instruction list; empty on failure
    vector<Ins> allocate() {
        compact();
        vector<Node> base = nodes;
        costAware = false;
        vector<Ins> best = allocateOrder();
        costAware = true;
        { auto p0 = allocateOrder(); if (!p0.empty() && (best.empty() || p0.size() < best.size())) best = p0; }
        int nt = P.targets.size();
        vector<int> tn;
        for (u64 t : P.targets) { int i = nodeIdx.get(t); if (i >= 0 && nodes[i].op) tn.push_back(i); }
        sort(tn.begin(), tn.end());
        tn.erase(unique(tn.begin(), tn.end()), tn.end());
        (void)nt;
        for (int v = 0; v < prm.allocTries; v++) {
            costAware = (v % 3 != 2);
            allocNoise = v < 4 ? 0.0 : 0.3;
            nodes = base;
            rebuildIdx();
            vector<int> t2 = tn;
            if (v % 2 == 1) t2 = greedyTargetOrder(tn, v >= 2 ? 1.5 : 0.0);
            else if (v >= 2) {  // small random perturbation of target order
                for (int k = 0; k + 1 < (int)t2.size(); k++)
                    if (rng() % 4 == 0) swap(t2[k], t2[k + 1]);
            }
            vector<int> ord = lazyOrder(t2, v % 2 == 1);
            applyOrder({}, ord);
            auto p = allocateOrder();
            if (!p.empty() && (best.empty() || p.size() < best.size())) {
                best = p;
                bestT = t2; bestSwap = v % 2 == 1; bestCA = costAware;
            }
        }
        // hill climbing over the target emission order, judged by the real allocation
        if (!bestT.empty()) {
            vector<int> cur = bestT;
            int curLen = best.size();
            int ssa = 0;
            for (auto& x : base) ssa += x.op != 0;
            for (int it = 0; it < prm.allocClimb && curLen > ssa; it++) {
                vector<int> t2 = cur;
                int m = t2.size();
                if (m < 2) break;
                int a = rng() % m, b = rng() % m;
                if (rng() & 1) swap(t2[a], t2[b]);
                else { int x = t2[a]; t2.erase(t2.begin() + a); t2.insert(t2.begin() + b, x); }
                bool sw = (rng() % 8 == 0) ? !bestSwap : bestSwap;
                costAware = bestCA; allocNoise = 0;
                nodes = base;
                rebuildIdx();
                applyOrder({}, lazyOrder(t2, sw));
                auto p = allocateOrder();
                if (p.empty()) continue;
                if ((int)p.size() <= curLen) {
                    if ((int)p.size() < (int)best.size()) best = p;
                    curLen = p.size(); cur = t2; bestSwap = sw;
                }
            }
        }
        bestT.clear();
        nodes = base;
        rebuildIdx();
        return best;
    }
    // emit next the target whose dependency set adds the fewest not-yet-emitted values
    vector<int> greedyTargetOrder(const vector<int>& tn, double noise) {
        int n = nodes.size();
        vector<vector<int>> deps(tn.size());
        for (size_t k = 0; k < tn.size(); k++) {
            vector<char> seen(n, 0);
            vector<int> st = {tn[k]};
            while (!st.empty()) {
                int u = st.back(); st.pop_back();
                if (seen[u] || nodes[u].op == 0) continue;
                seen[u] = 1; deps[k].push_back(u);
                st.push_back(nodes[u].a); st.push_back(nodes[u].b);
            }
        }
        vector<char> em(n, 0), used(tn.size(), 0);
        vector<int> out;
        for (size_t step = 0; step < tn.size(); step++) {
            int bk = -1; double bc = 1e18;
            for (size_t k = 0; k < tn.size(); k++) {
                if (used[k]) continue;
                int c = 0;
                for (int u : deps[k]) c += !em[u];
                double cc = c + noise * uniform_real_distribution<double>(0, 1)(rng);
                if (cc < bc) bc = cc, bk = k;
            }
            used[bk] = 1;
            out.push_back(tn[bk]);
            for (int u : deps[bk]) em[u] = 1;
        }
        return out;
    }
    bool costAware = false;
    vector<int> bestT;
    bool bestSwap = false, bestCA = true;
    double allocNoise = 0;
    vector<Ins> allocateOrder() {
        int n = nodes.size();
        int R = P.regs;
        int ns = P.starts.size();
        // uses positions
        vector<vector<int>> uses(n);
        for (int i = 0; i < n; i++)
            if (nodes[i].op) {
                uses[nodes[i].a].push_back(i);
                if (nodes[i].b != nodes[i].a) uses[nodes[i].b].push_back(i);
            }
        vector<int> useptr(n, 0);
        vector<int> reg(n, -1);
        vector<int> regval(R, -1);
        for (int i = 0; i < ns; i++) reg[i] = i, regval[i] = i;
        vector<Ins> out;
        auto nextUse = [&](int v, int pos) -> int {
            auto& u = uses[v];
            while (useptr[v] < (int)u.size() && u[useptr[v]] < pos) useptr[v]++;
            return useptr[v] < (int)u.size() ? u[useptr[v]] : INT32_MAX;
        };
        // recursive materialise
        function<int(int, int, vector<int>&)> ensure;
        function<int(int, vector<int>&)> getReg;
        getReg = [&](int pos, vector<int>& pinned) -> int {
            // free register: empty or holding value with no next use (and not pinned)
            int bestR = -1, bestNU = -1;
            for (int r = 0; r < R; r++) {
                if (regval[r] < 0) return r;
            }
            double bestSc = -1;
            for (int r = 0; r < R; r++) {
                int v = regval[r];
                if (find(pinned.begin(), pinned.end(), v) != pinned.end()) continue;
                if (nodes[v].op == 0) continue;  // never evict starts
                int nu = nextUse(v, pos);
                if (nu == INT32_MAX) return r;
                if (costAware) {
                    // rebuild cost: 1 + operands that are not currently in a register (one level)
                    int rc = 1;
                    if (reg[nodes[v].a] < 0) rc += 1 + (nodes[nodes[v].a].op == 0 ? 50 : 0);
                    if (nodes[v].b != nodes[v].a && reg[nodes[v].b] < 0) rc += 1 + (nodes[nodes[v].b].op == 0 ? 50 : 0);
                    double sc = (double)(nu - pos + 1) / (rc * rc) * (1.0 + allocNoise * uniform_real_distribution<double>(0, 1)(rng));
                    if (sc > bestSc) bestSc = sc, bestR = r;
                } else if (nu > bestNU) bestNU = nu, bestR = r;
            }
            return bestR;
        };
        int remats = 0;
        ensure = [&](int v, int pos, vector<int>& pinned) -> int {
            if (reg[v] >= 0) return reg[v];
            if (nodes[v].op == 0) return -1;
            if (++remats > 400) return -1;
            int ra = ensure(nodes[v].a, pos, pinned);
            if (ra < 0) return -1;
            pinned.push_back(nodes[v].a);
            int rb = ensure(nodes[v].b, pos, pinned);
            if (rb < 0) return -1;
            pinned.push_back(nodes[v].b);
            ra = reg[nodes[v].a];
            int d = getReg(pos, pinned);
            if (d < 0) return -1;
            if (regval[d] >= 0) reg[regval[d]] = -1;
            out.push_back({nodes[v].op, ra, rb, d});
            regval[d] = v;
            reg[v] = d;
            return d;
        };
        for (int i = ns; i < n; i++) {
            vector<int> pinned;
            int ra = ensure(nodes[i].a, i, pinned);
            if (ra < 0) return {};
            pinned.push_back(nodes[i].a);
            int rb = ensure(nodes[i].b, i, pinned);
            if (rb < 0) return {};
            pinned.push_back(nodes[i].b);
            ra = reg[nodes[i].a];
            rb = reg[nodes[i].b];
            // operands may be overwritten if this is their last use
            // advance use pointers past i
            int d = -1;
            // prefer register of operand whose next use after i is none
            for (int v : {nodes[i].a, nodes[i].b}) {
                if (nodes[v].op == 0) continue;
                if (nextUse(v, i + 1) == INT32_MAX) { d = reg[v]; break; }
            }
            if (d < 0) {
                vector<int> pin2 = pinned;
                d = getReg(i + 1, pin2);
            }
            if (d < 0) return {};
            if (regval[d] >= 0) reg[regval[d]] = -1;
            out.push_back({nodes[i].op, ra, rb, d});
            regval[d] = i;
            reg[i] = d;
        }
        return out;
    }
};

// ------------------------------------------------------------------ verifier
int verify(const Puzzle& P, const vector<Solver::Ins>& prog) {
    vector<u64> r(P.regs, 0);
    vector<char> def(P.regs, 0);
    unordered_set<u64> seen;
    for (size_t i = 0; i < P.starts.size(); i++) r[i] = P.starts[i], def[i] = 1, seen.insert(P.starts[i]);
    for (auto& in : prog) {
        if (in.i < 0 || in.j < 0 || in.d < 0 || in.i >= P.regs || in.j >= P.regs || in.d >= P.regs) return -1;
        if (!def[in.i] || !def[in.j]) return -2;
        u64 a = r[in.i], b = r[in.j], v;
        if (in.op == '+') { if (a > P.lim - b) return -3; v = a + b; }
        else if (in.op == '-') { if (a <= b) return -4; v = a - b; }
        else if (in.op == '*') { if (!mulok(a, b, P.lim)) return -5; v = a * b; }
        else { if (b == 0 || a % b) return -6; v = a / b; }
        if (v < 1 || v > P.lim) return -7;
        r[in.d] = v;
        def[in.d] = 1;
        seen.insert(v);
    }
    for (u64 t : P.targets)
        if (!seen.count(t)) return -8;
    if (prog.size() > 4096) return -9;
    return prog.size();
}

string progJson(const vector<Solver::Ins>& p) {
    string s = "[";
    for (size_t k = 0; k < p.size(); k++) {
        if (k) s += ",";
        s += "[\"";
        s += p[k].op;
        s += "\"," + to_string(p[k].i) + "," + to_string(p[k].j) + "," + to_string(p[k].d) + "]";
    }
    return s + "]";
}

vector<Puzzle> readPuzzles(const string& fn) {
    vector<Puzzle> v;
    ifstream f(fn);
    string line;
    while (getline(f, line)) {
        istringstream ss(line);
        Puzzle p;
        int ns, nt;
        ss >> p.id >> p.lim >> p.regs >> ns;
        p.starts.resize(ns);
        for (auto& x : p.starts) ss >> x;
        ss >> nt;
        p.targets.resize(nt);
        for (auto& x : p.targets) ss >> x;
        v.push_back(p);
    }
    return v;
}

// load existing best: id len json  (json program) - we only keep lengths + text
struct Best { int len = 1 << 30; string json; };

static vector<Solver::Ins> parseProgS(const string& s) {
    vector<Solver::Ins> out;
    size_t i = 0;
    while ((i = s.find("[\"", i)) != string::npos) {
        char op = s[i + 2];
        i += 4;
        int x[3];
        for (int k = 0; k < 3; k++) {
            while (s[i] == ',' || s[i] == ' ') i++;
            int v = 0;
            while (isdigit(s[i])) v = v * 10 + (s[i++] - '0');
            x[k] = v;
        }
        out.push_back({op, x[0], x[1], x[2]});
    }
    return out;
}

#ifndef NO_MAIN
int main(int argc, char** argv) {
    string pf = "puzzles.txt", out = "out.tsv";
    int threads = 10, from = 0, to = 1 << 30, configs = 1;
    Params base;
    vector<string> cfgStrs;
    string seedBank;
    double tlimit = 0;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        auto nx = [&]() { return string(argv[++i]); };
        if (a == "-p") pf = nx();
        else if (a == "-o") out = nx();
        else if (a == "-t") threads = stoi(nx());
        else if (a == "-from") from = stoi(nx());
        else if (a == "-to") to = stoi(nx());
        else if (a == "-beam") base.beam = stoi(nx());
        else if (a == "-depth") base.depth = stoi(nx());
        else if (a == "-alpha") base.alpha = stod(nx());
        else if (a == "-leaf") base.leafCap = stoi(nx());
        else if (a == "-sbits") base.smallBits = stoi(nx());
        else if (a == "-scap") base.smallCap = stoi(nx());
        else if (a == "-order") base.order = stoi(nx());
        else if (a == "-finish") base.finish = stoi(nx());
        else if (a == "-rr") base.rrIters = stoi(nx());
        else if (a == "-seed") base.seed = stoi(nx());
        else if (a == "-d1f") base.d1factors = stoi(nx());
        else if (a == "-maxd2") base.maxD2 = stoi(nx());
        else if (a == "-pal") base.palette = stoi(nx());
        else if (a == "-ebeam") base.evalBeam = stoi(nx());
        else if (a == "-lam") base.laM = stoi(nx());
        else if (a == "-tail") base.tailIters = stoi(nx());
        else if (a == "-tailmin") base.tailMin = stoi(nx());
        else if (a == "-tailmax") base.tailMax = stoi(nx());
        else if (a == "-law") base.laW = stod(nx());
        else if (a == "-bigbits") base.bigBits = stoi(nx());
        else if (a == "-fintop") base.finTop = stoi(nx());
        else if (a == "-rrv") base.rrVariants = stoi(nx());
        else if (a == "-seedbank") seedBank = nx();
        else if (a == "-tlimit") tlimit = stod(nx());
        else if (a == "-pbeam") base.pbeam = stoi(nx());
        else if (a == "-pvar") base.pvar = stoi(nx());
        else if (a == "-atries") base.allocTries = stoi(nx());
        else if (a == "-aclimb") base.allocClimb = stoi(nx());
        else if (a == "-finmid") base.finMid = stoi(nx());
        else if (a == "-lns") base.lnsIters = stoi(nx());
        else if (a == "-lnsm") base.lnsM = stoi(nx());
        else if (a == "-bigcap") base.bigCap = stoi(nx());
        else if (a == "-ef") base.evalF = stoi(nx());
        else if (a == "-onoise") base.orderNoise = stod(nx());
        else if (a == "-vz") base.vzThresh = stoi(nx());
        else if (a == "-virt") base.virtMax = stoi(nx());
        else if (a == "-d2maxc") base.d2maxc = stoi(nx());
        else if (a == "-fmaxc") base.fmaxc = stoi(nx());
        else if (a == "-d2f") base.d2factors = stoi(nx());
        else if (a == "-d2fbits") base.d2fbits = stoi(nx());
        else if (a == "-cfg") cfgStrs.push_back(nx());  // "order,seed,leaf,beam,alpha"
    }
    auto puzzles = readPuzzles(pf);
    to = min(to, (int)puzzles.size());
    vector<Params> cfgs;
    if (cfgStrs.empty()) cfgs.push_back(base);
    for (auto& s : cfgStrs) {
        Params p = base;
        int o, sd, lf, bm;
        double al;
        sscanf(s.c_str(), "%d,%d,%d,%d,%lf", &o, &sd, &lf, &bm, &al);
        p.order = o, p.seed = sd, p.leafCap = lf, p.beam = bm, p.alpha = al;
        cfgs.push_back(p);
    }
    map<string, string> seedProgs;
    if (!seedBank.empty()) {
        ifstream f(seedBank);
        string line;
        while (getline(f, line)) {
            size_t p1 = line.find('\t'), p2 = line.find('\t', p1 + 1);
            if (p2 != string::npos) seedProgs[line.substr(0, p1)] = line.substr(p2 + 1);
        }
    }
    vector<Best> best(puzzles.size());
    atomic<int> next(from);
    mutex mu;
    long long total = 0;
    auto t0 = chrono::steady_clock::now();
    auto work = [&]() {
        while (true) {
            int pi = next++;
            if (pi >= to) break;
            if (tlimit > 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() > tlimit) break;
            const Puzzle& P = puzzles[pi];
            Best b;
            if (!seedBank.empty()) {
                auto it = seedProgs.find(P.id);
                if (it == seedProgs.end()) continue;
                auto sp = parseProgS(it->second);
                int l0 = verify(P, sp);
                if (l0 > 0) b.len = l0, b.json = it->second;
                for (auto& c : cfgs) {
                    Solver S(P, c);
                    if (!S.loadProgram(sp)) break;
                    S.ruinRecreateAll();
                    if (c.lnsIters) S.lns(c.lnsIters);
                    auto prog = S.allocate();
                    int len = prog.empty() ? -100 : verify(P, prog);
                    if (len > 0 && len < b.len) b.len = len, b.json = progJson(prog);
                }
                lock_guard<mutex> g(mu);
                best[pi] = b;
                total += b.len;
                continue;
            }
            for (auto& c : cfgs) {
                Solver S(P, c);
                S.solveAll();
                S.ruinRecreateAll();
                int c0 = S.countOps();
                if (c.lnsIters) S.lns(c.lnsIters);
                if (getenv("ELFDBG2")) fprintf(stderr, "%s ops %d -> %d\n", P.id.c_str(), c0, S.countOps());
                auto prog = S.allocate();
                int len = prog.empty() ? -100 : verify(P, prog);
                if (getenv("ELFDBG2")) fprintf(stderr, "%s alloc %d\n", P.id.c_str(), len);
                if (len < 0) {
                    fprintf(stderr, "FAIL %s code %d\n", P.id.c_str(), len);
                    continue;
                }
                if (len < b.len) b.len = len, b.json = progJson(prog);
            }
            lock_guard<mutex> g(mu);
            best[pi] = b;
            total += b.len;
        }
    };
    vector<thread> th;
    for (int i = 0; i < threads; i++) th.emplace_back(work);
    for (auto& x : th) x.join();
    double secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    ofstream fo(out);
    for (int i = from; i < to; i++)
        if (!best[i].json.empty()) fo << puzzles[i].id << "\t" << best[i].len << "\t" << best[i].json << "\n";
    fprintf(stderr, "TOTAL %lld over %d puzzles  (%.1fs)\n", total, to - from, secs);
    return 0;
}
#endif

// Santa 2026 - The Elf Calculator
// Greedy "approximate + residual" solver with exact meet-in-the-middle search.
// build: g++ -O3 -march=native -std=c++17 -pthread solver.cpp -o solver
// usage: solver <in.txt> <out.txt> <restarts> <threads> <seed> [eA eB]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <climits>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>
#include <fstream>
#include <iostream>
using namespace std;
typedef long long ll;
typedef unsigned long long ull;
typedef __int128 i128;

static const int NR = 48;
enum { ADD = 0, SUB = 1, MUL = 2, DIV = 3 };
static const char OPC[4] = {'+', '-', '*', '/'};

// result of a op b, or 0 if the instruction would be illegal
static inline ll ap(int op, ll a, ll b, ll L) {
    switch (op) {
        case ADD: return (a <= L - b) ? a + b : 0;
        case SUB: return a > b ? a - b : 0;
        case MUL: { i128 p = (i128)a * b; return p <= (i128)L ? (ll)p : 0; }
        case DIV: return (b > 0 && a % b == 0) ? a / b : 0;
    }
    return 0;
}

// all x with res = (x op c) [xl] or res = (c op x) [!xl]
struct Back { ll x; int op; bool xl; };
static inline int backs(ll res, ll c, ll L, Back* o) {
    int n = 0;
    if (res > c) o[n++] = {res - c, ADD, true};
    if (res <= L - c) o[n++] = {res + c, SUB, true};
    if (c > res) o[n++] = {c - res, SUB, false};
    if (c > 1 && res % c == 0) o[n++] = {res / c, MUL, true};
    if (c > 1 && (i128)res * c <= (i128)L) o[n++] = {res * c, DIV, true};
    if (c > res && c % res == 0) o[n++] = {c / res, DIV, false};
    return n;
}
static inline ll isqrtExact(ll v) {
    ll r = (ll)sqrtl((long double)v);
    while (r > 0 && (i128)r * r > v) --r;
    while ((i128)(r + 1) * (r + 1) <= v) ++r;
    return (i128)r * r == v ? r : 0;
}

struct HMap {
    int logc = 0; ull mask = 0;
    vector<ull> key; vector<int> val; vector<uint32_t> stamp; uint32_t cur = 1;
    void init(int lc) { logc = lc; mask = (1ULL << lc) - 1; key.assign(1ULL << lc, 0); val.assign(1ULL << lc, 0); stamp.assign(1ULL << lc, 0); cur = 1; }
    void clear() { if (++cur == 0) { fill(stamp.begin(), stamp.end(), 0); cur = 1; } }
    inline ull h(ull k) const { return (k * 0x9E3779B97F4A7C15ULL) >> (64 - logc); }
    inline int find(ull k) const {
        ull i = h(k);
        while (stamp[i] == cur) { if (key[i] == k) return val[i]; i = (i + 1) & mask; }
        return -1;
    }
    inline bool insert(ull k, int v) {
        ull i = h(k);
        while (stamp[i] == cur) { if (key[i] == k) return false; i = (i + 1) & mask; }
        stamp[i] = cur; key[i] = k; val[i] = v; return true;
    }
};

struct Puzzle { string id; ll L; vector<ll> start, targets; };
struct Ins { int op, a, b, d; };

// plan operand: >= 0 register, < 0 : -(k+1) = result of plan step k
struct PStep { int op, a, b; };
struct Plan {
    vector<PStep> st;
    int memoKind[8], memoIdx[8], memoCode[8]; int nm = 0;
    int push(int op, int a, int b) { st.push_back({op, a, b}); return -(int)st.size(); }
    int memo(int kind, int idx) const { for (int i = 0; i < nm; i++) if (memoKind[i] == kind && memoIdx[i] == idx) return memoCode[i]; return INT_MIN; }
    void addMemo(int kind, int idx, int code) { if (nm < 8) { memoKind[nm] = kind; memoIdx[nm] = idx; memoCode[nm] = code; nm++; } }
    void clear() { st.clear(); nm = 0; }
};

struct Params {
    double eA = 0.0, eB = 0.0;    // rate-score tweaks (bonus bits for finishing, extra cost for open residuals)
    double noise = 0.0;
    int refineK = 12;
    int keepStart = 0;            // never evict starting registers
    int exactCommit = 3;          // outer loop commits exact plans up to this cost
};

struct Solver {
    const Puzzle* P = nullptr; ll L = 0; Params prm; mt19937_64 rng;
    ll reg[NR]; ll lastUse[NR]; ll clk = 0; int pinCnt[NR]; bool keep[NR];
    vector<Ins> prog;
    vector<ll> need;     // remaining target values
    int depthGuard = 0;
    long long stIter = 0, stApprox = 0, stFall = 0;

    // tables
    int nV = 0; ll Vv[NR]; int Vr[NR];
    HMap hV, h1, h2;
    struct E1 { ll v; int op; int a, b; };
    struct E2 { ll v; int op; int p; int r; int form; }; // 0: P1 op reg, 1: reg op P1, 2: P1 op P1(same)
    vector<E1> P1; vector<E2> P2;
    vector<ll> P1sv; vector<int> P1si;   // sorted P1 values
    bool fresh = false;

    Solver() { hV.init(8); h1.init(15); h2.init(22); P1.reserve(8192); P2.reserve(1 << 21); }

    void reset(const Puzzle& pz, const Params& p, ull seed) {
        P = &pz; L = pz.L; prm = p; rng.seed(seed);
        for (int i = 0; i < NR; i++) { reg[i] = 0; lastUse[i] = 0; pinCnt[i] = 0; keep[i] = false; }
        clk = 0; prog.clear(); need.clear(); fresh = false;
        for (size_t i = 0; i < pz.start.size(); i++) { reg[i] = pz.start[i]; lastUse[i] = ++clk; keep[i] = prm.keepStart; }
        for (ll t : pz.targets) {
            bool have = false; for (ll s : pz.start) if (s == t) have = true;
            if (!have && find(need.begin(), need.end(), t) == need.end()) need.push_back(t);
        }
    }

    void cover(ll v) {
        for (size_t i = 0; i < need.size(); i++) if (need[i] == v) { need[i] = need.back(); need.pop_back(); return; }
    }

    int chooseDest(ull protect) {
        for (int r = 0; r < NR; r++) if (reg[r] == 0 && !((protect >> r) & 1)) return r;
        for (int r = 0; r < NR; r++) {
            if (((protect >> r) & 1) || pinCnt[r]) continue;
            for (int q = 0; q < NR; q++) if (q != r && reg[q] == reg[r]) return r;
        }
        int best = -1; ll bu = LLONG_MAX;
        for (int r = 0; r < NR; r++) {
            if (((protect >> r) & 1) || pinCnt[r] || keep[r]) continue;
            if (lastUse[r] < bu) { bu = lastUse[r]; best = r; }
        }
        if (best < 0) for (int r = 0; r < NR; r++) {
            if (((protect >> r) & 1) || pinCnt[r]) continue;
            if (lastUse[r] < bu) { bu = lastUse[r]; best = r; }
        }
        return best;
    }

    // run a plan; returns register holding the value of operand code `fin`
    int emit(const Plan& pl, int fin) {
        int m = (int)pl.st.size();
        int tmp[64];
        for (int s = 0; s < m; s++) {
            const PStep& st = pl.st[s];
            int ra = st.a >= 0 ? st.a : tmp[-st.a - 1];
            int rb = st.b >= 0 ? st.b : tmp[-st.b - 1];
            ll v = ap(st.op, reg[ra], reg[rb], L);
            if (v <= 0) { fprintf(stderr, "internal error: bad plan step\n"); exit(1); }
            ull protect = 0;
            for (int q = s + 1; q < m; q++) {
                int x[2] = {pl.st[q].a, pl.st[q].b};
                for (int k = 0; k < 2; k++) { if (x[k] >= 0) protect |= 1ULL << x[k]; else if (-x[k] - 1 < s) protect |= 1ULL << tmp[-x[k] - 1]; }
            }
            if (fin >= 0) protect |= 1ULL << fin;
            int d = chooseDest(protect);
            if (d < 0) { fprintf(stderr, "internal error: no register\n"); exit(1); }
            prog.push_back({st.op, ra, rb, d});
            reg[d] = v; ++clk; lastUse[ra] = clk; lastUse[rb] = clk; lastUse[d] = clk;
            tmp[s] = d;
            cover(v);
        }
        fresh = false;
        if (fin >= 0) { lastUse[fin] = ++clk; return fin; }
        return tmp[-fin - 1];
    }

    // ------------------------------------------------------------------ tables
    void buildTables() {
        if (fresh) return;
        hV.clear(); nV = 0;
        for (int r = 0; r < NR; r++) if (reg[r] && hV.insert((ull)reg[r], nV)) { Vv[nV] = reg[r]; Vr[nV] = r; nV++; }
        h1.clear(); P1.clear();
        auto add1 = [&](ll v, int op, int a, int b) {
            if (v <= 0 || hV.find((ull)v) >= 0) return;
            if (h1.insert((ull)v, (int)P1.size())) P1.push_back({v, op, a, b});
        };
        for (int i = 0; i < nV; i++) for (int j = i; j < nV; j++) {
            ll a = Vv[i], b = Vv[j]; int ra = Vr[i], rb = Vr[j];
            if (a < b) { swap(a, b); swap(ra, rb); }
            add1(ap(ADD, a, b, L), ADD, ra, rb);
            add1(ap(MUL, a, b, L), MUL, ra, rb);
            if (a != b) add1(a - b, SUB, ra, rb);
            add1(ap(DIV, a, b, L), DIV, ra, rb);
        }
        int n1 = (int)P1.size();
        vector<pair<ll,int>> tmp(n1);
        for (int k = 0; k < n1; k++) tmp[k] = {P1[k].v, k};
        sort(tmp.begin(), tmp.end());
        P1sv.resize(n1); P1si.resize(n1);
        for (int k = 0; k < n1; k++) { P1sv[k] = tmp[k].first; P1si[k] = tmp[k].second; }
        h2.clear(); P2.clear();
        auto add2 = [&](ll v, int op, int p, int r, int form) {
            if (v <= 0 || hV.find((ull)v) >= 0 || h1.find((ull)v) >= 0) return;
            if (h2.insert((ull)v, (int)P2.size())) P2.push_back({v, op, p, r, form});
        };
        for (int p = 0; p < n1; p++) {
            ll x = P1[p].v;
            for (int i = 0; i < nV; i++) {
                ll c = Vv[i]; int rc = Vr[i];
                add2(ap(ADD, x, c, L), ADD, p, rc, 0);
                add2(ap(MUL, x, c, L), MUL, p, rc, 0);
                if (x > c) { add2(x - c, SUB, p, rc, 0); if (x % c == 0) add2(x / c, DIV, p, rc, 0); }
                else if (c > x) { add2(c - x, SUB, p, rc, 1); if (c % x == 0) add2(c / x, DIV, p, rc, 1); }
            }
            add2(ap(ADD, x, x, L), ADD, p, -1, 2);
            add2(ap(MUL, x, x, L), MUL, p, -1, 2);
        }
        fresh = true;
    }

    // ------------------------------------------------------------------ plan pieces
    int pushP1(Plan& pl, int k) {
        int c = pl.memo(1, k); if (c != INT_MIN) return c;
        c = pl.push(P1[k].op, P1[k].a, P1[k].b); pl.addMemo(1, k, c); return c;
    }
    int pushP2(Plan& pl, int k) {
        int c = pl.memo(2, k); if (c != INT_MIN) return c;
        const E2& e = P2[k]; int x = pushP1(pl, e.p);
        if (e.form == 0) c = pl.push(e.op, x, e.r);
        else if (e.form == 1) c = pl.push(e.op, e.r, x);
        else c = pl.push(e.op, x, x);
        pl.addMemo(2, k, c); return c;
    }
    // kind 0: V index, 1: P1, 2: P2. returns -1 if not found
    inline int lookup(ll v, int& idx) const {
        int k = hV.find((ull)v); if (k >= 0) { idx = k; return 0; }
        k = h1.find((ull)v); if (k >= 0) { idx = k; return 1; }
        k = h2.find((ull)v); if (k >= 0) { idx = k; return 2; }
        return -1;
    }
    int pushRef(Plan& pl, int kind, int idx) {
        if (kind == 0) return Vr[idx];
        if (kind == 1) return pushP1(pl, idx);
        return pushP2(pl, idx);
    }
    static inline int combine(Plan& pl, int op, bool xl, int x, int c) { return xl ? pl.push(op, x, c) : pl.push(op, c, x); }

    // exact search for t with cost <= maxc. returns cost (or -1); fills plan & final code
    int exact(ll t, int maxc, Plan& pl, int& fin) {
        pl.clear();
        int idx, kind = lookup(t, idx);
        if (kind >= 0 && kind <= maxc) { fin = pushRef(pl, kind, idx); return (int)pl.st.size(); }
        if (maxc < 3) return -1;
        Back b1[6], b2[6];
        // t = P2 op v
        for (int i = 0; i < nV; i++) {
            int n = backs(t, Vv[i], L, b1);
            for (int q = 0; q < n; q++) {
                int k = h2.find((ull)b1[q].x);
                if (k >= 0) { int y = pushP2(pl, k); fin = combine(pl, b1[q].op, b1[q].xl, y, Vr[i]); return (int)pl.st.size(); }
            }
        }
        // t = P1 op P1
        int n1 = (int)P1.size();
        for (int k = 0; k < n1; k++) {
            int n = backs(t, P1[k].v, L, b1);
            for (int q = 0; q < n; q++) {
                int k2 = h1.find((ull)b1[q].x);
                if (k2 >= 0) { int x = pushP1(pl, k2); int y = pushP1(pl, k); fin = combine(pl, b1[q].op, b1[q].xl, x, y); return (int)pl.st.size(); }
            }
        }
        // t = z+z, z*z  (z in P2)
        if (!(t & 1)) { int k = h2.find((ull)(t / 2)); if (k >= 0) { int z = pushP2(pl, k); fin = pl.push(ADD, z, z); return (int)pl.st.size(); } }
        { ll s = isqrtExact(t); if (s > 1) { int k = h2.find((ull)s); if (k >= 0) { int z = pushP2(pl, k); fin = pl.push(MUL, z, z); return (int)pl.st.size(); } } }
        if (maxc < 4) return -1;
        // t = P2 op P1
        for (int k = 0; k < n1; k++) {
            int n = backs(t, P1[k].v, L, b1);
            for (int q = 0; q < n; q++) {
                int k2 = h2.find((ull)b1[q].x);
                if (k2 >= 0) { int y = pushP2(pl, k2); int x = pushP1(pl, k); fin = combine(pl, b1[q].op, b1[q].xl, y, x); return (int)pl.st.size(); }
            }
        }
        // t = (P2 op v) op w
        for (int i = 0; i < nV; i++) {
            int n = backs(t, Vv[i], L, b1);
            for (int q = 0; q < n; q++) {
                ll y = b1[q].x;
                for (int j = 0; j < nV; j++) {
                    int m = backs(y, Vv[j], L, b2);
                    for (int w = 0; w < m; w++) {
                        int k = h2.find((ull)b2[w].x);
                        if (k >= 0) {
                            int z = pushP2(pl, k);
                            int yc = combine(pl, b2[w].op, b2[w].xl, z, Vr[j]);
                            fin = combine(pl, b1[q].op, b1[q].xl, yc, Vr[i]);
                            return (int)pl.st.size();
                        }
                    }
                }
            }
        }
        return -1;
    }

    // ------------------------------------------------------------------ approximation
    struct Cand { double score; ll A; int cost; int type; int k1, k2, i, j, op1, op2; bool xl1, xl2; };
    // type 0: V[i]; 1: P1[k1]; 2: P1[k1] op1 V[i]; 3: P1[k1] op1 P1[k2]; 4: (P1[k1] op1 V[i]) op2 V[j]
    double est(ll r) {
        if (r <= 0) return 1e9;
        int idx, kind = lookup(r, idx);
        if (kind >= 0) return kind;
        double e = prm.eA + prm.eB * log2((double)r);
        return e < 3 ? 3 : e;
    }
    template <class F> inline void nearP1(long double x, F f) {
        if (x < 0.5L || P1sv.empty()) return;
        ll xi = x > 4e18L ? (ll)4e18 : (ll)x;
        size_t lo = lower_bound(P1sv.begin(), P1sv.end(), xi) - P1sv.begin();
        if (lo < P1sv.size()) f(P1si[lo]);
        if (lo > 0) f(P1si[lo - 1]);
        if (lo + 1 < P1sv.size() && P1sv[lo] == xi) f(P1si[lo + 1]);
    }
    // inverse of y = x op c (xl) / y = c op x (!xl), for approximation
    static inline long double inv(long double y, int op, bool xl, long double c) {
        if (op == ADD) return y - c;
        if (op == SUB) return xl ? y + c : c - y;
        if (op == MUL) return y / c;
        return -1;
    }
    static const int NAOP = 4;
    const int aop[4] = {ADD, SUB, MUL, SUB};
    const bool axl[4] = {true, true, true, false};

    struct TopK {
        vector<Cand> v; int K;
        void init(int k) { K = k; v.clear(); }
        void add(const Cand& c) {
            if ((int)v.size() < K) { v.push_back(c); push_heap(v.begin(), v.end(), [](const Cand& a, const Cand& b) { return a.score < b.score; }); return; }
            if (c.score >= v.front().score) return;
            pop_heap(v.begin(), v.end(), [](const Cand& a, const Cand& b) { return a.score < b.score; });
            v.back() = c;
            push_heap(v.begin(), v.end(), [](const Cand& a, const Cand& b) { return a.score < b.score; });
        }
    };

    // score = -(bits of t removed per instruction); residual cost known exactly when r is in V/P1/P2
    inline double rateScore(ll t, int cost, ll r, int cr) {
        double bt = log2((double)t);
        double bits, ins;
        if (r == 0) { bits = bt + prm.eA; ins = max(cost, 1); }
        else if (cr >= 0) { bits = bt + prm.eA; ins = cost + 1 + cr; }
        else { bits = bt - log2((double)r); ins = cost + 1 + prm.eB; }
        double s = -bits / ins;
        if (prm.noise > 0) s *= 1.0 + prm.noise * 0.1 * (double)(rng() % 1000) / 1000.0;
        return s;
    }
    inline void consider(ll t, Cand c, TopK& top) {
        if (c.A <= 0 || c.A > L) return;
        ll r = c.A > t ? c.A - t : t - c.A;
        if (r + r >= t) return;   // must remove at least one bit
        int idx, kind = r ? lookup(r, idx) : 0;
        c.score = rateScore(t, c.cost, r, kind);
        top.add(c);
    }

    void approx(ll t, TopK& top, bool deep) {
        Cand c{};
        for (int i = 0; i < nV; i++) { c = {}; c.type = 0; c.i = i; c.A = Vv[i]; c.cost = 0; consider(t, c, top); }
        nearP1((long double)t, [&](int k) { Cand d{}; d.type = 1; d.k1 = k; d.A = P1[k].v; d.cost = 1; consider(t, d, top); });
        // type 2
        for (int i = 0; i < nV; i++) for (int o = 0; o < NAOP; o++) {
            long double x = inv((long double)t, aop[o], axl[o], (long double)Vv[i]);
            nearP1(x, [&](int k) {
                Cand d{}; d.type = 2; d.k1 = k; d.i = i; d.op1 = aop[o]; d.xl1 = axl[o]; d.cost = 2;
                d.A = axl[o] ? ap(aop[o], P1[k].v, Vv[i], L) : ap(aop[o], Vv[i], P1[k].v, L);
                consider(t, d, top);
            });
        }
        // type 3: P1 op P1
        int n1 = (int)P1.size();
        for (int k2 = 0; k2 < n1; k2++) for (int o = 0; o < 3; o++) {
            long double x = inv((long double)t, aop[o], true, (long double)P1[k2].v);
            nearP1(x, [&](int k) {
                Cand d{}; d.type = 3; d.k1 = k; d.k2 = k2; d.op1 = aop[o]; d.xl1 = true; d.cost = (k == k2) ? 2 : 3;
                d.A = ap(aop[o], P1[k].v, P1[k2].v, L);
                consider(t, d, top);
            });
        }
        if (!deep) return;
        // type 4: (P1 op1 v) op2 w
        for (int j = 0; j < nV; j++) for (int o2 = 0; o2 < NAOP; o2++) {
            long double y = inv((long double)t, aop[o2], axl[o2], (long double)Vv[j]);
            if (y < 1) continue;
            for (int i = 0; i < nV; i++) for (int o1 = 0; o1 < NAOP; o1++) {
                long double x = inv(y, aop[o1], axl[o1], (long double)Vv[i]);
                nearP1(x, [&](int k) {
                    Cand d{}; d.type = 4; d.k1 = k; d.i = i; d.j = j; d.op1 = aop[o1]; d.xl1 = axl[o1]; d.op2 = aop[o2]; d.xl2 = axl[o2]; d.cost = 3;
                    ll yv = axl[o1] ? ap(aop[o1], P1[k].v, Vv[i], L) : ap(aop[o1], Vv[i], P1[k].v, L);
                    if (yv <= 0) return;
                    d.A = axl[o2] ? ap(aop[o2], yv, Vv[j], L) : ap(aop[o2], Vv[j], yv, L);
                    consider(t, d, top);
                });
            }
        }
    }
    int buildCand(Plan& pl, const Cand& c) {
        pl.clear();
        switch (c.type) {
            case 0: return Vr[c.i];
            case 1: return pushP1(pl, c.k1);
            case 2: { int x = pushP1(pl, c.k1); return combine(pl, c.op1, c.xl1, x, Vr[c.i]); }
            case 3: { int x = pushP1(pl, c.k1); int y = pushP1(pl, c.k2); return pl.push(c.op1, x, y); }
            case 4: { int x = pushP1(pl, c.k1); int y = combine(pl, c.op1, c.xl1, x, Vr[c.i]); return combine(pl, c.op2, c.xl2, y, Vr[c.j]); }
        }
        return 0;
    }

    // ------------------------------------------------------------------ fallback: binary ladder from 1
    int fallback(ll t) {
        stFall++;
        buildTables();
        int one = -1;
        for (int r = 0; r < NR; r++) if (reg[r] == 1) one = r;
        if (one < 0) {
            int src = -1; for (int r = 0; r < NR; r++) if (reg[r]) { src = r; break; }
            Plan pl; int f = pl.push(DIV, src, src); one = emit(pl, f);
        }
        pinCnt[one]++;
        int hb = 63 - __builtin_clzll((ull)t);
        int cur = one;
        for (int b = hb - 1; b >= 0; b--) {
            Plan pl; int f = pl.push(ADD, cur, cur); int nc = emit(pl, f);
            if ((t >> b) & 1) { Plan p2; int f2 = p2.push(ADD, nc, one); nc = emit(p2, f2); }
            cur = nc;
        }
        pinCnt[one]--;
        return cur;
    }

    // ------------------------------------------------------------------ build value t, return its register
    int solveValue(ll t, int depth) {
        stIter++;
        buildTables();
        Plan pl; int fin;
        if (exact(t, 4, pl, fin) >= 0) return emit(pl, fin);
        if (depth > 40) return fallback(t);
        stApprox++;
        TopK top; top.init(max(prm.refineK, 1));
        approx(t, top, true);
        if (top.v.empty()) return fallback(t);
        sort(top.v.begin(), top.v.end(), [](const Cand& a, const Cand& b) { return a.score < b.score; });
        // refine: exact cost of the residual (up to 4)
        Cand best = top.v[0]; double bs = 1e18;
        for (auto& c : top.v) {
            ll r = c.A > t ? c.A - t : t - c.A;
            int cr = 0;
            if (r) { Plan tp; int tf; cr = exact(r, 4, tp, tf); }
            double s = rateScore(t, c.cost, r, cr);
            if (s < bs) { bs = s; best = c; }
        }
        Plan pa; int code = buildCand(pa, best);
        int ra = pa.st.empty() ? code : emit(pa, code);
        ll A = reg[ra];
        if (A == t) return ra;
        pinCnt[ra]++;
        ll r = A > t ? A - t : t - A;
        int rr = solveValue(r, depth + 1);
        pinCnt[ra]--;
        if (reg[ra] != A || reg[rr] != r) { fprintf(stderr, "internal error: lost operand\n"); exit(1); }
        Plan pf; int f = (A < t) ? pf.push(ADD, ra, rr) : pf.push(SUB, ra, rr);
        return emit(pf, f);
    }

    vector<Ins> run() {
        int guard = 0;
        while (!need.empty() && guard++ < 1000) {
            buildTables();
            // cheap exact plans first
            int bestC = 99; Plan bestPl; int bestFin = 0;
            vector<ll> order = need; shuffle(order.begin(), order.end(), rng);
            for (ll t : order) {
                Plan pl; int fin; int c = exact(t, min(prm.exactCommit, bestC - 1), pl, fin);
                if (c >= 0 && c < bestC) { bestC = c; bestPl = pl; bestFin = fin; if (c <= 1) break; }
            }
            if (bestC <= prm.exactCommit) { emit(bestPl, bestFin); continue; }
            // choose the target with the best approximation score
            ll pick = order[0]; double ps = 1e18;
            for (ll t : order) {
                TopK top; top.init(1); approx(t, top, false);
                double s = top.v.empty() ? 1e17 : top.v[0].score;
                if (s < ps) { ps = s; pick = t; }
            }
            solveValue(pick, 0);
        }
        return prog;
    }
};

static bool verify(const Puzzle& pz, const vector<Ins>& prog) {
    ll reg[NR]; for (int i = 0; i < NR; i++) reg[i] = 0;
    for (size_t i = 0; i < pz.start.size(); i++) reg[i] = pz.start[i];
    vector<ll> need = pz.targets;
    auto cov = [&](ll v) { for (auto& x : need) if (x == v) x = 0; };
    for (ll s : pz.start) cov(s);
    for (auto& in : prog) {
        if (in.a < 0 || in.b < 0 || in.d < 0 || in.a >= NR || in.b >= NR || in.d >= NR) return false;
        if (!reg[in.a] || !reg[in.b]) return false;
        ll v = ap(in.op, reg[in.a], reg[in.b], pz.L);
        if (v <= 0) return false;
        reg[in.d] = v; cov(v);
    }
    for (ll x : need) if (x) return false;
    return prog.size() <= 4096;
}

// drop instructions that neither first-produce a target nor feed one
static vector<Ins> dce(const Puzzle& pz, const vector<Ins>& prog) {
    int m = (int)prog.size();
    vector<int> dA(m), dB(m); vector<ll> val(m);
    int last[NR]; ll reg[NR];
    for (int i = 0; i < NR; i++) { last[i] = -1; reg[i] = 0; }
    for (size_t i = 0; i < pz.start.size(); i++) reg[i] = pz.start[i];
    for (int i = 0; i < m; i++) {
        dA[i] = last[prog[i].a]; dB[i] = last[prog[i].b];
        val[i] = ap(prog[i].op, reg[prog[i].a], reg[prog[i].b], pz.L);
        reg[prog[i].d] = val[i]; last[prog[i].d] = i;
    }
    vector<char> nd(m, 0);
    for (ll t : pz.targets) {
        bool inStart = false; for (ll s : pz.start) if (s == t) inStart = true;
        if (inStart) continue;
        for (int i = 0; i < m; i++) if (val[i] == t) { nd[i] = 1; break; }
    }
    for (int i = m - 1; i >= 0; i--) if (nd[i]) { if (dA[i] >= 0) nd[dA[i]] = 1; if (dB[i] >= 0) nd[dB[i]] = 1; }
    vector<Ins> out;
    for (int i = 0; i < m; i++) if (nd[i]) out.push_back(prog[i]);
    return out;
}

static vector<Puzzle> readPuzzles(const char* fn) {
    ifstream in(fn); int n; in >> n; vector<Puzzle> v(n);
    for (int i = 0; i < n; i++) {
        int ns, nt; in >> v[i].id >> v[i].L >> ns; v[i].start.resize(ns);
        for (auto& x : v[i].start) in >> x;
        in >> nt; v[i].targets.resize(nt);
        for (auto& x : v[i].targets) in >> x;
    }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: solver in out restarts threads seed [eA eB]\n"); return 1; }
    vector<Puzzle> pz = readPuzzles(argv[1]);
    int restarts = atoi(argv[3]), threads = atoi(argv[4]); ull seed = strtoull(argv[5], 0, 10);
    Params base;
    if (argc >= 8) { base.eA = atof(argv[6]); base.eB = atof(argv[7]); }
    vector<vector<Ins>> best(pz.size());
    atomic<int> next(0), doneCnt(0); mutex mu;
    auto t0 = chrono::steady_clock::now();
    bool dbg = getenv("DEBUG") != nullptr;
    auto worker = [&]() {
        Solver S;
        while (true) {
            int i = next++;
            if (i >= (int)pz.size()) break;
            auto tp = chrono::steady_clock::now();
            for (int r = 0; r < restarts; r++) {
                Params p = base;
                if (r > 0) { p.noise = 0.3 + 0.3 * (r % 4); p.keepStart = (r / 2) % 2; }
                S.stIter = S.stApprox = S.stFall = 0;
                S.reset(pz[i], p, seed * 1000003ULL + i * 7919ULL + r);
                vector<Ins> prog = dce(pz[i], S.run());
                if (!verify(pz[i], prog)) { lock_guard<mutex> lk(mu); fprintf(stderr, "INVALID %s restart %d\n", pz[i].id.c_str(), r); continue; }
                if (best[i].empty() || prog.size() < best[i].size()) best[i] = prog;
            }
            int dc = ++doneCnt;
            if (dbg) {
                lock_guard<mutex> lk(mu);
                fprintf(stderr, "%s len=%zu targets=%zu time=%.2f iter=%lld approx=%lld fall=%lld\n", pz[i].id.c_str(), best[i].size(), pz[i].targets.size(),
                        chrono::duration<double>(chrono::steady_clock::now() - tp).count(), S.stIter, S.stApprox, S.stFall);
            } else if (dc % 100 == 0) {
                lock_guard<mutex> lk(mu);
                fprintf(stderr, "%d/%zu done, %.1fs\n", dc, pz.size(), chrono::duration<double>(chrono::steady_clock::now() - t0).count());
            }
        }
    };
    vector<thread> th; for (int k = 0; k < threads; k++) th.emplace_back(worker);
    for (auto& t : th) t.join();
    ofstream out(argv[2]); long long total = 0; int bad = 0;
    for (size_t i = 0; i < pz.size(); i++) {
        if (best[i].empty() && !pz[i].targets.empty()) bad++;
        out << pz[i].id << " " << best[i].size();
        for (auto& in : best[i]) out << " " << OPC[in.op] << " " << in.a << " " << in.b << " " << in.d;
        out << "\n"; total += best[i].size();
    }
    fprintf(stderr, "TOTAL %lld  (missing %d)  time %.1fs\n", total, bad, chrono::duration<double>(chrono::steady_clock::now() - t0).count());
    return 0;
}

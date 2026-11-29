// elfopt.cpp - value-pool cone re-synthesis for Santa 2026 Elf Calculator programs.
// Reads puzzles+programs (simple text), returns improved programs. Python re-verifies everything.
#include <bits/stdc++.h>
using namespace std;
typedef long long ll;
typedef unsigned long long ull;
static const int NREG = 48;
static int CORE = 48;
static int LATE = 1;
static int HUBS = 0;

struct Step { int op; ll x, y, r; };        // op: 0 + ,1 - ,2 * ,3 /
struct Node { int op, a, b; };              // a,b: node ids (<0 leaves: -1-k)
struct Puzzle { string id; ll lim; vector<ll> start, targets; vector<array<int,4>> prog; };

static inline bool doop(int op, ll x, ll y, ll lim, ll &r) {
    switch (op) {
        case 0: r = x + y; return r <= lim;
        case 1: r = x - y; return r > 0;
        case 2: { __int128 p = (__int128)x * y; if (p > lim) return false; r = (ll)p; return true; }
        default: if (y == 0 || x % y) return false; r = x / y; return r > 0;
    }
}

// ---------- open addressing hash: value -> (op, x, y) ----------
struct Tab {
    vector<ull> key; vector<ll> xs, ys; vector<signed char> op; size_t mask = 0, n = 0;
    void init(size_t cap) { size_t c = 16; while (c < cap * 2) c <<= 1; key.assign(c, 0); xs.resize(c); ys.resize(c); op.resize(c); mask = c - 1; n = 0; }
    static inline ull h(ull k) { k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33; return k; }
    inline long find(ull k) const { size_t i = h(k) & mask; while (key[i]) { if (key[i] == k) return (long)i; i = (i + 1) & mask; } return -1; }
    inline bool insert(ull k, int o, ll x, ll y) {
        if ((n + 1) * 2 > key.size()) grow();
        size_t i = h(k) & mask; while (key[i]) { if (key[i] == k) return false; i = (i + 1) & mask; }
        key[i] = k; op[i] = o; xs[i] = x; ys[i] = y; n++; return true;
    }
    void grow() {
        Tab t; t.init(key.size());
        for (size_t i = 0; i < key.size(); i++) if (key[i]) t.insert(key[i], op[i], xs[i], ys[i]);
        *this = std::move(t);
    }
};

// all (op, ordered operands) producing r from x,y (x,y unordered)
static inline int combos(ll x, ll y, ll lim, Step out[6]) {
    int k = 0; ll r;
    if (doop(0, x, y, lim, r)) out[k++] = {0, x, y, r};
    if (doop(2, x, y, lim, r)) out[k++] = {2, x, y, r};
    if (x > y) out[k++] = {1, x, y, x - y}; else if (y > x) out[k++] = {1, y, x, y - x};
    if (doop(3, x, y, lim, r)) out[k++] = {3, x, y, r};
    if (x != y && doop(3, y, x, lim, r)) out[k++] = {3, y, x, r};
    return k;
}
// unknown w with known c such that final step gives t. returns steps with w placeholder in x or y.
struct Inv { ll w; int op; bool wfirst; };
static inline int inverses(ll t, ll c, ll lim, Inv out[6]) {
    int k = 0;
    if (t > c) out[k++] = {t - c, 0, true};            // w + c
    if (t + c <= lim) out[k++] = {t + c, 1, true};     // w - c
    if (c > t) out[k++] = {c - t, 1, false};           // c - w
    if (t % c == 0) out[k++] = {t / c, 2, true};       // w * c
    { __int128 p = (__int128)t * c; if (p <= lim) out[k++] = {(ll)p, 3, true}; }  // w / c
    if (c % t == 0) out[k++] = {c / t, 3, false};      // c / w
    return k;
}
static inline Step mkstep(const Inv &iv, ll c, ll t) { return iv.wfirst ? Step{iv.op, iv.w, c, t} : Step{iv.op, c, iv.w, t}; }

struct Searcher {
    ll lim; vector<ll> pool; unordered_set<ll> pset; Tab H1;
    void build(const vector<ll> &p, ll L) {
        lim = L; pool = p; sort(pool.begin(), pool.end()); pool.erase(unique(pool.begin(), pool.end()), pool.end());
        pset.clear(); pset.reserve(pool.size() * 2); for (ll v : pool) pset.insert(v);
        H1.init(pool.size() * pool.size() * 3 + 16);
        Step s[6];
        for (size_t i = 0; i < pool.size(); i++) for (size_t j = i; j < pool.size(); j++) {
            int k = combos(pool[i], pool[j], lim, s);
            for (int q = 0; q < k; q++) if (!pset.count(s[q].r)) H1.insert((ull)s[q].r, s[q].op, s[q].x, s[q].y);
        }
    }
    inline bool inPool(ll v) const { return pset.count(v) > 0; }
    inline bool h1(ll v, Step &st) const { long i = H1.find((ull)v); if (i < 0) return false; st = {H1.op[i], H1.xs[i], H1.ys[i], v}; return true; }
    // return steps building t with <= maxd ops, empty if none found
    vector<Step> search(ll t, int maxd) {
        Step a, b; Inv iv[6], iv2[6];
        if (maxd >= 1 && h1(t, a)) return {a};
        if (maxd < 2) return {};
        for (ll c : pool) { int k = inverses(t, c, lim, iv); for (int q = 0; q < k; q++) if (h1(iv[q].w, a)) return {a, mkstep(iv[q], c, t)}; }
        if (t % 2 == 0 && h1(t / 2, a)) return {a, Step{0, t / 2, t / 2, t}};
        { ll s = (ll)sqrtl((long double)t); for (ll u = max(1LL, s - 2); u <= s + 2; u++) if ((__int128)u * u == t && h1(u, a)) return {a, Step{2, u, u, t}}; }
        if (maxd < 3) return {};
        // C1 op C1
        for (size_t i = 0; i < H1.key.size(); i++) if (H1.key[i]) {
            ll u = (ll)H1.key[i]; int k = inverses(t, u, lim, iv);
            for (int q = 0; q < k; q++) if (iv[q].w != u && h1(iv[q].w, b)) {
                Step su{H1.op[i], H1.xs[i], H1.ys[i], u};
                return {su, b, mkstep(iv[q], u, t)};
            }
        }
        // ((p.q).c).c2
        for (ll c2 : pool) {
            int k = inverses(t, c2, lim, iv);
            for (int q = 0; q < k; q++) {
                ll w = iv[q].w; if (inPool(w)) continue;
                for (ll c : pool) {
                    int k2 = inverses(w, c, lim, iv2);
                    for (int q2 = 0; q2 < k2; q2++) if (h1(iv2[q2].w, a)) return {a, mkstep(iv2[q2], c, w), mkstep(iv[q], c2, t)};
                }
            }
        }
        return {};
    }

    // ---- deeper shapes over a core pool (most recent values) ----
    vector<ll> core; Tab H1c, H2c;
    void build_core(const vector<ll> &recent) {
        core = recent; sort(core.begin(), core.end()); core.erase(unique(core.begin(), core.end()), core.end());
        Step s[6];
        H1c.init(core.size() * core.size() * 3 + 16);
        for (size_t i = 0; i < core.size(); i++) for (size_t j = i; j < core.size(); j++) {
            int k = combos(core[i], core[j], lim, s);
            for (int q = 0; q < k; q++) if (!pset.count(s[q].r)) H1c.insert((ull)s[q].r, s[q].op, s[q].x, s[q].y);
        }
        H2c.init(H1c.n * core.size() * 3 + 16);
        for (size_t i = 0; i < H1c.key.size(); i++) if (H1c.key[i]) {
            ll u = (ll)H1c.key[i];
            for (ll c : core) { int k = combos(u, c, lim, s); for (int q = 0; q < k; q++) { ll r = s[q].r; if (!pset.count(r) && H1.find((ull)r) < 0) H2c.insert((ull)r, s[q].op, s[q].x, s[q].y); } }
            int k = combos(u, u, lim, s); for (int q = 0; q < k; q++) { ll r = s[q].r; if (!pset.count(r) && H1.find((ull)r) < 0) H2c.insert((ull)r, s[q].op, s[q].x, s[q].y); }
        }
    }
    // expand a value into steps (pool -> H1/H1c -> H2c)
    bool expand(ll v, vector<Step> &out) {
        if (pset.count(v)) return true;
        long i = H1.find((ull)v);
        if (i >= 0) { out.push_back({H1.op[i], H1.xs[i], H1.ys[i], v}); return true; }
        i = H1c.find((ull)v);
        if (i >= 0) { out.push_back({H1c.op[i], H1c.xs[i], H1c.ys[i], v}); return true; }
        i = H2c.find((ull)v);
        if (i >= 0) { ll x = H2c.xs[i], y = H2c.ys[i]; int op = H2c.op[i];
            if (!expand(x, out)) return false; if (y != x && !expand(y, out)) return false; out.push_back({op, x, y, v}); return true; }
        return false;
    }
    inline bool inH2(ll v) const { return H2c.find((ull)v) >= 0; }
    inline bool inH1any(ll v) const { return H1.find((ull)v) >= 0 || H1c.find((ull)v) >= 0; }
    vector<Step> finish(vector<ll> parts, Step last) {
        vector<Step> out; for (ll p : parts) if (!expand(p, out)) return {};
        // dedupe identical steps (shared intermediates)
        vector<Step> d; unordered_set<ll> seen; for (auto &s : out) if (!seen.count(s.r)) { seen.insert(s.r); d.push_back(s); }
        d.push_back(last); return d;
    }

    // ---- product-window search: t = A*B (+|-) C ----
    vector<ll> sH1, sH2;  // sorted keys
    void build_sorted() {
        sH1.clear(); for (size_t i = 0; i < H1.key.size(); i++) if (H1.key[i]) sH1.push_back((ll)H1.key[i]);
        for (size_t i = 0; i < H1c.key.size(); i++) if (H1c.key[i]) sH1.push_back((ll)H1c.key[i]);
        sort(sH1.begin(), sH1.end()); sH1.erase(unique(sH1.begin(), sH1.end()), sH1.end());
        sH2.clear(); for (size_t i = 0; i < H2c.key.size(); i++) if (H2c.key[i]) sH2.push_back((ll)H2c.key[i]);
        sort(sH2.begin(), sH2.end());
    }
    int lvl(ll v) const { if (pset.count(v)) return 0; if (H1.find((ull)v) >= 0 || H1c.find((ull)v) >= 0) return 1; if (H2c.find((ull)v) >= 0) return 2; return 9; }
    // A from SA (sorted), B from SB list; C must have level <= cmax
    vector<Step> prodwin(ll t, const vector<ll> &SA, int la, const vector<ll> &SB, int lb, int cmax, int maxd) {
        int base = la + lb + 2; if (base > maxd) return {};
        for (ll B : SB) {
            if (B < 2) continue;
            ll a0 = t / B; auto it = lower_bound(SA.begin(), SA.end(), a0);
            for (int dir = 0; dir < 2; dir++) {
                auto jt = it; if (dir == 1) { if (jt == SA.begin()) continue; --jt; }
                for (int sc = 0; sc < 24; sc++) {
                    ll A = *jt; __int128 X = (__int128)A * B;
                    if (X > lim) { if (dir == 0) break; }
                    else {
                        ll Xv = (ll)X; ll C = Xv > t ? Xv - t : t - Xv;
                        if (C == 0) { if (base - 1 <= maxd) { auto r = finish({A, B}, Step{2, A, B, t}); if (!r.empty() && (int)r.size() <= maxd) return r; } }
                        else { int lc = lvl(C); if (lc <= cmax && base + lc <= maxd) {
                            auto r = finish({A, B, C}, Step{2, A, B, Xv}); if (r.empty()) goto nxt;
                            r.push_back(Xv > t ? Step{1, Xv, C, t} : Step{0, Xv, C, t});
                            { vector<Step> d; unordered_set<ll> seen; for (auto &s : r) if (!seen.count(s.r)) { seen.insert(s.r); d.push_back(s); }
                              if ((int)d.size() <= maxd) return d; } } }
                    }
                    nxt:
                    if (dir == 0) { ++jt; if (jt == SA.end()) break; } else { if (jt == SA.begin()) break; --jt; }
                }
            }
        }
        return {};
    }
    vector<Step> search_prod(ll t, int maxd) {
        if (sH1.empty()) build_sorted();
        vector<Step> r;
        if (maxd >= 5) {
            r = prodwin(t, sH1, 1, sH1, 1, 1, 5); if (!r.empty()) return r;      // (p.q)*(r.s) +- (u.v)
            r = prodwin(t, sH2, 2, sH1, 1, 0, 5); if (!r.empty()) return r;      // H2 * H1 +- pool
            r = prodwin(t, sH2, 2, pool, 0, 1, 5); if (!r.empty()) return r;     // H2 * pool +- H1
        }
        if (maxd >= 6) {
            r = prodwin(t, sH2, 2, sH1, 1, 1, 6); if (!r.empty()) return r;
            r = prodwin(t, sH1, 1, sH1, 1, 2, 6); if (!r.empty()) return r;
            r = prodwin(t, sH2, 2, pool, 0, 2, 6); if (!r.empty()) return r;
        }
        return {};
    }
    vector<Step> search_deep(ll t, int maxd) {
        Inv iv[6], iv2[6];
        if (maxd >= 4) {
            // A: t = w (.) v, w in H2c, v in H1(full)
            for (size_t i = 0; i < H1.key.size(); i++) if (H1.key[i]) {
                ll v = (ll)H1.key[i]; int k = inverses(t, v, lim, iv);
                for (int q = 0; q < k; q++) if (iv[q].w != v && inH2(iv[q].w)) { auto r = finish({iv[q].w, v}, mkstep(iv[q], v, t)); if (!r.empty() && (int)r.size() <= maxd) return r; }
            }
            // B: t = ((w (.) c') (.) c), w in H2c, c,c' in pool
            for (ll c : pool) { int k = inverses(t, c, lim, iv);
                for (int q = 0; q < k; q++) { ll w = iv[q].w; if (pset.count(w)) continue;
                    for (ll c2 : pool) { int k2 = inverses(w, c2, lim, iv2);
                        for (int q2 = 0; q2 < k2; q2++) if (inH2(iv2[q2].w)) { auto r = finish({iv2[q2].w}, mkstep(iv2[q2], c2, w)); if (r.empty()) continue; r.push_back(mkstep(iv[q], c, t)); if ((int)r.size() <= maxd) return r; } } } }
            // C: t = (u (.) v) (.) c, u in H1c, v in H1 ; c in core
            for (ll c : core) { int k = inverses(t, c, lim, iv);
                for (int q = 0; q < k; q++) { ll w = iv[q].w; if (pset.count(w)) continue;
                    for (size_t i = 0; i < H1c.key.size(); i++) if (H1c.key[i]) { ll u = (ll)H1c.key[i]; int k2 = inverses(w, u, lim, iv2);
                        for (int q2 = 0; q2 < k2; q2++) if (iv2[q2].w != u && H1.find((ull)iv2[q2].w) >= 0) { auto r = finish({u, iv2[q2].w}, mkstep(iv2[q2], u, w)); if (r.empty()) continue; r.push_back(mkstep(iv[q], c, t)); if ((int)r.size() <= maxd) return r; } } } }
        }
        if (maxd >= 5) {
            // D: t = w (.) w2, w,w2 in H2c
            for (size_t i = 0; i < H2c.key.size(); i++) if (H2c.key[i]) {
                ll w2 = (ll)H2c.key[i]; int k = inverses(t, w2, lim, iv);
                for (int q = 0; q < k; q++) if (inH2(iv[q].w)) { auto r = finish({iv[q].w, w2}, mkstep(iv[q], w2, t)); if (!r.empty() && (int)r.size() <= maxd) return r; }
            }
            // E: t = ((w (.) c) (.) v), w in H2c, c in core, v in H1c
            for (size_t i = 0; i < H1c.key.size(); i++) if (H1c.key[i]) { ll v = (ll)H1c.key[i]; int k = inverses(t, v, lim, iv);
                for (int q = 0; q < k; q++) { ll w = iv[q].w; if (pset.count(w)) continue;
                    for (ll c : core) { int k2 = inverses(w, c, lim, iv2);
                        for (int q2 = 0; q2 < k2; q2++) if (inH2(iv2[q2].w)) { auto r = finish({iv2[q2].w}, mkstep(iv2[q2], c, w)); if (r.empty()) continue; auto r2 = finish({v}, mkstep(iv[q], v, t)); 
                            vector<Step> all = r; all.push_back(mkstep(iv2[q2], c, w)); for (auto &s : r2) all.push_back(s);
                            vector<Step> d; unordered_set<ll> seen; for (auto &s : all) if (!seen.count(s.r)) { seen.insert(s.r); d.push_back(s); }
                            if ((int)d.size() <= maxd) return d; } } } }
        }
        return {};
    }
};

// ---------- DAG utilities ----------
static void to_dag(const Puzzle &P, const vector<array<int,4>> &prog, vector<Node> &nodes, vector<ll> &val) {
    int k = P.start.size(); vector<int> reg(NREG, INT_MIN);
    for (int i = 0; i < k; i++) reg[i] = -1 - i;
    nodes.clear(); val.assign(prog.size(), 0);
    auto V = [&](int id) { return id < 0 ? P.start[-1 - id] : val[id]; };
    for (size_t s = 0; s < prog.size(); s++) {
        auto &in = prog[s]; int na = reg[in[1]], nb = reg[in[2]];
        nodes.push_back({in[0], na, nb}); ll r; doop(in[0], V(na), V(nb), P.lim, r); val[s] = r; reg[in[3]] = s;
    }
}
static bool allocate(const Puzzle &P, const vector<Node> &nodes, vector<array<int,4>> &out) {
    int n = nodes.size(), k = P.start.size();
    vector<int> lastLeaf(k, -1), last(n, -1);
    for (int i = 0; i < n; i++) for (int o : {nodes[i].a, nodes[i].b}) { if (o < 0) lastLeaf[-1 - o] = i; else last[o] = i; }
    auto L = [&](int id) { return id < 0 ? lastLeaf[-1 - id] : last[id]; };
    vector<int> occ(NREG, INT_MIN), where_leaf(k), where_node(n, -1);
    for (int i = 0; i < k; i++) { occ[i] = -1 - i; where_leaf[i] = i; }
    out.clear();
    for (int i = 0; i < n; i++) {
        int ra = nodes[i].a < 0 ? where_leaf[-1 - nodes[i].a] : where_node[nodes[i].a];
        int rb = nodes[i].b < 0 ? where_leaf[-1 - nodes[i].b] : where_node[nodes[i].b];
        if (ra < 0 || rb < 0) return false;
        int pick = -1;
        for (int r = 0; r < NREG; r++) {
            int o = occ[r];
            bool fr = (o == INT_MIN) || L(o) <= i;
            if (!fr) continue;
            if (o == nodes[i].a || o == nodes[i].b) { pick = r; break; }
            if (pick < 0) pick = r;
        }
        if (pick < 0) return false;
        out.push_back({nodes[i].op, ra, rb, pick});
        int o = occ[pick]; if (o != INT_MIN) { if (o < 0) where_leaf[-1 - o] = -1; else where_node[o] = -1; }
        occ[pick] = i; where_node[i] = pick;
    }
    return true;
}
static int verify(const Puzzle &P, const vector<array<int,4>> &prog) {
    vector<ll> reg(NREG, 0); vector<char> def(NREG, 0);
    for (size_t i = 0; i < P.start.size(); i++) { reg[i] = P.start[i]; def[i] = 1; }
    unordered_set<ll> need(P.targets.begin(), P.targets.end());
    for (ll v : P.start) need.erase(v);
    for (auto &in : prog) {
        if (!def[in[1]] || !def[in[2]]) return -1;
        ll r; if (!doop(in[0], reg[in[1]], reg[in[2]], P.lim, r)) return -1;
        reg[in[3]] = r; def[in[3]] = 1; need.erase(r);
    }
    return need.empty() ? (int)prog.size() : -1;
}

// exclusive cones of first-target nodes
static void cones(const Puzzle &P, const vector<Node> &nodes, const vector<ll> &val, vector<int> &first, vector<vector<int>> &cone) {
    int n = nodes.size();
    unordered_set<ll> T(P.targets.begin(), P.targets.end()), cov;
    for (ll v : P.start) if (T.count(v)) cov.insert(v);
    vector<vector<int>> cons(n);
    for (int i = 0; i < n; i++) { if (nodes[i].a >= 0) cons[nodes[i].a].push_back(i); if (nodes[i].b >= 0) cons[nodes[i].b].push_back(i); }
    vector<char> isfirst(n, 0); first.clear();
    for (int i = 0; i < n; i++) if (T.count(val[i]) && !cov.count(val[i])) { cov.insert(val[i]); first.push_back(i); isfirst[i] = 1; }
    if (HUBS) { vector<char> tf = isfirst; for (int i = 0; i < n; i++) if (!tf[i] && !cons[i].empty()) first.push_back(i); }
    cone.assign(first.size(), {});
    vector<int> mark(n, -1);
    for (size_t f = 0; f < first.size(); f++) {
        int s = first[f]; vector<int> C{s}; mark[s] = f; bool ch = true;
        while (ch) {
            ch = false;
            for (size_t ci = 0; ci < C.size(); ci++) {
                int i = C[ci];
                for (int o : {nodes[i].a, nodes[i].b}) {
                    if (o < 0 || mark[o] == (int)f || isfirst[o]) continue;
                    bool all = true; for (int c : cons[o]) if (mark[c] != (int)f) { all = false; break; }
                    if (all) { mark[o] = f; C.push_back(o); ch = true; }
                }
            }
        }
        cone[f] = C;
    }
}

// apply: remove cone, insert steps at position s
static vector<Node> apply_steps(const Puzzle &P, const vector<Node> &nodes, const vector<ll> &val, int s, const vector<int> &cone, const vector<Step> &steps) {
    vector<char> inC(nodes.size(), 0); for (int c : cone) inC[c] = 1;
    unordered_map<ll, int> byval; for (int k = (int)P.start.size() - 1; k >= 0; k--) byval[P.start[k]] = -1 - k;
    vector<Node> out; vector<int> remap(nodes.size(), INT_MIN);
    auto R = [&](int id) { return id < 0 ? id : remap[id]; };
    for (int i = 0; i < (int)nodes.size(); i++) {
        if (i == s) {
            for (auto &st : steps) { int a = byval.at(st.x), b = byval.at(st.y); out.push_back({st.op, a, b}); byval[st.r] = out.size() - 1; }
            remap[i] = out.size() - 1; continue;
        }
        if (inC[i]) continue;
        out.push_back({nodes[i].op, R(nodes[i].a), R(nodes[i].b)}); remap[i] = out.size() - 1; byval[val[i]] = out.size() - 1;
    }
    return out;
}

static vector<Node> apply_end(const Puzzle &P, const vector<Node> &nodes, const vector<ll> &val, const vector<int> &cone, const vector<Step> &steps) {
    vector<char> inC(nodes.size(), 0); for (int c : cone) inC[c] = 1;
    unordered_map<ll, int> byval; for (int k = (int)P.start.size() - 1; k >= 0; k--) byval[P.start[k]] = -1 - k;
    vector<Node> out; vector<int> remap(nodes.size(), INT_MIN);
    auto R = [&](int id) { return id < 0 ? id : remap[id]; };
    for (int i = 0; i < (int)nodes.size(); i++) { if (inC[i]) continue; out.push_back({nodes[i].op, R(nodes[i].a), R(nodes[i].b)}); remap[i] = out.size() - 1; byval[val[i]] = out.size() - 1; }
    for (auto &st : steps) { int a = byval.at(st.x), b = byval.at(st.y); out.push_back({st.op, a, b}); byval[st.r] = out.size() - 1; }
    return out;
}
static int improve(const Puzzle &P, vector<array<int,4>> &prog, int maxd, double tlimit) {
    auto t0 = chrono::steady_clock::now(); int gain = 0; bool any = true;
    unordered_set<int> tried;  // (target value hash ^ cone size) combos that failed at current program length
    while (any) {
        any = false;
        vector<Node> nodes; vector<ll> val; to_dag(P, prog, nodes, val);
        vector<int> first; vector<vector<int>> cone; cones(P, nodes, val, first, cone);
        vector<int> order(first.size()); iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(), [&](int a, int b) { return cone[a].size() > cone[b].size(); });
        for (int f : order) {
            if (chrono::duration<double>(chrono::steady_clock::now() - t0).count() > tlimit) return gain;
            int s = first[f]; int cs = cone[f].size(); if (cs <= 1) continue;
            vector<char> inC(nodes.size(), 0); for (int c : cone[f]) inC[c] = 1;
            vector<ll> pool(P.start.begin(), P.start.end());
            for (int i = 0; i < s; i++) if (!inC[i]) pool.push_back(val[i]);
            Searcher S; S.build(pool, P.lim);
            vector<Step> st = S.search(val[s], min(3, cs - 1));
            if (st.empty() && maxd >= 4 && cs - 1 >= 4) {
                vector<ll> recent(P.start.begin(), P.start.end());
                for (int i = s - 1; i >= 0 && (int)recent.size() < CORE; i--) if (!inC[i]) recent.push_back(val[i]);
                S.build_core(recent);
                st = S.search_deep(val[s], min(maxd, cs - 1));
                if (st.empty() && cs - 1 >= 5) st = S.search_prod(val[s], min(6, cs - 1));
            }
            bool atEnd = false;
            if (st.empty() && LATE) {
                bool hasCons = false; for (int i = s + 1; i < (int)nodes.size(); i++) if (nodes[i].a == s || nodes[i].b == s) { hasCons = true; break; }
                if (!hasCons) {
                    vector<ll> pool2(P.start.begin(), P.start.end());
                    for (int i = 0; i < (int)nodes.size(); i++) if (!inC[i]) pool2.push_back(val[i]);
                    Searcher S2; S2.build(pool2, P.lim);
                    st = S2.search(val[s], min(3, cs - 1));
                    if (st.empty() && maxd >= 4 && cs - 1 >= 4) {
                        vector<ll> recent(P.start.begin(), P.start.end());
                        for (int i = (int)nodes.size() - 1; i >= 0 && (int)recent.size() < CORE; i--) if (!inC[i]) recent.push_back(val[i]);
                        S2.build_core(recent); st = S2.search_deep(val[s], min(maxd, cs - 1));
                    }
                    atEnd = !st.empty();
                }
            }
            if (st.empty()) continue;
            vector<Node> nn = atEnd ? apply_end(P, nodes, val, cone[f], st) : apply_steps(P, nodes, val, s, cone[f], st);
            vector<array<int,4>> np;
            if (!allocate(P, nn, np)) continue;
            int L = verify(P, np);
            if (L < 0 || L >= (int)prog.size()) continue;
            gain += prog.size() - L; prog = np; any = true; break;
        }
    }
    return gain;
}


static vector<Step> search_any(const Puzzle &P, const vector<ll> &pool, const vector<ll> &recent, ll t, int maxd) {
    if (maxd <= 0) return {};
    Searcher S; S.build(pool, P.lim);
    vector<Step> st = S.search(t, min(3, maxd));
    if (st.empty() && maxd >= 4) { S.build_core(recent); st = S.search_deep(t, maxd); }
    return st;
}
static int joint_pass(const Puzzle &P, vector<array<int,4>> &prog, double tlimit) {
    auto t0 = chrono::steady_clock::now(); int gain = 0; bool any = true;
    while (any) {
        any = false;
        vector<Node> nodes; vector<ll> val; to_dag(P, prog, nodes, val);
        int n = nodes.size();
        vector<vector<int>> cons(n);
        for (int i = 0; i < n; i++) { if (nodes[i].a >= 0) cons[nodes[i].a].push_back(i); if (nodes[i].b >= 0) cons[nodes[i].b].push_back(i); }
        unordered_set<ll> T(P.targets.begin(), P.targets.end()), cov; for (ll v : P.start) if (T.count(v)) cov.insert(v);
        vector<int> first; vector<char> isf(n, 0);
        for (int i = 0; i < n; i++) if (T.count(val[i]) && !cov.count(val[i])) { cov.insert(val[i]); first.push_back(i); isf[i] = 1; }
        // candidate pairs: targets with no consumers that share an ancestor hub
        vector<int> leafT; for (int s : first) if (cons[s].empty()) leafT.push_back(s);
        for (size_t x = 0; x < leafT.size() && !any; x++) for (size_t y = x + 1; y < leafT.size() && !any; y++) {
            if (chrono::duration<double>(chrono::steady_clock::now() - t0).count() > tlimit) return gain;
            int si = leafT[x], sj = leafT[y];
            vector<char> in(n, 0); in[si] = in[sj] = 1; vector<int> R{si, sj}; bool ch = true;
            while (ch) { ch = false;
                for (size_t ci = 0; ci < R.size(); ci++) for (int o : {nodes[R[ci]].a, nodes[R[ci]].b}) {
                    if (o < 0 || in[o] || isf[o]) continue;
                    bool all = true; for (int c : cons[o]) if (!in[c]) { all = false; break; }
                    if (all) { in[o] = 1; R.push_back(o); ch = true; } } }
            int rs = R.size(); if (rs < 4) continue;
            // only pairs that actually share something (region bigger than sum of single cones is implied by shared hub)
            bool shared = false; for (int o : R) if (o != si && o != sj) { bool a = false, b = false; 
                // check reachability to both: cheap proxy - consumers include nodes on both sides
                (void)a; (void)b; shared = true; break; }
            if (!shared) continue;
            vector<ll> pool(P.start.begin(), P.start.end()), recent(P.start.begin(), P.start.end());
            for (int i = 0; i < n; i++) if (!in[i]) pool.push_back(val[i]);
            for (int i = n - 1; i >= 0 && (int)recent.size() < CORE; i--) if (!in[i]) recent.push_back(val[i]);
            for (int ord = 0; ord < 2 && !any; ord++) {
                ll ta = ord ? val[sj] : val[si], tb = ord ? val[si] : val[sj];
                for (int da = 1; da <= min(5, rs - 2) && !any; da++) {
                    vector<Step> s1 = search_any(P, pool, recent, ta, da);
                    if (s1.empty() || (int)s1.size() != da) { if (!s1.empty() && (int)s1.size() < da) continue; if (s1.empty()) continue; }
                    vector<ll> pool2 = pool, rec2 = recent; for (auto &s : s1) { pool2.push_back(s.r); rec2.push_back(s.r); }
                    int budget = rs - 1 - (int)s1.size(); if (budget <= 0) break;
                    vector<Step> s2 = search_any(P, pool2, rec2, tb, min(5, budget));
                    if (s2.empty()) continue;
                    vector<Step> all = s1; for (auto &s : s2) all.push_back(s);
                    vector<Node> nn = apply_end(P, nodes, val, R, all);
                    vector<array<int,4>> np; if (!allocate(P, nn, np)) continue;
                    int L = verify(P, np); if (L < 0 || L >= (int)prog.size()) continue;
                    gain += prog.size() - L; prog = np; any = true;
                }
            }
        }
    }
    return gain;
}

// ---------------- constructive greedy solver ----------------
static int POOLW = 42;
struct Builder {
    const Puzzle &P; vector<Node> nodes; vector<ll> vals; unordered_map<ll,int> byval;
    Builder(const Puzzle &p) : P(p) { for (int k = (int)P.start.size() - 1; k >= 0; k--) byval[P.start[k]] = -1 - k; }
    vector<ll> window() {
        vector<ll> w(P.start.begin(), P.start.end());
        for (int i = (int)vals.size() - 1; i >= 0 && (int)w.size() < POOLW + (int)P.start.size(); i--) w.push_back(vals[i]);
        return w;
    }
    void emit(const vector<Step> &st) {
        for (auto &s : st) { if (byval.count(s.r) && s.r != st.back().r) continue; int a = byval.at(s.x), b = byval.at(s.y); nodes.push_back({s.op, a, b}); vals.push_back(s.r); byval[s.r] = nodes.size() - 1; }
    }
};
// fallback: t = q*A +/- r  (or q*A) with q, r shallow-searchable; recursive on q once
static vector<Step> fallback(Searcher &S, ll t, ll lim, int rec) {
    vector<Step> best; size_t bl = 99;
    for (ll A : S.pool) {
        if (A < 2 || A > t) continue;
        ll q0 = t / A;
        for (ll q : {q0, q0 + 1}) {
            if (q < 1) continue; __int128 qa = (__int128)q * A; if (qa > lim) continue;
            ll r = (ll)((qa > t) ? (qa - t) : (t - qa)); int op = (qa > t) ? 1 : 0;
            vector<Step> sq; bool qin = S.inPool(q);
            if (!qin) { sq = S.search(q, 3); if (sq.empty()) { if (rec <= 0) continue; sq = fallback(S, q, lim, rec - 1); if (sq.empty()) continue; } }
            vector<Step> sr; if (r != 0 && !S.inPool(r)) { sr = S.search(r, 3); if (sr.empty()) continue; }
            size_t L = sq.size() + sr.size() + 1 + (r != 0);
            if (L >= bl) continue;
            vector<Step> out = sq; for (auto &s : sr) out.push_back(s);
            if (r == 0) { if (qa == t) out.push_back({2, q, A, t}); else continue; }
            else { out.push_back({2, q, A, (ll)qa}); out.push_back(op == 0 ? Step{0, (ll)qa, r, t} : Step{1, (ll)qa, r, t}); }
            best = out; bl = L;
        }
    }
    return best;
}
static bool construct(const Puzzle &P, vector<array<int,4>> &out, int maxd, unsigned seed) {
    Builder B(P); mt19937 rng(seed);
    vector<ll> R; { unordered_set<ll> s(P.start.begin(), P.start.end()); for (ll t : P.targets) if (!s.count(t)) R.push_back(t); }
    sort(R.begin(), R.end()); R.erase(unique(R.begin(), R.end()), R.end());
    while (!R.empty()) {
        R.erase(remove_if(R.begin(), R.end(), [&](ll t){ return B.byval.count(t) > 0; }), R.end());
        if (R.empty()) break;
        vector<ll> w = B.window();
        Searcher S; S.build(w, P.lim);
        vector<Step> bestSt; int bi = -1; double bscore = 1e9;
        for (int i = 0; i < (int)R.size(); i++) {
            vector<Step> st = S.search(R[i], 3);
            if (!st.empty()) { double sc = st.size() + (rng() % 1000) * 1e-4; if (sc < bscore) { bscore = sc; bestSt = st; bi = i; } }
        }
        if (bi < 0 || bscore >= 3) {
            S.build_core(w);
            for (int i = 0; i < (int)R.size(); i++) {
                vector<Step> st = S.search(R[i], 3); if (st.empty()) st = S.search_deep(R[i], maxd);
                if (!st.empty()) { double sc = st.size() + (rng() % 1000) * 1e-4; if (sc < bscore) { bscore = sc; bestSt = st; bi = i; } }
            }
        }
        if (bi < 0) {
            for (int i = 0; i < (int)R.size(); i++) {
                vector<Step> st = fallback(S, R[i], P.lim, 1);
                if (!st.empty()) { double sc = st.size() + (rng() % 1000) * 1e-4; if (sc < bscore) { bscore = sc; bestSt = st; bi = i; } }
            }
        }
        if (bi < 0) return false;
        B.emit(bestSt);
    }
    return allocate(P, B.nodes, out);
}

static int JOINT = 0;
int main(int argc, char **argv) {
    // input: lines "id lim k s.. m t.. n (op a b d)*"
    int maxd = argc > 1 ? atoi(argv[1]) : 3; double tl = argc > 2 ? atof(argv[2]) : 30; if (argc > 3) CORE = atoi(argv[3]); if (argc > 4) LATE = atoi(argv[4]); if (argc > 5) HUBS = atoi(argv[5]); if (argc > 6) JOINT = atoi(argv[6]);
    string id; ios::sync_with_stdio(false);
    long tot = 0;
    while (cin >> id) {
        Puzzle P; P.id = id; int k, m, n; cin >> P.lim >> k; P.start.resize(k); for (auto &v : P.start) cin >> v;
        cin >> m; P.targets.resize(m); for (auto &v : P.targets) cin >> v;
        cin >> n; P.prog.resize(n); for (auto &in : P.prog) cin >> in[0] >> in[1] >> in[2] >> in[3];
        int before = verify(P, P.prog);
        if (before < 0) { cerr << id << " input invalid\n"; continue; }
        vector<array<int,4>> prog = P.prog;
        int g;
        if (JOINT == 2) { vector<array<int,4>> np; int bestL = prog.size(); g = 0; auto t0 = chrono::steady_clock::now();
            for (unsigned sd = 1; sd <= 1000; sd++) { if (chrono::duration<double>(chrono::steady_clock::now() - t0).count() > tl) break;
                if (construct(P, np, maxd, sd)) { int L = verify(P, np); cerr << "  seed " << sd << " len " << L << "\n"; if (L > 0 && L < bestL) { bestL = L; prog = np; } } else cerr << "  seed " << sd << " fail\n"; }
            g = (int)P.prog.size() - (int)prog.size(); }
        else g = JOINT ? joint_pass(P, prog, tl) : improve(P, prog, maxd, tl);
        tot += g;
        if (g > 0) {
            cout << id << " " << prog.size(); for (auto &in : prog) cout << " " << in[0] << " " << in[1] << " " << in[2] << " " << in[3]; cout << "\n";
        }
        cerr << id << " " << before << " -> " << prog.size() << " gain " << g << " total " << tot << "\n";
    }
}

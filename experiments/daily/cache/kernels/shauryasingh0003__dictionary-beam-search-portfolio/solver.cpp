// Santa 2026 - The Elf Calculator solver (self-contained).
//
// Method (built on the public top-notebook ideas):
//  * before every target, build a dictionary of every value reachable from the
//    live registers in 0, 1 or 2 instructions (all 48 registers are leaves);
//  * search backward from the target with a beam over "links" that replace the
//    current value v by a strictly smaller residual c (add/sub/mul + quotient-
//    remainder corrections), stopping at any dictionary value;
//  * emit the program while assigning registers (plan-aware LRU eviction);
//  * replay the program, prune dead instructions, enforce all calculator rules.
//
// stdin : one puzzle per line: id limit ns nt s_1..s_ns t_1..t_nt
// stdout: id <TAB> <json program>      (or id <TAB> FAIL)
// argv  : --width N --depth N --alpha F --order N --palette N --qwidth N --qdepth N
#include <bits/stdc++.h>
using namespace std;
using ll = long long;
using i128 = __int128;

static ll LIM = 1;

static inline ll eval_op(char op, ll a, ll b) {
    switch (op) {
        case '+': return a + b;
        case '-': return a - b;
        case '*': return a * b;
        default:  return a / b;
    }
}

struct Params {
    int width = 8;
    int depth = 14;
    double alpha = 1.0 / 6.5;
    int order = 0;      // 0 ascending, 1 descending, 2 cheapest-first
    int palette = 0;    // 0 none, 1 1+powers-of-two, 2 + odd constants
    int qwidth = 4, qdepth = 6;
} P;

// ---------------------------------------------------------------- dictionary
struct Dict {
    struct Entry { ll v; int a = -1, b = -1; char op = 0; int cost = 0; };
    vector<Entry> e;
    int n0 = 0, n1 = 0;                       // boundaries: leaves | 1-step
    vector<uint64_t> keys;                    // 0 = empty (values are >= 1)
    vector<int> vals;
    vector<uint32_t> used;
    uint64_t mask;

    Dict() : keys(1ULL << 22, 0), vals(1ULL << 22, 0), mask((1ULL << 22) - 1) { e.reserve(1 << 21); }

    inline uint64_t slot(ll v) const {
        uint64_t h = (uint64_t)v * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
        uint64_t i = h & mask;
        while (keys[i] && keys[i] != (uint64_t)v) i = (i + 1) & mask;
        return i;
    }
    inline int get(ll v) const {
        if (v <= 0) return -1;
        uint64_t i = slot(v);
        return keys[i] ? vals[i] : -1;
    }
    inline void insert(ll v, int id) {
        uint64_t i = slot(v);
        if (keys[i]) return;                  // keep the first (cheapest) entry
        used.push_back((uint32_t)i);
        keys[i] = (uint64_t)v;
        vals[i] = id;
    }
    void add(ll v, int a, int b, char op, int cost) {
        if (v <= 0 || v > LIM) return;
        insert(v, (int)e.size());
        e.push_back({v, a, b, op, cost});
    }
    void combine(int i, int j, int cost) {
        ll a = e[i].v, b = e[j].v;
        if (a <= LIM - b) add(a + b, i, j, '+', cost);
        if (a > b) add(a - b, i, j, '-', cost);
        else if (b > a) add(b - a, j, i, '-', cost);
        if (a <= LIM / b) add(a * b, i, j, '*', cost);
        if (a > b && a % b == 0) add(a / b, i, j, '/', cost);
        else if (b > a && b % a == 0) add(b / a, j, i, '/', cost);
    }
    // NOTE: entries for values already present are still pushed so that every
    // pushed entry has a valid construction tree; duplicates lose index lookups.
    void build(const vector<ll>& leaves) {
        for (uint32_t u : used) keys[u] = 0;
        used.clear();
        e.clear();
        for (ll v : leaves) add(v, -1, -1, 0, 0);
        n0 = (int)e.size();
        for (int i = 0; i < n0; i++)
            for (int j = 0; j <= i; j++)
                combine(i, j, 1);
        n1 = (int)e.size();
        for (int i = n0; i < n1; i++)
            for (int j = 0; j < n0; j++)
                combine(i, j, 2);
    }
};

// ------------------------------------------------------------------- search
enum LinkKind { LADD = 0, LRSUB = 1, LMUL = 2, LMULADD = 3, LMULSUB = 4 };
struct Link { int kind; int x = -1, y = -1; };     // x, y = atom dict entry ids

struct State { ll v; int cost = 0, parent = -1, idx = -1; Link link; };

struct Search {
    const Dict& d;
    int width, depth, best;
    vector<State> hist;
    vector<State> cur, nxt;
    unordered_map<ll, int> visited;
    int bestTermState = -1;                        // hist index of terminal state

    explicit Search(const Dict& dd) : d(dd) {}

    void reset(int w, int dep) {
        width = w; depth = dep; best = INT_MAX;
        hist.clear(); cur.clear(); nxt.clear(); visited.clear();
        bestTermState = -1;
    }
    inline int app(int kind) const { return (kind >= LMULADD) ? 2 : 1; }
    inline double rank_of(const State& s) const {
        return s.cost + P.alpha * log2((double)s.v);
    }

    void offer(int p, ll c, int kind, int x, int y) {
        if (c <= 0 || c > LIM) return;
        int cost = hist[p].cost + app(kind) + d.e[x].cost + (y >= 0 ? d.e[y].cost : 0);
        if (cost >= best) return;
        int tid = d.get(c);
        if (tid >= 0) {                            // residual already constructible
            int total = cost + d.e[tid].cost;
            if (total < best) {
                best = total;
                State s{c, cost, p, (int)hist.size(), {kind, x, y}};
                hist.push_back(s);
                bestTermState = s.idx;
            }
            return;
        }
        if (c >= hist[p].v) return;                // residual must strictly shrink
        auto prev = visited.find(c);
        if (prev != visited.end() && prev->second <= cost) return;
        visited[c] = cost;
        State s{c, cost, p, (int)hist.size(), {kind, x, y}};
        hist.push_back(s);
        double rk = rank_of(s);
        int pos = (int)nxt.size();
        while (pos > 0 && rank_of(nxt[pos - 1]) > rk) pos--;
        nxt.insert(nxt.begin() + pos, s);
        if ((int)nxt.size() > width) nxt.pop_back();
    }

    void expand(int p) {
        ll v = hist[p].v;
        const vector<Dict::Entry>& E = d.e;
        for (int i = 0; i < d.n1; i++) {
            ll X = E[i].v;
            if (X < v) offer(p, v - X, LADD, i, -1);            // v = c + X
            if (X > v) offer(p, X - v, LRSUB, i, -1);           // v = X - c
            if (X > 1 && v % X == 0) offer(p, v / X, LMUL, i, -1);  // v = c * X
            if (X > 1 && X < v) {                               // quotient/remainder
                ll q = v / X, r = v % X;
                if (r > 0) {
                    int rid = d.get(r);
                    if (rid >= 0) offer(p, q, LMULADD, i, rid);     // v = q*X + r
                    if ((i128)(q + 1) * X <= (i128)LIM) {
                        int sid = d.get(X - r);
                        if (sid >= 0) offer(p, q + 1, LMULSUB, i, sid); // v=(q+1)*X-(X-r)
                    }
                }
            }
        }
    }

    void run(ll t, int w, int dep) {
        reset(w, dep);
        if (d.get(t) >= 0) {                       // target is constructible directly
            best = d.e[d.get(t)].cost;
            bestTermState = -1;
            return;
        }
        State s0{t, 0, -1, 0, {0, -1, -1}};
        hist.push_back(s0);
        cur.push_back(s0);
        cur[0].idx = 0;
        for (int lvl = 0; lvl < depth && !cur.empty(); lvl++) {
            nxt.clear();
            int minNext = INT_MAX;
            for (const State& s : cur) minNext = min(minNext, s.cost);
            if (minNext + 1 >= best) break;        // no cheaper completion possible
            for (const State& s : cur) expand(s.idx);
            cur.swap(nxt);
        }
    }
};

// --------------------------------------------------------------------- plan
struct Plan {
    unordered_set<ll> have;
    vector<array<ll, 3>> ops;                      // op, a, b (values)
    ll add(char op, ll a, ll b) {
        ll v = eval_op(op, a, b);
        ops.push_back({op, a, b});
        have.insert(v);
        return v;
    }
    ll need(ll v, const Dict& d) {
        if (have.count(v)) return v;
        int k = d.get(v);
        if (k < 0 || d.e[k].a < 0) throw runtime_error("value missing from dictionary");
        const Dict::Entry& x = d.e[k];
        ll a = need(d.e[x.a].v, d);
        ll b = need(d.e[x.b].v, d);
        return add(x.op, a, b);
    }
};

static ll apply_link(const Link& L, ll c, const Dict& d, Plan& pl) {
    ll X = pl.need(d.e[L.x].v, d);
    switch (L.kind) {
        case LADD:  return pl.add('+', c, X);
        case LRSUB: return pl.add('-', X, c);
        case LMUL:  return pl.add('*', c, X);
        case LMULADD: { ll m = pl.add('*', c, X); ll Y = pl.need(d.e[L.y].v, d); return pl.add('+', m, Y); }
        case LMULSUB: { ll m = pl.add('*', c, X); ll Y = pl.need(d.e[L.y].v, d); return pl.add('-', m, Y); }
    }
    throw runtime_error("bad link");
}

// Fallback: binary doubling from 1 = seed/seed. Needs at most 2 live values.
static void binary_plan(ll v, ll seed0, Plan& pl) {
    ll one = pl.have.count(1) ? 1 : pl.add('/', seed0, seed0);
    ll cur = one;
    int top = 63 - __builtin_clzll((uint64_t)v);
    for (int b = top - 1; b >= 0; b--) {
        cur = pl.add('+', cur, cur);
        if ((v >> b) & 1) cur = pl.add('+', cur, one);
    }
}

// ------------------------------------------------------------------ machine
struct Insn { char op; int i, j, d; };

struct Machine {
    array<ll, 48> bank{};
    array<long, 48> stamp{};
    array<char, 48> is_start{};
    long clock = 0;
    vector<Insn> prog;
    unordered_set<ll> covered;

    explicit Machine(const vector<ll>& starts) {
        for (size_t i = 0; i < starts.size() && i < 48; i++) {
            bank[i] = starts[i];
            is_start[i] = 1;
        }
        covered.insert(starts.begin(), starts.end());
    }
    vector<ll> values() const {
        vector<ll> out;
        for (ll v : bank) if (v > 0) out.push_back(v);
        return out;
    }
    int find(ll v) const {
        if (v <= 0) return -1;
        for (int k = 0; k < 48; k++) if (bank[k] == v) return k;
        return -1;
    }
    void execute(const Plan& pl) {
        unordered_map<ll, int> rem;                // remaining reads of plan values
        for (const auto& o : pl.ops) { rem[o[1]]++; rem[o[2]]++; }
        for (const auto& o : pl.ops) {
            int ra = find(o[1]), rb = find(o[2]);
            if (ra < 0 || rb < 0) throw runtime_error("plan operand evicted");
            auto ia = rem.find(o[1]); if (ia != rem.end()) ia->second--;
            auto ib = rem.find(o[2]); if (ib != rem.end()) ib->second--;
            stamp[ra] = stamp[rb] = ++clock;
            ll v = eval_op((char)o[0], o[1], o[2]);
            int rd = pick_destination(rem, is_start);
            bank[rd] = v;
            stamp[rd] = ++clock;
            prog.push_back({(char)o[0], ra, rb, rd});
            covered.insert(v);
        }
    }
    int pick_destination(const unordered_map<ll, int>& rem, const array<char, 48>& start_flag) {
        for (int k = 0; k < 48; k++) if (bank[k] == 0) return k;
        int rd = -1;
        long oldest = LONG_MAX;
        // first pass: keep starting registers as a last resort
        for (int pass = 0; pass < 2 && rd < 0; pass++) {
            oldest = LONG_MAX;
            for (int k = 0; k < 48; k++) {
                if (pass == 0 && start_flag[k]) continue;
                auto it = rem.find(bank[k]);
                if (it != rem.end() && it->second > 0) continue;
                if (stamp[k] < oldest) { oldest = stamp[k]; rd = k; }
            }
        }
        if (rd < 0) throw runtime_error("no free register");
        return rd;
    }
};

// ------------------------------------------------------- replay and pruning
static vector<Insn> replay_and_prune(const vector<ll>& starts, const vector<ll>& targets,
                                     const vector<Insn>& prog) {
    unordered_set<ll> tset(targets.begin(), targets.end());
    array<ll, 48> reg{};
    for (size_t i = 0; i < starts.size() && i < 48; i++) reg[i] = starts[i];
    unordered_set<ll> covered(starts.begin(), starts.end());
    array<int, 48> writer; writer.fill(-1);
    vector<array<int, 2>> deps(prog.size());
    vector<char> keep(prog.size(), 0);
    for (size_t k = 0; k < prog.size(); k++) {
        char op = prog[k].op;
        int i = prog[k].i, j = prog[k].j, dst = prog[k].d;
        ll a = reg[i], b = reg[j];
        if (a <= 0 || b <= 0) throw runtime_error("undefined source");
        ll v = eval_op(op, a, b);
        if (v <= 0 || v > LIM) throw runtime_error("value out of range");
        if (op == '-' && a <= b) throw runtime_error("bad subtraction");
        if (op == '/' && (b <= 0 || a % b != 0)) throw runtime_error("inexact division");
        deps[k] = {writer[i], writer[j]};
        reg[dst] = v;
        writer[dst] = (int)k;
        if (tset.count(v) && !covered.count(v)) { covered.insert(v); keep[k] = 1; }
    }
    for (ll t : targets) if (!covered.count(t)) throw runtime_error("target not covered");
    for (int k = (int)prog.size() - 1; k >= 0; k--)
        if (keep[k])
            for (int p : deps[k])
                if (p >= 0) keep[p] = 1;
    vector<Insn> out;
    for (size_t k = 0; k < prog.size(); k++)
        if (keep[k]) out.push_back(prog[k]);
    return out;
}

// ------------------------------------------------------------------ palette
// Palette constants are built once and stay in registers. Cap the count so the
// bank keeps room for target plans (48 registers total).
static vector<ll> palette_values(int kind) {
    vector<ll> out;
    if (kind == 0) return out;
    out.push_back(1);
    for (int k = 1; k <= 28; k++) {
        ll p = 1LL << k;
        if (p > LIM) break;
        out.push_back(p);
    }
    if (kind == 2)
        for (ll i : {3, 5, 7, 9, 11, 13, 15, 17, 19})
            if (i <= LIM) out.push_back(i);
    sort(out.begin(), out.end());
    out.erase(unique(out.begin(), out.end()), out.end());
    return out;
}

// ------------------------------------------------------------------- solve
static vector<Insn> solve_once(const vector<ll>& starts, const vector<ll>& targets) {
    Dict dict;
    Search search(dict);
    Machine m(starts);

    vector<ll> order = targets;
    sort(order.begin(), order.end());
    if (P.order == 1) reverse(order.begin(), order.end());

    vector<ll> queue = palette_values(P.palette);
    vector<ll> remaining;
    if (P.order == 2) remaining = order;
    else queue.insert(queue.end(), order.begin(), order.end());

    size_t qi = 0;
    bool dict_fresh = false;                   // dict built from current registers?
    while (true) {
        ll t;
        if (qi < queue.size()) {
            t = queue[qi++];
        } else if (P.order == 2) {
            remaining.erase(remove_if(remaining.begin(), remaining.end(),
                            [&](ll x) { return m.covered.count(x) > 0; }),
                            remaining.end());
            if (remaining.empty()) break;
            dict.build(m.values());
            dict_fresh = true;
            int bestc = INT_MAX;
            t = remaining[0];
            for (ll x : remaining) {
                search.run(x, P.qwidth, P.qdepth);
                if (search.best < bestc) { bestc = search.best; t = x; }
            }
        } else break;

        if (m.covered.count(t) || m.find(t) >= 0) continue;
        vector<ll> leaves = m.values();
        if (!dict_fresh) { dict.build(leaves); dict_fresh = false; }
        search.run(t, P.width, P.depth);
        Plan pl;
        pl.have.insert(leaves.begin(), leaves.end());
        bool ok = false;
        try {
            ll cur;
            if (search.bestTermState < 0) {
                cur = pl.need(t, dict);            // target itself is a dict entry
            } else {
                cur = pl.need(search.hist[search.bestTermState].v, dict);
                int s = search.bestTermState;
                while (s > 0) {
                    cur = apply_link(search.hist[s].link, cur, dict, pl);
                    s = search.hist[s].parent;
                }
            }
            if (cur != t) throw runtime_error("target mismatch");
            ok = true;
        } catch (...) { ok = false; }
        if (!ok) {
            Plan pl2;
            pl2.have.insert(leaves.begin(), leaves.end());
            binary_plan(t, leaves[0], pl2);   // seed must be a LIVE register value
            pl = move(pl2);
        }
        m.execute(pl);
        dict_fresh = false;                        // registers changed
    }

    vector<Insn> pruned = replay_and_prune(starts, targets, m.prog);
    if ((int)pruned.size() > 4096) throw runtime_error("program too long");
    return pruned;
}

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        string k = argv[i], v = argv[i + 1];
        if (k == "--width") P.width = atoi(v.c_str());
        else if (k == "--depth") P.depth = atoi(v.c_str());
        else if (k == "--alpha") P.alpha = atof(v.c_str());
        else if (k == "--order") P.order = atoi(v.c_str());
        else if (k == "--palette") P.palette = atoi(v.c_str());
        else if (k == "--qwidth") P.qwidth = atoi(v.c_str());
        else if (k == "--qdepth") P.qdepth = atoi(v.c_str());
    }
    ios::sync_with_stdio(false);
    string line;
    while (getline(cin, line)) {
        if (line.empty()) continue;
        istringstream in(line);
        string id; ll limit; int ns, nt;
        in >> id >> limit >> ns >> nt;
        LIM = limit;
        vector<ll> starts(ns), targets(nt);
        for (auto& x : starts) in >> x;
        for (auto& x : targets) in >> x;
        sort(targets.begin(), targets.end());
        targets.erase(unique(targets.begin(), targets.end()), targets.end());
        try {
            vector<Insn> prog = solve_once(starts, targets);
            printf("%s\t[", id.c_str());
            for (size_t k = 0; k < prog.size(); k++) {
                if (k) printf(",");
                printf("[\"%c\",%d,%d,%d]", prog[k].op, prog[k].i, prog[k].j, prog[k].d);
            }
            printf("]\n");
            fflush(stdout);
        } catch (const exception& ex) {
            fprintf(stderr, "%s: error: %s\n", id.c_str(), ex.what());
            printf("%s\tFAIL\n", id.c_str());
            fflush(stdout);
        }
    }
    return 0;
}

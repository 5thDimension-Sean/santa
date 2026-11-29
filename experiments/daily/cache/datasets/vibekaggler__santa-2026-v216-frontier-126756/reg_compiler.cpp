// Santa 2026: 48-Register DAG Scheduler & Cost-Minimal Selective Rematerialization Compiler.
// Build shared lib:
//   g++ -O3 -march=native -std=c++17 -fopenmp -shared -fPIC src/reg_compiler.cpp -o build/libreg_compiler.so
// Build standalone CLI:
//   g++ -O3 -march=native -std=c++17 -fopenmp -DREG_COMPILER_CLI src/reg_compiler.cpp -o build/reg_compiler

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace regc {

using i128 = __int128;
using u128 = unsigned __int128;

struct I128Hash {
    inline size_t operator()(i128 v) const noexcept {
        u128 uv = static_cast<u128>(v);
        uint64_t lo = static_cast<uint64_t>(uv);
        uint64_t hi = static_cast<uint64_t>(uv >> 64);
        uint64_t h = lo ^ (hi * 0x9e3779b97f4a7c15ULL);
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

constexpr int kMaxTotalNodes = 1024;
constexpr int kMaxBits = 1024;
constexpr int kMaxWords = kMaxBits / 64;  // 16

// -----------------------------------------------------------------------------
// Fast fixed-width BitSet<W> for W * 64 computed nodes
// -----------------------------------------------------------------------------
template <int W>
struct BitSet {
    uint64_t w[W];

    inline void clear() {
        for (int i = 0; i < W; ++i) w[i] = 0ULL;
    }
    inline void set(int idx) { w[idx >> 6] |= (1ULL << (idx & 63)); }
    inline void reset(int idx) { w[idx >> 6] &= ~(1ULL << (idx & 63)); }
    inline bool test(int idx) const { return (w[idx >> 6] >> (idx & 63)) & 1ULL; }

    inline void or_with(const BitSet<W>& o) {
        for (int i = 0; i < W; ++i) w[i] |= o.w[i];
    }
    inline void and_not_with(const BitSet<W>& o) {
        for (int i = 0; i < W; ++i) w[i] &= ~o.w[i];
    }
    inline int popcount() const {
        int s = 0;
        for (int i = 0; i < W; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
    inline int popcount_and_not(const BitSet<W>& o) const {
        int s = 0;
        for (int i = 0; i < W; ++i) s += __builtin_popcountll(w[i] & ~o.w[i]);
        return s;
    }
    inline bool operator==(const BitSet<W>& o) const {
        for (int i = 0; i < W; ++i)
            if (w[i] != o.w[i]) return false;
        return true;
    }
    inline uint64_t hash64() const {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < W; ++i) {
            uint64_t x = w[i] + 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x ^= (x >> 31);
            h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

struct DynBitSet {
    uint64_t w[kMaxWords];
    int nw = 0;

    DynBitSet() { std::memset(w, 0, sizeof(w)); }
    explicit DynBitSet(int nbits) : nw((nbits + 63) >> 6) {
        for (int i = 0; i < nw; ++i) w[i] = 0ULL;
    }
    inline void clear() {
        for (int i = 0; i < nw; ++i) w[i] = 0ULL;
    }
    inline void set(int idx) { w[idx >> 6] |= (1ULL << (idx & 63)); }
    inline void reset(int idx) { w[idx >> 6] &= ~(1ULL << (idx & 63)); }
    inline bool test(int idx) const { return (w[idx >> 6] >> (idx & 63)) & 1ULL; }
    inline void or_with(const DynBitSet& o) {
        for (int i = 0; i < nw; ++i) w[i] |= o.w[i];
    }
    inline int popcount() const {
        int s = 0;
        for (int i = 0; i < nw; ++i) s += __builtin_popcountll(w[i]);
        return s;
    }
    inline int popcount_and_not(const DynBitSet& o) const {
        int s = 0;
        for (int i = 0; i < nw; ++i) s += __builtin_popcountll(w[i] & ~o.w[i]);
        return s;
    }
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed = 0x123456789abcdef0ULL) : state(seed) {}
    inline uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline uint32_t next_u32() { return static_cast<uint32_t>(next()); }
    inline double next_double() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

inline bool eval_op_checked(char op, i128 a, i128 b, i128 limit, i128& out) {
    if (a <= 0 || b <= 0) return false;
    if (op == '+') {
        if (a > limit - b) return false;
        out = a + b;
        return out > 0 && out <= limit;
    } else if (op == '-') {
        if (a <= b) return false;
        out = a - b;
        return out > 0 && out <= limit;
    } else if (op == '*') {
        if (a > limit / b) return false;
        out = a * b;
        return out > 0 && out <= limit;
    } else if (op == '/') {
        if (a % b != 0) return false;
        out = a / b;
        return out > 0 && out <= limit;
    }
    return false;
}

struct Instruction {
    char op;
    int i, j, d;
};

// -----------------------------------------------------------------------------
// Computation DAG (supports duplicate values for rematerialization!)
// Nodes 0 .. num_roots-1 are starting_values slots.
// Nodes num_roots .. num_roots + N - 1 are computed instructions.
// -----------------------------------------------------------------------------
struct CompDAG {
    int num_roots = 0;
    int N = 0;               // number of computed nodes
    int M = 0;               // num_roots + N
    int max_regs = 48;
    i128 value_limit = 0;

    std::vector<i128> targets;          // sorted unique required targets
    std::vector<i128> val;              // size M
    std::vector<char> op;               // size M (0 for roots)
    std::vector<int> left;              // size M (-1 for roots)
    std::vector<int> right;             // size M (-1 for roots)
    std::vector<int> orig_pos;          // size N (preferred order index, or 0..N-1)

    // Derived graph structures
    std::vector<std::vector<int>> users;  // size M: distinct consumer node IDs (>= num_roots)
    std::vector<int> outdeg;              // size M: users[u].size()
    std::vector<int> indeg_comp;          // size N: number of distinct computed parents
    std::vector<int> topo_order;          // size N: valid topological order of computed node IDs
    std::vector<DynBitSet> anc;           // size N: computed ancestors (including self), bit idx = u - num_roots
    std::vector<DynBitSet> desc;          // size N: computed descendants (including self), bit idx = u - num_roots
    int initial_live = 0;                 // count of roots with outdeg > 0

    bool build_derived() {
        M = num_roots + N;
        if (M > kMaxTotalNodes) return false;
        users.assign(M, {});
        outdeg.assign(M, 0);
        indeg_comp.assign(N, 0);

        for (int i = 0; i < N; ++i) {
            int u = num_roots + i;
            int a = left[u];
            int b = right[u];
            if (a < 0 || a >= M || b < 0 || b >= M) return false;
            users[a].push_back(u);
            if (b != a) users[b].push_back(u);
            int ic = 0;
            if (a >= num_roots) ++ic;
            if (b != a && b >= num_roots) ++ic;
            indeg_comp[i] = ic;
        }
        for (int u = 0; u < M; ++u) {
            outdeg[u] = static_cast<int>(users[u].size());
        }
        initial_live = 0;
        for (int r = 0; r < num_roots; ++r) {
            if (outdeg[r] > 0) ++initial_live;
        }

        // Kahn's algorithm for acyclicity & canonical topo_order
        std::vector<int> rem_in = indeg_comp;
        std::queue<int> q;
        for (int i = 0; i < N; ++i) {
            if (rem_in[i] == 0) q.push(num_roots + i);
        }
        topo_order.clear();
        topo_order.reserve(N);
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            topo_order.push_back(u);
            for (int c : users[u]) {
                int ci = c - num_roots;
                if (--rem_in[ci] == 0) q.push(c);
            }
        }
        if (static_cast<int>(topo_order.size()) != N) return false;  // cycle!

        // Transitive ancestors & descendants bitsets over computed nodes 0..N-1
        anc.assign(N, DynBitSet(N));
        for (int u : topo_order) {
            int ui = u - num_roots;
            anc[ui].set(ui);
            int a = left[u], b = right[u];
            if (a >= num_roots) anc[ui].or_with(anc[a - num_roots]);
            if (b >= num_roots && b != a) anc[ui].or_with(anc[b - num_roots]);
        }
        desc.assign(N, DynBitSet(N));
        for (int k = N - 1; k >= 0; --k) {
            int u = topo_order[k];
            int ui = u - num_roots;
            desc[ui].set(ui);
            for (int c : users[u]) {
                desc[ui].or_with(desc[c - num_roots]);
            }
        }
        if (static_cast<int>(orig_pos.size()) != N) {
            orig_pos.resize(N);
            for (int i = 0; i < N; ++i) orig_pos[i] = i;
        }
        return true;
    }

    // Dead code elimination preserving all target values
    CompDAG dce() const {
        std::vector<uint8_t> keep(M, 0);
        for (int r = 0; r < num_roots; ++r) keep[r] = 1;

        std::unordered_set<i128, I128Hash> root_vals;
        for (int r = 0; r < num_roots; ++r) root_vals.insert(val[r]);

        // Map each needed target value to candidate computed node IDs
        std::unordered_map<i128, std::vector<int>, I128Hash> t_prods;
        for (i128 t : targets) {
            if (!root_vals.count(t)) t_prods[t] = {};
        }
        for (int i = 0; i < N; ++i) {
            int u = num_roots + i;
            auto it = t_prods.find(val[u]);
            if (it != t_prods.end()) it->second.push_back(u);
        }

        auto mark_anc = [&](int root_u) {
            std::vector<int> st = {root_u};
            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                if (keep[u]) continue;
                keep[u] = 1;
                if (u >= num_roots) {
                    if (!keep[left[u]]) st.push_back(left[u]);
                    if (!keep[right[u]]) st.push_back(right[u]);
                }
            }
        };

        // First mark uniquely-produced targets
        std::vector<i128> multi_t;
        for (const auto& kv : t_prods) {
            if (kv.second.size() == 1) {
                mark_anc(kv.second[0]);
            } else if (kv.second.size() > 1) {
                multi_t.push_back(kv.first);
            }
        }
        // For multi-produced targets, skip if already kept, else keep min marginal cost
        for (i128 t : multi_t) {
            const auto& prods = t_prods[t];
            bool covered = false;
            for (int u : prods) {
                if (keep[u]) { covered = true; break; }
            }
            if (covered) continue;
            int best_u = prods[0];
            int best_cost = INT32_MAX;
            for (int u : prods) {
                int ui = u - num_roots;
                int c = 0;
                for (int j = 0; j < N; ++j) {
                    if (anc[ui].test(j) && !keep[num_roots + j]) ++c;
                }
                if (c < best_cost) { best_cost = c; best_u = u; }
            }
            mark_anc(best_u);
        }

        CompDAG out;
        out.num_roots = num_roots;
        out.max_regs = max_regs;
        out.value_limit = value_limit;
        out.targets = targets;

        std::vector<int> remap(M, -1);
        for (int r = 0; r < num_roots; ++r) {
            remap[r] = r;
            out.val.push_back(val[r]);
            out.op.push_back(0);
            out.left.push_back(-1);
            out.right.push_back(-1);
        }
        for (int i = 0; i < N; ++i) {
            int u = num_roots + i;
            if (!keep[u]) continue;
            remap[u] = out.num_roots + out.N;
            out.N++;
            out.val.push_back(val[u]);
            out.op.push_back(op[u]);
            out.left.push_back(left[u]);
            out.right.push_back(right[u]);
            out.orig_pos.push_back(orig_pos[i]);
        }
        for (int i = 0; i < out.N; ++i) {
            int u = out.num_roots + i;
            out.left[u] = remap[out.left[u]];
            out.right[u] = remap[out.right[u]];
        }
        out.build_derived();
        return out;
    }
};

struct ScheduleMetrics {
    int peak = 0;
    int steps_at_peak = 0;
    int64_t sum_live = 0;
    bool valid = false;
};

// Exact evaluation of a topological schedule (node IDs in [num_roots, M-1])
ScheduleMetrics eval_schedule(const CompDAG& g, const std::vector<int>& order,
                              std::vector<int>* step_req_out = nullptr,
                              std::vector<int>* live_before_out = nullptr) {
    ScheduleMetrics m;
    if (static_cast<int>(order.size()) != g.N) return m;
    std::vector<int> rem = g.outdeg;
    std::vector<uint8_t> done(g.M, 0);
    for (int r = 0; r < g.num_roots; ++r) done[r] = 1;

    int live = g.initial_live;
    int peak = live;
    int64_t sum_live = 0;

    if (step_req_out) step_req_out->resize(g.N);
    if (live_before_out) live_before_out->resize(g.N);

    std::vector<int> reqs(g.N);
    for (int t = 0; t < g.N; ++t) {
        int u = order[t];
        if (u < g.num_roots || u >= g.M || done[u]) return m;
        int a = g.left[u], b = g.right[u];
        if (!done[a] || !done[b]) return m;
        int live_before = live;
        if (live_before_out) (*live_before_out)[t] = live_before;
        if (--rem[a] == 0) --live;
        if (b != a && --rem[b] == 0) --live;
        int req = std::max(live_before, live + 1);
        reqs[t] = req;
        if (step_req_out) (*step_req_out)[t] = req;
        if (req > peak) peak = req;
        sum_live += req;
        if (g.outdeg[u] > 0) ++live;
        done[u] = 1;
    }
    int at_peak = 0;
    for (int r : reqs) if (r == peak) ++at_peak;
    m.peak = peak;
    m.steps_at_peak = at_peak;
    m.sum_live = sum_live;
    m.valid = true;
    return m;
}

// Exact linear-scan register allocation + full __int128 arithmetic verification
bool pack_and_verify(const CompDAG& g, const std::vector<int>& order,
                     int max_regs, std::vector<Instruction>& out_prog,
                     int& out_peak) {
    out_prog.clear();
    out_peak = 0;
    if (static_cast<int>(order.size()) != g.N) return false;
    if (g.num_roots > max_regs) return false;

    std::vector<int> last_use(g.M, -1);
    for (int t = 0; t < g.N; ++t) {
        int u = order[t];
        last_use[g.left[u]] = t;
        last_use[g.right[u]] = t;
    }

    std::vector<int> reg_of(g.M, -1);
    std::vector<int> free_slots;
    free_slots.reserve(max_regs);
    std::vector<uint8_t> slot_used(max_regs, 0);

    int live_cnt = 0;
    for (int r = 0; r < g.num_roots; ++r) {
        if (last_use[r] >= 0) {
            reg_of[r] = r;
            slot_used[r] = 1;
            ++live_cnt;
        }
    }
    for (int s = max_regs - 1; s >= 0; --s) {
        if (!slot_used[s]) free_slots.push_back(s);
    }

    // Also maintain physical machine state for exact verification
    std::vector<i128> regs(max_regs, 0);
    std::vector<uint8_t> defined(max_regs, 0);
    for (int r = 0; r < g.num_roots; ++r) {
        regs[r] = g.val[r];
        defined[r] = 1;
    }

    int peak = live_cnt;
    out_prog.reserve(g.N);
    for (int t = 0; t < g.N; ++t) {
        int u = order[t];
        int a = g.left[u], b = g.right[u];
        int ra = reg_of[a], rb = reg_of[b];
        if (ra < 0 || rb < 0 || !defined[ra] || !defined[rb]) return false;
        int live_before = live_cnt;

        if (last_use[a] == t) {
            reg_of[a] = -1;
            free_slots.push_back(ra);
            --live_cnt;
        }
        if (b != a && last_use[b] == t) {
            reg_of[b] = -1;
            free_slots.push_back(rb);
            --live_cnt;
        }
        int step_req = std::max(live_before, live_cnt + 1);
        if (step_req > peak) peak = step_req;
        if (free_slots.empty()) return false;

        int dst = free_slots.back();
        free_slots.pop_back();

        i128 res_val = 0;
        if (!eval_op_checked(g.op[u], regs[ra], regs[rb], g.value_limit, res_val)) {
            return false;
        }
        if (res_val != g.val[u]) return false;

        regs[dst] = res_val;
        defined[dst] = 1;
        out_prog.push_back({g.op[u], ra, rb, dst});

        if (last_use[u] >= 0) {
            reg_of[u] = dst;
            ++live_cnt;
        } else {
            free_slots.push_back(dst);
        }
    }

    // Verify all targets were produced
    std::unordered_set<i128, I128Hash> produced;
    produced.reserve(g.M * 2 + 16);
    for (int r = 0; r < g.num_roots; ++r) produced.insert(g.val[r]);
    for (int u : order) produced.insert(g.val[u]);
    for (i128 t : g.targets) {
        if (!produced.count(t)) return false;
    }
    out_peak = peak;
    return true;
}

// -----------------------------------------------------------------------------
// Stage 1: Ultra-Fast Heuristics (< 1ms)
// Includes:
//   - Exact Monotone Free-Slide Closure (provably optimal-preserving!)
//   - Intel 2303.06855 Alg. 2 & Alg. 3 (Bottom-up SU + RP-red + Clustering)
//   - Top-down Bitset Kill-Closure Clustering
//   - 1-Step Lookahead Closure Delta
//   - Low-Pressure & Critical-Path & Multi-Start Randomized policies
// -----------------------------------------------------------------------------
struct Stage1Result {
    std::vector<int> best_order;
    ScheduleMetrics best_metrics;
};

static inline bool is_better_metrics(const ScheduleMetrics& a, const ScheduleMetrics& b) {
    if (!a.valid) return false;
    if (!b.valid) return true;
    if (a.peak != b.peak) return a.peak < b.peak;
    if (a.steps_at_peak != b.steps_at_peak) return a.steps_at_peak < b.steps_at_peak;
    return a.sum_live < b.sum_live;
}

// Compute generalized Sethi-Ullman (Ershov) number bottom-up (from roots to sinks)
static std::vector<double> compute_su_numbers(const CompDAG& g, bool div_by_uses) {
    std::vector<double> su(g.M, 1.0);
    for (int u : g.topo_order) {
        int a = g.left[u], b = g.right[u];
        double va = su[a];
        double vb = su[b];
        double res;
        if (a == b) {
            res = va;
        } else if (std::abs(va - vb) < 1e-9) {
            res = va + 1.0;
        } else {
            res = std::max(va, vb);
        }
        if (div_by_uses && g.outdeg[u] > 1) {
            res /= static_cast<double>(g.outdeg[u]);
        }
        su[u] = res;
    }
    return su;
}

// Intel 2303.06855 Alg. 2 & Alg. 3: Bottom-up list scheduling with RP-reduction & Clustering
static std::vector<int> run_intel_bottom_up(const CompDAG& g, bool use_clustering,
                                            bool div_by_uses, int max_cluster_fanout,
                                            bool reverse_tie, uint64_t rng_seed) {
    const int N = g.N;
    const int M = g.M;
    if (N == 0) return {};

    std::vector<double> su = compute_su_numbers(g, div_by_uses);
    SplitMix64 rng(rng_seed);
    std::vector<double> jitter(M, 0.0);
    if (rng_seed != 0) {
        for (int i = 0; i < M; ++i) jitter[i] = (rng.next_double() - 0.5) * 1.5;
    }

    // Track unscheduled successor count for bottom-up readiness
    std::vector<int> rem_succ = g.outdeg;
    std::vector<uint8_t> sched(M, 0);
    std::vector<uint8_t> in_q(M, 0);
    std::vector<int> live_ts(M, -1);  // >= 0 means operand already live in bottom-up scan

    std::vector<int> ready_q;
    ready_q.reserve(N);
    for (int i = 0; i < N; ++i) {
        int u = g.num_roots + i;
        if (rem_succ[u] == 0) {
            ready_q.push_back(u);
            in_q[u] = 1;
        }
    }

    auto su_key = [&](int u) -> double {
        double k = (su[u] - 1.0) + jitter[u];
        int tie = reverse_tie ? -g.orig_pos[u - g.num_roots] : g.orig_pos[u - g.num_roots];
        return k * 1000.0 + tie * 1e-4;
    };

    std::vector<int> schedule(N, -1);
    int t = N - 1;
    std::vector<int> work;
    work.reserve(N);

    auto emit_from_work = [&]() {
        while (!work.empty()) {
            // Pick best RP-reducing node from worklist
            int best_idx = 0;
            int best_gain = -100;
            for (int idx = 0; idx < static_cast<int>(work.size()); ++idx) {
                int u = work[idx];
                int a = g.left[u], b = g.right[u];
                int d = (live_ts[u] >= 0 ? 1 : 0) - (live_ts[a] < 0 ? 1 : 0) -
                        ((b != a && live_ts[b] < 0) ? 1 : 0);
                if (d > best_gain) {
                    best_gain = d;
                    best_idx = idx;
                }
            }
            int u = work[best_idx];
            work[best_idx] = work.back();
            work.pop_back();
            if (sched[u]) continue;
            sched[u] = 1;
            in_q[u] = 0;
            schedule[t] = u;

            int a = g.left[u], b = g.right[u];
            if (live_ts[a] < 0) live_ts[a] = t;
            if (live_ts[b] < 0) live_ts[b] = t;

            int parents[2] = {a, b};
            int np = (a == b) ? 1 : 2;
            for (int pi = 0; pi < np; ++pi) {
                int p = parents[pi];
                if (p < g.num_roots) continue;
                if (--rem_succ[p] == 0) {
                    int pa = g.left[p], pb = g.right[p];
                    int d = (live_ts[p] >= 0 ? 1 : 0) - (live_ts[pa] < 0 ? 1 : 0) -
                            ((pb != pa && live_ts[pb] < 0) ? 1 : 0);
                    if (d >= 0) {
                        work.push_back(p);
                    } else {
                        ready_q.push_back(p);
                        in_q[p] = 1;
                    }
                }
            }
            --t;
        }
    };

    auto remove_from_q = [&](int target) {
        in_q[target] = 0;
        for (size_t i = 0; i < ready_q.size(); ++i) {
            if (ready_q[i] == target) {
                ready_q[i] = ready_q.back();
                ready_q.pop_back();
                return;
            }
        }
    };

    std::vector<uint8_t> in_cluster(M, 0);
    std::vector<int> cluster;
    cluster.reserve(64);

    while (t >= 0) {
        // Clean stale entries in ready_q
        ready_q.erase(
            std::remove_if(ready_q.begin(), ready_q.end(),
                           [&](int u) { return sched[u] != 0; }),
            ready_q.end());
        if (ready_q.empty()) break;

        // First check if ANY ready node now has d >= 0 (live_ts changed!)
        int rp_free = -1;
        int best_d = -1;
        for (int u : ready_q) {
            int a = g.left[u], b = g.right[u];
            int d = (live_ts[u] >= 0 ? 1 : 0) - (live_ts[a] < 0 ? 1 : 0) -
                    ((b != a && live_ts[b] < 0) ? 1 : 0);
            if (d >= 0 && d > best_d) {
                best_d = d;
                rp_free = u;
            }
        }
        if (rp_free >= 0) {
            remove_from_q(rp_free);
            work.push_back(rp_free);
            emit_from_work();
            continue;
        }

        // Top of Q by min SU-number
        int top_u = ready_q[0];
        double top_k = su_key(top_u);
        for (size_t i = 1; i < ready_q.size(); ++i) {
            double k = su_key(ready_q[i]);
            if (k < top_k) { top_k = k; top_u = ready_q[i]; }
        }

        if (!use_clustering) {
            remove_from_q(top_u);
            work.push_back(top_u);
            emit_from_work();
            continue;
        }

        // Intel Alg. 3 Clustering: gather unscheduled nodes sharing source operands
        cluster.clear();
        cluster.push_back(top_u);
        in_cluster[top_u] = 1;
        for (size_t ci = 0; ci < cluster.size() && cluster.size() < 24; ++ci) {
            int u = cluster[ci];
            int srcs[2] = {g.left[u], g.right[u]};
            int ns = (srcs[0] == srcs[1]) ? 1 : 2;
            for (int si = 0; si < ns; ++si) {
                int s = srcs[si];
                if (g.outdeg[s] > max_cluster_fanout) continue;
                for (int sib : g.users[s]) {
                    if (!sched[sib] && !in_cluster[sib]) {
                        in_cluster[sib] = 1;
                        cluster.push_back(sib);
                        if (cluster.size() >= 24) break;
                    }
                }
            }
        }

        int unready_node = -1;
        for (int u : cluster) {
            if (!in_q[u]) {
                unready_node = u;
                break;
            }
        }

        if (unready_node < 0) {
            for (int u : cluster) {
                if (in_q[u]) remove_from_q(u);
                work.push_back(u);
            }
        } else {
            // Follow unscheduled successors of unready_node down to a ready node blocking it
            int cur = unready_node;
            while (!in_q[cur]) {
                int next_u = -1;
                double best_k = 1e30;
                for (int succ : g.users[cur]) {
                    if (!sched[succ]) {
                        double k = su_key(succ);
                        if (k < best_k) { best_k = k; next_u = succ; }
                    }
                }
                if (next_u < 0) break;
                cur = next_u;
            }
            if (in_q[cur]) {
                remove_from_q(cur);
                work.push_back(cur);
            } else {
                remove_from_q(top_u);
                work.push_back(top_u);
            }
        }

        for (int u : cluster) in_cluster[u] = 0;
        emit_from_work();
    }

    return schedule;
}

// Top-down scheduler with EXACT Monotone Free-Slide Closure and pluggable policy!
enum class TDPolicy {
    OrigForward = 0,
    OrigReverse = 1,
    KillClosure = 2,
    LookaheadClosure = 3,
    MinRemUses = 4,
    DeepestFirst = 5,
    ShallowestFirst = 6,
    HighSUFirst = 7,
    LowSUFirst = 8,
    RandomLookahead = 9,
    RandomKillClosure = 10,
};

struct TDState {
    std::vector<int> rem_uses;   // size M
    std::vector<int> rem_in;     // size N
    std::vector<uint8_t> done;   // size M
    std::vector<int> ready;      // computed node IDs ready to fire
    std::vector<int> order;
    DynBitSet sched_bits;
    int live = 0;
    int peak = 0;
};

static inline void td_fire_node(const CompDAG& g, TDState& st, int u) {
    int a = g.left[u], b = g.right[u];
    int live_before = st.live;
    if (--st.rem_uses[a] == 0) --st.live;
    if (b != a && --st.rem_uses[b] == 0) --st.live;
    int req = std::max(live_before, st.live + 1);
    if (req > st.peak) st.peak = req;
    if (g.outdeg[u] > 0) ++st.live;
    st.done[u] = 1;
    st.sched_bits.set(u - g.num_roots);
    st.order.push_back(u);
    for (int c : g.users[u]) {
        int ci = c - g.num_roots;
        if (--st.rem_in[ci] == 0) {
            st.ready.push_back(c);
        }
    }
}

// Provably optimal-preserving Monotone Free-Slide Closure!
// Repeatedly fires any ready node v with freed(v) >= 1 until fixpoint.
// Fires delta_live = -2, then -1, then 0 to minimize average live pressure too.
static void td_free_slide_closure(const CompDAG& g, TDState& st) {
    while (true) {
        int best_idx = -1;
        int best_score = 100;
        for (int idx = 0; idx < static_cast<int>(st.ready.size()); ++idx) {
            int u = st.ready[idx];
            int a = g.left[u], b = g.right[u];
            int freed = (st.rem_uses[a] == 1 ? 1 : 0) +
                        ((b != a && st.rem_uses[b] == 1) ? 1 : 0);
            if (freed == 0) continue;
            int delta = (g.outdeg[u] > 0 ? 1 : 0) - freed;  // in {-2, -1, 0}
            int score = delta * 4 - freed;
            if (score < best_score) {
                best_score = score;
                best_idx = idx;
                if (delta == -2) break;
            }
        }
        if (best_idx < 0) break;
        int u = st.ready[best_idx];
        st.ready[best_idx] = st.ready.back();
        st.ready.pop_back();
        td_fire_node(g, st, u);
    }
}

// Fast 1-step lookahead: simulate firing candidate u + its Free-Slide Closure (zero heap allocs!)
static std::tuple<int, int, int> td_lookahead_eval(const CompDAG& g, const TDState& st, int cand) {
    const int M = g.M;
    const int N = g.N;
    int16_t r_uses[kMaxTotalNodes];
    int8_t r_in[kMaxTotalNodes];
    int ready[kMaxTotalNodes];
    for (int u = 0; u < M; ++u) r_uses[u] = static_cast<int16_t>(st.rem_uses[u]);
    for (int i = 0; i < N; ++i) r_in[i] = static_cast<int8_t>(st.rem_in[i]);
    int n_rdy = 0;
    for (int v : st.ready) {
        if (v != cand) ready[n_rdy++] = v;
    }

    int live = st.live;
    int local_peak = live;
    int count = 0;

    auto fire_one = [&](int u) {
        int a = g.left[u], b = g.right[u];
        int lb = live;
        if (--r_uses[a] == 0) --live;
        if (b != a && --r_uses[b] == 0) --live;
        int req = std::max(lb, live + 1);
        if (req > local_peak) local_peak = req;
        if (g.outdeg[u] > 0) ++live;
        ++count;
        for (int c : g.users[u]) {
            if (--r_in[c - g.num_roots] == 0) ready[n_rdy++] = c;
        }
    };

    fire_one(cand);
    while (true) {
        int best_idx = -1;
        int best_delta = 100;
        for (int idx = 0; idx < n_rdy; ++idx) {
            int u = ready[idx];
            int a = g.left[u], b = g.right[u];
            int freed = (r_uses[a] == 1 ? 1 : 0) + ((b != a && r_uses[b] == 1) ? 1 : 0);
            if (freed == 0) continue;
            int delta = (g.outdeg[u] > 0 ? 1 : 0) - freed;
            if (delta < best_delta) {
                best_delta = delta;
                best_idx = idx;
                if (delta == -2) break;
            }
        }
        if (best_idx < 0) break;
        int u = ready[best_idx];
        ready[best_idx] = ready[--n_rdy];
        fire_one(u);
    }
    return {local_peak, live, -count};
}

static std::vector<int> run_top_down(const CompDAG& g, TDPolicy policy, uint64_t seed) {
    const int N = g.N;
    const int M = g.M;
    if (N == 0) return {};

    // Precompute depths & SU numbers if needed
    std::vector<int> height(M, 0);
    for (int k = N - 1; k >= 0; --k) {
        int u = g.topo_order[k];
        int h = 0;
        for (int c : g.users[u]) h = std::max(h, height[c] + 1);
        height[u] = h;
    }
    std::vector<double> su;
    if (policy == TDPolicy::HighSUFirst || policy == TDPolicy::LowSUFirst) {
        su = compute_su_numbers(g, false);
    }

    SplitMix64 rng(seed);
    TDState st;
    st.rem_uses = g.outdeg;
    st.rem_in = g.indeg_comp;
    st.done.assign(M, 0);
    for (int r = 0; r < g.num_roots; ++r) st.done[r] = 1;
    st.sched_bits = DynBitSet(N);
    st.live = g.initial_live;
    st.peak = st.live;
    st.order.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (st.rem_in[i] == 0) st.ready.push_back(g.num_roots + i);
    }

    td_free_slide_closure(g, st);

    DynBitSet kset(N);
    while (!st.ready.empty()) {
        int chosen_idx = 0;

        if (policy == TDPolicy::KillClosure || policy == TDPolicy::RandomKillClosure) {
            // Find currently live operand p with smallest unscheduled kill-closure!
            int best_p = -1;
            double best_p_score = 1e30;
            DynBitSet best_kset(N);
            for (int p = 0; p < M; ++p) {
                if (!st.done[p] || st.rem_uses[p] <= 0) continue;
                kset.clear();
                for (int c : g.users[p]) {
                    if (!st.done[c]) kset.or_with(g.anc[c - g.num_roots]);
                }
                int sz = kset.popcount_and_not(st.sched_bits);
                if (sz <= 0) continue;
                // Count how many live operands would die inside kset
                double sc = static_cast<double>(sz) + 0.15 * st.rem_uses[p];
                if (policy == TDPolicy::RandomKillClosure) {
                    sc += rng.next_double() * 2.5;
                }
                if (sc < best_p_score) {
                    best_p_score = sc;
                    best_p = p;
                    best_kset = kset;
                }
            }
            double best_u_sc = 1e30;
            for (int idx = 0; idx < static_cast<int>(st.ready.size()); ++idx) {
                int u = st.ready[idx];
                int ui = u - g.num_roots;
                bool in_kc = (best_p >= 0) && best_kset.test(ui);
                int a = g.left[u], b = g.right[u];
                int min_rem = std::min(st.rem_uses[a], st.rem_uses[b]);
                bool is_term = (g.outdeg[u] == 0);
                // Avoid firing terminal node that frees nothing unless it's in kill-closure
                double sc = (in_kc ? 0.0 : 100.0) + (is_term ? 5.0 : 0.0) +
                            min_rem * 1.0 + g.orig_pos[ui] * 1e-4;
                if (policy == TDPolicy::RandomKillClosure) sc += rng.next_double() * 1.2;
                if (sc < best_u_sc) {
                    best_u_sc = sc;
                    chosen_idx = idx;
                }
            }
        } else if (policy == TDPolicy::LookaheadClosure || policy == TDPolicy::RandomLookahead) {
            double best_sc = 1e30;
            // If too many ready nodes, pre-filter by min_rem + kill-closure hints
            int n_ready = static_cast<int>(st.ready.size());
            for (int idx = 0; idx < n_ready; ++idx) {
                int u = st.ready[idx];
                auto [lpeak, lafter, neg_cnt] = td_lookahead_eval(g, st, u);
                int a = g.left[u], b = g.right[u];
                int min_rem = std::min(st.rem_uses[a], st.rem_uses[b]);
                double sc = lpeak * 1000.0 + lafter * 20.0 + neg_cnt * 0.5 +
                            min_rem * 0.2 + (g.outdeg[u] == 0 ? 2.0 : 0.0) +
                            g.orig_pos[u - g.num_roots] * 1e-5;
                if (policy == TDPolicy::RandomLookahead) {
                    sc += rng.next_double() * 25.0;
                }
                if (sc < best_sc) {
                    best_sc = sc;
                    chosen_idx = idx;
                }
            }
        } else {
            double best_sc = 1e30;
            for (int idx = 0; idx < static_cast<int>(st.ready.size()); ++idx) {
                int u = st.ready[idx];
                int ui = u - g.num_roots;
                int a = g.left[u], b = g.right[u];
                int min_rem = std::min(st.rem_uses[a], st.rem_uses[b]);
                int sum_rem = st.rem_uses[a] + (b != a ? st.rem_uses[b] : 0);
                double sc = 0.0;
                switch (policy) {
                    case TDPolicy::OrigForward:
                        sc = (g.outdeg[u] == 0 ? 1e6 : 0.0) + g.orig_pos[ui];
                        break;
                    case TDPolicy::OrigReverse:
                        sc = (g.outdeg[u] == 0 ? 1e6 : 0.0) - g.orig_pos[ui];
                        break;
                    case TDPolicy::MinRemUses:
                        sc = min_rem * 100.0 + sum_rem * 1.0 +
                             (g.outdeg[u] == 0 ? 50.0 : 0.0) + g.orig_pos[ui] * 1e-4;
                        break;
                    case TDPolicy::DeepestFirst:
                        sc = -height[u] * 10.0 + min_rem + g.orig_pos[ui] * 1e-4;
                        break;
                    case TDPolicy::ShallowestFirst:
                        sc = height[u] * 10.0 + min_rem + g.orig_pos[ui] * 1e-4;
                        break;
                    case TDPolicy::HighSUFirst:
                        sc = -su[u] * 10.0 + min_rem + g.orig_pos[ui] * 1e-4;
                        break;
                    case TDPolicy::LowSUFirst:
                        sc = su[u] * 10.0 + min_rem + g.orig_pos[ui] * 1e-4;
                        break;
                    default:
                        sc = g.orig_pos[ui];
                }
                if (sc < best_sc) {
                    best_sc = sc;
                    chosen_idx = idx;
                }
            }
        }

        int u = st.ready[chosen_idx];
        st.ready[chosen_idx] = st.ready.back();
        st.ready.pop_back();
        td_fire_node(g, st, u);
        td_free_slide_closure(g, st);
    }
    return st.order;
}

Stage1Result run_stage1(const CompDAG& g, int target_regs, bool minimize_peak,
                        int num_random_restarts = 16) {
    Stage1Result res;
    if (g.N == 0) {
        res.best_metrics = eval_schedule(g, {});
        return res;
    }

    auto consider = [&](const std::vector<int>& ord) -> bool {
        ScheduleMetrics m = eval_schedule(g, ord);
        if (is_better_metrics(m, res.best_metrics)) {
            res.best_metrics = m;
            res.best_order = ord;
        }
        return !minimize_peak && res.best_metrics.valid && res.best_metrics.peak <= target_regs;
    };

    // 1. Original order directly (if valid topological order)
    {
        std::vector<int> orig_ord(g.N);
        std::iota(orig_ord.begin(), orig_ord.end(), g.num_roots);
        std::sort(orig_ord.begin(), orig_ord.end(),
                  [&](int a, int b) { return g.orig_pos[a - g.num_roots] < g.orig_pos[b - g.num_roots]; });
        if (consider(orig_ord)) return res;
    }

    // 2. Top-down deterministic policies with Free-Slide Closure
    const TDPolicy det_policies[] = {
        TDPolicy::KillClosure,
        TDPolicy::LookaheadClosure,
        TDPolicy::MinRemUses,
        TDPolicy::OrigForward,
        TDPolicy::OrigReverse,
        TDPolicy::DeepestFirst,
        TDPolicy::ShallowestFirst,
        TDPolicy::HighSUFirst,
        TDPolicy::LowSUFirst,
    };
    for (TDPolicy p : det_policies) {
        if (consider(run_top_down(g, p, 0))) return res;
    }

    // 3. Intel 2303.06855 Alg. 2 & Alg. 3 (Bottom-up Clustering + RP-reduction)
    const int fan_caps[] = {4, 8, 16, 10000};
    for (int fc : fan_caps) {
        if (consider(run_intel_bottom_up(g, true, false, fc, false, 0))) return res;
        if (consider(run_intel_bottom_up(g, true, false, fc, true, 0))) return res;
    }
    if (consider(run_intel_bottom_up(g, false, true, 10000, false, 0))) return res;
    if (consider(run_intel_bottom_up(g, false, false, 10000, false, 0))) return res;

    // 4. Multi-start randomized restarts (KillClosure, Lookahead, Intel Clustering)
    for (int r = 0; r < num_random_restarts; ++r) {
        uint64_t seed = 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(r) + 1ULL) + g.N;
        if (r % 3 == 0) {
            if (consider(run_top_down(g, TDPolicy::RandomKillClosure, seed))) return res;
        } else if (r % 3 == 1) {
            if (consider(run_top_down(g, TDPolicy::RandomLookahead, seed))) return res;
        } else {
            int fc = fan_caps[r % 4];
            if (consider(run_intel_bottom_up(g, true, false, fc, (r & 1) != 0, seed))) return res;
        }
    }
    return res;
}

// -----------------------------------------------------------------------------
// Stage 2: Fast BitSet<W> Progress-Bucketed Min-Peak-Live Beam Search (< 20ms)
// With Monotone Free-Slide Closure & Exact Subset Dominance Deduplication!
// -----------------------------------------------------------------------------
template <int W>
struct BeamArenaNode {
    int parent_id;
    int chosen_node;  // the single branching node chosen from parent (followed by Free-Slide Closure)
};

template <int W>
struct BeamState {
    BitSet<W> sched;
    int arena_id;
    int peak;
    int live;
    int steps_at_peak;
    int64_t sum_live;
    double orig_dev;
    double score;
};

template <int W>
static std::vector<int> run_stage2_beam_impl(const CompDAG& g, int beam_width,
                                             int peak_cap, double orig_penalty,
                                             bool minimize_peak,
                                             const std::vector<int>& fallback_order,
                                             ScheduleMetrics& out_metrics) {
    const int N = g.N;
    const int M = g.M;
    if (N == 0) {
        out_metrics = eval_schedule(g, {});
        return {};
    }

    // Precompute BitSet<W> of all consumers of each node u in 0..M-1,
    // plus BitSet<W> of computed nodes with outdeg > 0 for fast sparse iteration!
    std::vector<BitSet<W>> users_mask(M);
    BitSet<W> has_users_comp;
    has_users_comp.clear();
    for (int u = 0; u < M; ++u) {
        users_mask[u].clear();
        for (int c : g.users[u]) users_mask[u].set(c - g.num_roots);
        if (u >= g.num_roots && g.outdeg[u] > 0) has_users_comp.set(u - g.num_roots);
    }
    const int n_words = (N + 63) >> 6;

    // Helper: given a scheduled bitset `S`, compute live count, ready list, and apply Free-Slide Closure!
    // Actually we maintain rem_uses only during expansion, reconstructing from BitSet `S` in O(N) words?
    // Even faster: for a state `S`, compute rem_uses[u] = popcount(users_mask[u] & ~S) ONLY for done nodes!
    // Wait: N <= 320, W = 5: for u = 0..M-1, checking `u < num_roots || S.test(u - num_roots)` and
    // `popcount(users_mask[u] & ~S)` takes 5 instructions per done node -> ~1 microsecond!
    // Even better: during a single state's expansion across all candidates `v`, we compute base `rem_uses`
    // and `rem_in` ONCE per beam state `s` (only W * N total times!), then copy small stack arrays
    // (int16_t rem_uses[M], int8_t rem_in[N]) for each candidate `v`!

    int16_t base_rem_uses[kMaxTotalNodes];
    int8_t base_rem_in[kMaxTotalNodes];
    int16_t work_rem_uses[kMaxTotalNodes];
    int8_t work_rem_in[kMaxTotalNodes];
    int ready_buf[kMaxTotalNodes];
    int work_ready[kMaxTotalNodes];

    auto apply_closure = [&](BitSet<W>& sched, int& k_done, int& live, int& peak,
                             int& steps_at_peak, int64_t& sum_live, double& orig_dev,
                             int16_t* r_uses, int8_t* r_in, int* rdy, int& n_rdy,
                             std::vector<int>* trace_out) {
        while (true) {
            int best_idx = -1;
            int best_sc = 100;
            for (int idx = 0; idx < n_rdy; ++idx) {
                int u = rdy[idx];
                int a = g.left[u], b = g.right[u];
                int freed = (r_uses[a] == 1 ? 1 : 0) +
                            ((b != a && r_uses[b] == 1) ? 1 : 0);
                if (freed == 0) continue;
                int delta = (g.outdeg[u] > 0 ? 1 : 0) - freed;
                int sc = delta * 4 - freed;
                if (sc < best_sc) {
                    best_sc = sc;
                    best_idx = idx;
                    if (delta == -2) break;
                }
            }
            if (best_idx < 0) break;
            int u = rdy[best_idx];
            rdy[best_idx] = rdy[--n_rdy];
            int ui = u - g.num_roots;

            int a = g.left[u], b = g.right[u];
            int lb = live;
            if (--r_uses[a] == 0) --live;
            if (b != a && --r_uses[b] == 0) --live;
            int req = std::max(lb, live + 1);
            if (req > peak) { peak = req; steps_at_peak = 1; }
            else if (req == peak) { ++steps_at_peak; }
            sum_live += req;
            if (orig_penalty > 0.0) {
                orig_dev += std::abs(k_done - g.orig_pos[ui]);
            }
            if (g.outdeg[u] > 0) ++live;
            sched.set(ui);
            ++k_done;
            if (trace_out) trace_out->push_back(u);
            for (int c : g.users[u]) {
                int ci = c - g.num_roots;
                if (--r_in[ci] == 0) rdy[n_rdy++] = c;
            }
        }
    };

    std::vector<BeamArenaNode<W>> arena;
    arena.reserve(beam_width * N * 2);
    arena.push_back({-1, -1});  // root id = 0

    std::vector<std::vector<BeamState<W>>> buckets(N + 1);

    // Build initial state + Free-Slide Closure from k = 0
    {
        BitSet<W> s0;
        s0.clear();
        for (int u = 0; u < M; ++u) base_rem_uses[u] = static_cast<int16_t>(g.outdeg[u]);
        int n_rdy = 0;
        for (int i = 0; i < N; ++i) {
            base_rem_in[i] = static_cast<int8_t>(g.indeg_comp[i]);
            if (base_rem_in[i] == 0) ready_buf[n_rdy++] = g.num_roots + i;
        }
        int k0 = 0, live0 = g.initial_live, peak0 = live0, sap0 = (live0 > 0 ? 1 : 0);
        int64_t sl0 = 0;
        double od0 = 0.0;
        apply_closure(s0, k0, live0, peak0, sap0, sl0, od0,
                      base_rem_uses, base_rem_in, ready_buf, n_rdy, nullptr);
        if (peak0 <= peak_cap) {
            buckets[k0].push_back({s0, 0, peak0, live0, sap0, sl0, od0, 0.0});
        }
    }

    int cur_peak_cap = peak_cap;
    int best_final_arena = -1;
    ScheduleMetrics best_final_m;

    // Flat open-addressing hash table for zero-malloc BitSet deduplication within each bucket k!
    struct HashSlot {
        uint64_t hash;
        int idx;  // -1 = empty
    };
    std::vector<HashSlot> htab;
    std::vector<BeamState<W>> uniq;

    std::vector<int> cand_list;
    cand_list.reserve(64);
    const int max_branch = 16;

    for (int k = 0; k < N; ++k) {
        auto& bkt = buckets[k];
        if (bkt.empty()) continue;

        // 1. Deduplicate identical scheduled BitSets using flat open addressing!
        size_t cap_ht = 64;
        while (cap_ht < bkt.size() * 2 + 16) cap_ht <<= 1;
        htab.assign(cap_ht, {0ULL, -1});
        const size_t hmask = cap_ht - 1;

        uniq.clear();
        uniq.reserve(bkt.size());
        for (const auto& st : bkt) {
            if (st.peak > cur_peak_cap) continue;
            uint64_t h = st.sched.hash64();
            size_t slot = static_cast<size_t>(h) & hmask;
            int found = -1;
            while (htab[slot].idx != -1) {
                if (htab[slot].hash == h && uniq[htab[slot].idx].sched == st.sched) {
                    found = htab[slot].idx;
                    break;
                }
                slot = (slot + 1) & hmask;
            }
            if (found < 0) {
                htab[slot] = {h, static_cast<int>(uniq.size())};
                uniq.push_back(st);
            } else {
                auto& ex = uniq[found];
                bool better = (st.peak < ex.peak) ||
                              (st.peak == ex.peak && st.steps_at_peak < ex.steps_at_peak) ||
                              (st.peak == ex.peak && st.steps_at_peak == ex.steps_at_peak &&
                               st.sum_live + orig_penalty * st.orig_dev <
                                   ex.sum_live + orig_penalty * ex.orig_dev);
                if (better) ex = st;
            }
        }
        bkt.clear();
        if (uniq.empty()) continue;

        // 2. Rank & keep top `beam_width` states
        for (auto& st : uniq) {
            st.score = st.peak * 100000.0 + st.live * 1200.0 +
                       st.steps_at_peak * 40.0 +
                       (static_cast<double>(st.sum_live) / std::max(1, k)) * 10.0 +
                       orig_penalty * st.orig_dev;
        }
        if (static_cast<int>(uniq.size()) > beam_width) {
            std::nth_element(uniq.begin(), uniq.begin() + beam_width, uniq.end(),
                             [](const BeamState<W>& a, const BeamState<W>& b) {
                                 return a.score < b.score;
                             });
            uniq.resize(beam_width);
        }

        // 3. Expand each surviving state in layer k
        for (const auto& st : uniq) {
            if (st.peak > cur_peak_cap) continue;

            // Reconstruct rem_uses (sparsely over scheduled nodes with users!), rem_in, and ready list!
            for (int u = 0; u < M; ++u) base_rem_uses[u] = static_cast<int16_t>(g.outdeg[u]);
            for (int r = 0; r < g.num_roots; ++r) {
                if (g.outdeg[r] > 0) {
                    base_rem_uses[r] = static_cast<int16_t>(users_mask[r].popcount_and_not(st.sched));
                }
            }
            for (int wi = 0; wi < n_words; ++wi) {
                uint64_t bits = st.sched.w[wi] & has_users_comp.w[wi];
                while (bits) {
                    int b = __builtin_ctzll(bits);
                    bits &= bits - 1;
                    int u = g.num_roots + (wi << 6) + b;
                    base_rem_uses[u] = static_cast<int16_t>(users_mask[u].popcount_and_not(st.sched));
                }
            }
            int n_rdy = 0;
            for (int wi = 0; wi < n_words; ++wi) {
                uint64_t unsched = ~st.sched.w[wi];
                int base_i = wi << 6;
                if (base_i + 64 > N) {
                    int rem_bits = N - base_i;
                    if (rem_bits < 64) unsched &= ((1ULL << rem_bits) - 1ULL);
                }
                while (unsched) {
                    int b = __builtin_ctzll(unsched);
                    unsched &= unsched - 1;
                    int i = base_i + b;
                    int u = g.num_roots + i;
                    int a = g.left[u], bp = g.right[u];
                    int miss = 0;
                    if (a >= g.num_roots && !st.sched.test(a - g.num_roots)) ++miss;
                    if (bp != a && bp >= g.num_roots && !st.sched.test(bp - g.num_roots)) ++miss;
                    base_rem_in[i] = static_cast<int8_t>(miss);
                    if (miss == 0) ready_buf[n_rdy++] = u;
                }
            }

            // Select candidate actions (if n_rdy <= 20 try all; else rank & take top 20)
            cand_list.clear();
            bool has_non_term = false;
            for (int idx = 0; idx < n_rdy; ++idx) {
                if (g.outdeg[ready_buf[idx]] > 0) { has_non_term = true; break; }
            }
            for (int idx = 0; idx < n_rdy; ++idx) {
                int u = ready_buf[idx];
                // Skip pure-spike terminal nodes unless one of their parents has rem==2 or no non-term exists
                if (g.outdeg[u] == 0 && has_non_term) {
                    int a = g.left[u], b = g.right[u];
                    if (base_rem_uses[a] > 2 && base_rem_uses[b] > 2) continue;
                }
                cand_list.push_back(u);
            }
            if (cand_list.empty()) {
                for (int idx = 0; idx < n_rdy; ++idx) cand_list.push_back(ready_buf[idx]);
            }
            if (static_cast<int>(cand_list.size()) > max_branch) {
                std::nth_element(cand_list.begin(), cand_list.begin() + max_branch, cand_list.end(),
                                 [&](int u1, int u2) {
                    int m1 = std::min(base_rem_uses[g.left[u1]], base_rem_uses[g.right[u1]]);
                    int m2 = std::min(base_rem_uses[g.left[u2]], base_rem_uses[g.right[u2]]);
                    if (m1 != m2) return m1 < m2;
                    int s1 = base_rem_uses[g.left[u1]] + base_rem_uses[g.right[u1]];
                    int s2 = base_rem_uses[g.left[u2]] + base_rem_uses[g.right[u2]];
                    if (s1 != s2) return s1 < s2;
                    return g.orig_pos[u1 - g.num_roots] < g.orig_pos[u2 - g.num_roots];
                });
                cand_list.resize(max_branch);
            }

            for (int u : cand_list) {
                // Quick lower-bound check before copying: since state is Free-Slide closed,
                // firing u requires live + 1 registers!
                int req0 = st.live + 1;
                int new_peak = std::max(st.peak, req0);
                if (new_peak > cur_peak_cap) continue;

                std::memcpy(work_rem_uses, base_rem_uses, M * sizeof(int16_t));
                std::memcpy(work_rem_in, base_rem_in, N * sizeof(int8_t));
                int wn_rdy = 0;
                for (int idx = 0; idx < n_rdy; ++idx) {
                    if (ready_buf[idx] != u) work_ready[wn_rdy++] = ready_buf[idx];
                }

                BitSet<W> ns = st.sched;
                int nk = k;
                int nlive = st.live;
                int nsap = (req0 > st.peak) ? 1 : (req0 == st.peak ? st.steps_at_peak + 1 : st.steps_at_peak);
                int64_t nsum = st.sum_live + req0;
                double nod = st.orig_dev;
                if (orig_penalty > 0.0) nod += std::abs(nk - g.orig_pos[u - g.num_roots]);

                int a = g.left[u], b = g.right[u];
                if (--work_rem_uses[a] == 0) --nlive;
                if (b != a && --work_rem_uses[b] == 0) --nlive;
                if (g.outdeg[u] > 0) ++nlive;
                ns.set(u - g.num_roots);
                ++nk;
                for (int c : g.users[u]) {
                    int ci = c - g.num_roots;
                    if (--work_rem_in[ci] == 0) work_ready[wn_rdy++] = c;
                }

                apply_closure(ns, nk, nlive, new_peak, nsap, nsum, nod,
                              work_rem_uses, work_rem_in, work_ready, wn_rdy, nullptr);
                if (new_peak > cur_peak_cap) continue;

                int aid = static_cast<int>(arena.size());
                arena.push_back({st.arena_id, u});

                if (nk == N) {
                    ScheduleMetrics fm{new_peak, nsap, nsum, true};
                    if (is_better_metrics(fm, best_final_m)) {
                        best_final_m = fm;
                        best_final_arena = aid;
                        if (minimize_peak) {
                            cur_peak_cap = std::min(cur_peak_cap, new_peak);
                        } else {
                            // Feasibility target met!
                            cur_peak_cap = std::min(cur_peak_cap, new_peak);
                        }
                    }
                } else {
                    buckets[nk].push_back({ns, aid, new_peak, nlive, nsap, nsum, nod, 0.0});
                }
            }
        }
    }

    // Check if k == N was already reached at k = 0 (pure Free-Slide Closure!)
    if (!buckets[N].empty()) {
        for (const auto& st : buckets[N]) {
            ScheduleMetrics fm{st.peak, st.steps_at_peak, st.sum_live, true};
            if (is_better_metrics(fm, best_final_m)) {
                best_final_m = fm;
                best_final_arena = st.arena_id;
            }
        }
    }

    if (best_final_arena < 0) {
        out_metrics = eval_schedule(g, fallback_order);
        return fallback_order;
    }

    // Reconstruct full schedule by replaying chosen_node sequence + deterministic Free-Slide Closure!
    std::vector<int> choices;
    for (int cur = best_final_arena; cur > 0; cur = arena[cur].parent_id) {
        choices.push_back(arena[cur].chosen_node);
    }
    std::reverse(choices.begin(), choices.end());

    std::vector<int> full_order;
    full_order.reserve(N);
    BitSet<W> s_rec;
    s_rec.clear();
    for (int u = 0; u < M; ++u) work_rem_uses[u] = static_cast<int16_t>(g.outdeg[u]);
    int wn_rdy = 0;
    for (int i = 0; i < N; ++i) {
        work_rem_in[i] = static_cast<int8_t>(g.indeg_comp[i]);
        if (work_rem_in[i] == 0) work_ready[wn_rdy++] = g.num_roots + i;
    }
    int rk = 0, rlive = g.initial_live, rpeak = rlive, rsap = 0;
    int64_t rsum = 0;
    double rod = 0.0;
    apply_closure(s_rec, rk, rlive, rpeak, rsap, rsum, rod,
                  work_rem_uses, work_rem_in, work_ready, wn_rdy, &full_order);
    for (int u : choices) {
        // Remove u from work_ready
        for (int idx = 0; idx < wn_rdy; ++idx) {
            if (work_ready[idx] == u) { work_ready[idx] = work_ready[--wn_rdy]; break; }
        }
        int a = g.left[u], b = g.right[u];
        int lb = rlive;
        if (--work_rem_uses[a] == 0) --rlive;
        if (b != a && --work_rem_uses[b] == 0) --rlive;
        int req = std::max(lb, rlive + 1);
        if (req > rpeak) rpeak = req;
        if (g.outdeg[u] > 0) ++rlive;
        s_rec.set(u - g.num_roots);
        ++rk;
        full_order.push_back(u);
        for (int c : g.users[u]) {
            int ci = c - g.num_roots;
            if (--work_rem_in[ci] == 0) work_ready[wn_rdy++] = c;
        }
        apply_closure(s_rec, rk, rlive, rpeak, rsap, rsum, rod,
                      work_rem_uses, work_rem_in, work_ready, wn_rdy, &full_order);
    }

    out_metrics = eval_schedule(g, full_order);
    return full_order;
}

static std::vector<int> run_stage2_beam(const CompDAG& g, int beam_width,
                                        int peak_cap, double orig_penalty,
                                        bool minimize_peak,
                                        const std::vector<int>& fallback_order,
                                        ScheduleMetrics& out_metrics) {
    if (g.N <= 256) {
        return run_stage2_beam_impl<4>(g, beam_width, peak_cap, orig_penalty,
                                       minimize_peak, fallback_order, out_metrics);
    } else if (g.N <= 320) {
        return run_stage2_beam_impl<5>(g, beam_width, peak_cap, orig_penalty,
                                       minimize_peak, fallback_order, out_metrics);
    } else if (g.N <= 512) {
        return run_stage2_beam_impl<8>(g, beam_width, peak_cap, orig_penalty,
                                       minimize_peak, fallback_order, out_metrics);
    } else {
        return run_stage2_beam_impl<16>(g, beam_width, peak_cap, orig_penalty,
                                        minimize_peak, fallback_order, out_metrics);
    }
}

// -----------------------------------------------------------------------------
// Stage 2.5: Topological Valid-Window Quadratic-Pressure SA (`Sched`)
// Exact Sliding-Pebble liveness evaluation over dependency-preserving shift(i,j):
//   E(pi) = 100 * peak(pi) + sum_t max(0, req[t] - theta)^2,  theta = max_regs - 2
// Smoothly escapes discrete-peak plateaus where prefix beam search stalls at peak=49!
// -----------------------------------------------------------------------------
static std::vector<int> run_stage2_5_sched_sa(
    const CompDAG& g,
    const std::vector<int>& init_order,
    int max_regs,
    bool minimize_peak,
    int trap_lb,
    int max_iters,
    double max_ms,
    ScheduleMetrics& out_metrics
) {
    out_metrics = eval_schedule(g, init_order);
    if (!out_metrics.valid || g.N <= 2 || max_iters <= 0) return init_order;
    if (!minimize_peak && out_metrics.peak <= max_regs) return init_order;
    if (trap_lb > 0 && out_metrics.peak <= trap_lb) return init_order;

    const int N = g.N;
    const int R = g.num_roots;
    const int M = g.M;
    if (M > kMaxTotalNodes) return init_order;

    int left_a[kMaxTotalNodes];
    int right_a[kMaxTotalNodes];
    uint8_t has_u[kMaxTotalNodes];
    for (int u = 0; u < M; ++u) {
        left_a[u] = g.left[u];
        right_a[u] = g.right[u];
        has_u[u] = (g.outdeg[u] > 0) ? 1 : 0;
    }

    int ord[kMaxTotalNodes];
    int pos[kMaxTotalNodes];
    int best_ord[kMaxTotalNodes];
    int last_use[kMaxTotalNodes];
    for (int t = 0; t < N; ++t) {
        ord[t] = init_order[t];
        best_ord[t] = init_order[t];
        pos[ord[t]] = t;
    }

    auto eval_energy = [&](int theta, int& pk_out) -> int64_t {
        for (int t = 0; t < N; ++t) {
            int u = ord[t];
            last_use[left_a[u]] = t;
            last_use[right_a[u]] = t;
        }
        int live = g.initial_live;
        int pk = live;
        int64_t pen = 0;
        for (int t = 0; t < N; ++t) {
            int u = ord[t];
            int a = left_a[u], b = right_a[u];
            int lb = live;
            if (last_use[a] == t) --live;
            if (b != a && last_use[b] == t) --live;
            int req = (lb >= live + 1) ? lb : (live + 1);
            if (req > pk) pk = req;
            if (req > theta) {
                int64_t ex = static_cast<int64_t>(req - theta);
                pen += ex * ex;
            }
            if (has_u[u]) ++live;
        }
        pk_out = pk;
        return static_cast<int64_t>(pk) * 100LL + pen;
    };

    int best_pk = out_metrics.peak;
    int theta = std::max(0, (minimize_peak ? best_pk : max_regs) - 2);
    int cur_pk = best_pk;
    int64_t cur_E = eval_energy(theta, cur_pk);
    int64_t best_E = cur_E;

    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(N) << 17) ^ static_cast<uint64_t>(max_regs);
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545f4914f6cdd1dULL;
    };
    auto rand_01 = [&]() -> double {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    };

    auto t_start = std::chrono::steady_clock::now();
    bool solved_early = false;

    // Precompute hot-step node pool dynamically inside each pass for focused moves
    int saved_slice[kMaxTotalNodes];
    int blk_in[kMaxTotalNodes];
    int blk_out[kMaxTotalNodes];
    int hot_nodes[kMaxTotalNodes];
    int n_hot_nodes = 0;

    auto refresh_hot_nodes = [&]() {
        n_hot_nodes = 0;
        for (int t = 0; t < N; ++t) {
            int u = ord[t];
            last_use[left_a[u]] = t;
            last_use[right_a[u]] = t;
        }
        int live = g.initial_live;
        int first_h = N, last_h = -1;
        int h_thr = std::max(1, (minimize_peak ? best_pk : max_regs) - 1);
        for (int t = 0; t < N; ++t) {
            int u = ord[t];
            int a = left_a[u], b = right_a[u];
            int lb = live;
            if (last_use[a] == t) --live;
            if (b != a && last_use[b] == t) --live;
            int req = (lb >= live + 1) ? lb : (live + 1);
            if (req >= h_thr) {
                if (t < first_h) first_h = t;
                if (t > last_h) last_h = t;
            }
            if (has_u[u]) ++live;
        }
        if (first_h <= last_h) {
            int w_lo = std::max(0, first_h - 12);
            int w_hi = std::min(N - 1, last_h + 12);
            for (int t = w_lo; t <= w_hi; ++t) hot_nodes[n_hot_nodes++] = t;
        }
    };
    refresh_hot_nodes();

    const int n_passes = 3;
    const double t0_pass[3] = {80.0, 35.0, 12.0};
    const double t1_pass[3] = {1.5, 0.8, 0.4};
    const int p0 = (max_iters * 4) / 10;
    const int p1 = (max_iters * 3) / 10;
    const int pass_iters[3] = {p0, p1, max_iters - p0 - p1};

    for (int pass = 0; pass < n_passes && !solved_early; ++pass) {
        if (pass > 0) {
            for (int t = 0; t < N; ++t) {
                ord[t] = best_ord[t];
                pos[ord[t]] = t;
            }
            if (minimize_peak) theta = std::max(0, best_pk - 2);
            cur_E = eval_energy(theta, cur_pk);
            best_E = cur_E;
            refresh_hot_nodes();
        }
        int iters = pass_iters[pass];
        if (iters <= 0) continue;
        double log_ratio = std::log(t1_pass[pass] / t0_pass[pass]);

        for (int it = 0; it < iters; ++it) {
            if ((it & 2047) == 0 && it > 0) {
                double el = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (el >= max_ms) {
                    solved_early = true;
                    break;
                }
                refresh_hot_nodes();
            }

            uint64_t rmove = next_u64();
            int move_kind = static_cast<int>(rmove % 20ULL);  // 0..10: single shift, 11..15: push-late block, 16..19: pull-early block
            bool use_hot = (n_hot_nodes > 0) && ((rmove >> 8) & 1ULL);
            int i = use_hot
                ? hot_nodes[static_cast<int>(next_u64() % static_cast<uint64_t>(n_hot_nodes))]
                : static_cast<int>(next_u64() % static_cast<uint64_t>(N));
            int x = ord[i];

            int seg_lo = 0, seg_hi = -1;
            if (move_kind <= 10) {
                // Move A: Exact single-node valid-window shift(i, j)
                int lo = 0;
                int a = left_a[x], b = right_a[x];
                if (a >= R && pos[a] + 1 > lo) lo = pos[a] + 1;
                if (b >= R && pos[b] + 1 > lo) lo = pos[b] + 1;
                int hi = N - 1;
                for (int u : g.users[x]) {
                    int pu = pos[u] - 1;
                    if (pu < hi) hi = pu;
                }
                if (lo >= hi) continue;

                int span = hi - lo;
                int j = lo + static_cast<int>(next_u64() % static_cast<uint64_t>(span));
                if (j >= i) ++j;

                seg_lo = std::min(i, j);
                seg_hi = std::max(i, j);
                for (int k = seg_lo; k <= seg_hi; ++k) saved_slice[k] = ord[k];

                if (j < i) {
                    for (int k = i; k > j; --k) {
                        ord[k] = ord[k - 1];
                        pos[ord[k]] = k;
                    }
                    ord[j] = x;
                    pos[x] = j;
                } else {
                    for (int k = i; k < j; ++k) {
                        ord[k] = ord[k + 1];
                        pos[ord[k]] = k;
                    }
                    ord[j] = x;
                    pos[x] = j;
                }
            } else if (move_kind <= 15) {
                // Move B: Dependency-safe Push-Late Descendant Block Move
                // Partition [i..j] into (non-descendants of x, descendants of x) -> 100% acyclic!
                if (i >= N - 1) continue;
                int max_span = std::min(N - 1 - i, 44);
                int j = i + 1 + static_cast<int>(next_u64() % static_cast<uint64_t>(max_span));
                const auto& x_desc = g.desc[x - R];
                int n_in = 0, n_out = 0;
                for (int k = i; k <= j; ++k) {
                    int u = ord[k];
                    saved_slice[k] = u;
                    if (u == x || x_desc.test(u - R)) blk_in[n_in++] = u;
                    else blk_out[n_out++] = u;
                }
                if (n_in <= 1 || n_out == 0 || n_in > 18) continue;
                seg_lo = i;
                seg_hi = j;
                int ptr = i;
                for (int k = 0; k < n_out; ++k) { ord[ptr] = blk_out[k]; pos[blk_out[k]] = ptr; ++ptr; }
                for (int k = 0; k < n_in; ++k)  { ord[ptr] = blk_in[k];  pos[blk_in[k]]  = ptr; ++ptr; }
            } else {
                // Move C: Dependency-safe Pull-Early Ancestor Block Move
                // Partition [j..i] into (ancestors of x, non-ancestors of x) -> 100% acyclic!
                if (i <= 0) continue;
                int max_span = std::min(i, 44);
                int j = i - 1 - static_cast<int>(next_u64() % static_cast<uint64_t>(max_span));
                const auto& x_anc = g.anc[x - R];
                int n_in = 0, n_out = 0;
                for (int k = j; k <= i; ++k) {
                    int u = ord[k];
                    saved_slice[k] = u;
                    if (u == x || x_anc.test(u - R)) blk_in[n_in++] = u;
                    else blk_out[n_out++] = u;
                }
                if (n_in <= 1 || n_out == 0 || n_in > 18) continue;
                seg_lo = j;
                seg_hi = i;
                int ptr = j;
                for (int k = 0; k < n_in; ++k)  { ord[ptr] = blk_in[k];  pos[blk_in[k]]  = ptr; ++ptr; }
                for (int k = 0; k < n_out; ++k) { ord[ptr] = blk_out[k]; pos[blk_out[k]] = ptr; ++ptr; }
            }

            int new_pk = 0;
            int64_t new_E = eval_energy(theta, new_pk);
            int64_t dE = new_E - cur_E;
            bool accept = (dE <= 0);
            if (!accept) {
                double frac = static_cast<double>(it) / static_cast<double>(iters);
                double T = t0_pass[pass] * std::exp(log_ratio * frac);
                if (rand_01() < std::exp(-static_cast<double>(dE) / T)) {
                    accept = true;
                }
            }

            if (accept) {
                cur_E = new_E;
                cur_pk = new_pk;
                if (new_pk < best_pk || (new_pk == best_pk && new_E < best_E)) {
                    bool pk_dropped = (new_pk < best_pk);
                    best_pk = new_pk;
                    best_E = new_E;
                    std::memcpy(best_ord, ord, static_cast<size_t>(N) * sizeof(int));
                    if (!minimize_peak && best_pk <= max_regs) {
                        solved_early = true;
                        break;
                    }
                    if (trap_lb > 0 && best_pk <= trap_lb) {
                        solved_early = true;
                        break;
                    }
                    if (minimize_peak && pk_dropped) {
                        theta = std::max(0, best_pk - 2);
                        cur_E = eval_energy(theta, cur_pk);
                        best_E = cur_E;
                    }
                }
            } else {
                for (int k = seg_lo; k <= seg_hi; ++k) {
                    ord[k] = saved_slice[k];
                    pos[ord[k]] = k;
                }
            }
        }
    }

    std::vector<int> res_order(best_ord, best_ord + N);
    ScheduleMetrics res_m = eval_schedule(g, res_order);
    if (is_better_metrics(res_m, out_metrics)) {
        out_metrics = res_m;
        return res_order;
    }
    return init_order;
}

// -----------------------------------------------------------------------------
// Fast O(N) (<0.1ms) Belady Farthest-Next-Use + On-Demand Recompute Compiler
// Inspired by Rudolph `schedule()`, upgraded with Sliding-Pebble & strict __int128
// verification. Provides an instant 48r physical-length upper bound & safety net!
// -----------------------------------------------------------------------------
static bool verify_phys_program_dag(const CompDAG& g, int max_regs,
                                    const std::vector<Instruction>& prog) {
    if (static_cast<int>(prog.size()) > 4096 || g.num_roots > max_regs) return false;
    std::vector<i128> regs(max_regs, 0);
    std::vector<uint8_t> def(max_regs, 0);
    std::unordered_set<i128, I128Hash> produced;
    produced.reserve(prog.size() * 2 + 16);
    for (int r = 0; r < g.num_roots; ++r) {
        regs[r] = g.val[r];
        def[r] = 1;
        produced.insert(g.val[r]);
    }
    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= max_regs || ins.j < 0 || ins.j >= max_regs ||
            ins.d < 0 || ins.d >= max_regs || !def[ins.i] || !def[ins.j]) {
            return false;
        }
        i128 v = 0;
        if (!eval_op_checked(ins.op, regs[ins.i], regs[ins.j], g.value_limit, v)) return false;
        regs[ins.d] = v;
        def[ins.d] = 1;
        produced.insert(v);
    }
    for (i128 t : g.targets) {
        if (!produced.count(t)) return false;
    }
    return true;
}

static bool belady_on_demand_compile(
    const CompDAG& g,
    const std::vector<int>& order,
    int max_regs,
    bool free_seeds,
    int policy,  // 0=pure Belady, 1=min dynamic recompute cost, 2=cost-weighted Belady, 3=static-cone weighted
    std::vector<Instruction>& out_prog,
    int op_cap = 4096
) {
    out_prog.clear();
    if (static_cast<int>(order.size()) != g.N || g.num_roots > max_regs) return false;
    constexpr int kInf = 1000000000;

    std::vector<std::vector<int>> uses(g.M);
    for (int t = 0; t < g.N; ++t) {
        int u = order[t];
        uses[g.left[u]].push_back(t);
        if (g.right[u] != g.left[u]) uses[g.right[u]].push_back(t);
    }
    std::vector<size_t> use_ptr(g.M, 0);
    auto next_use = [&](int u, int from_step) -> int {
        auto& uv = uses[u];
        size_t p = use_ptr[u];
        while (p < uv.size() && uv[p] < from_step) ++p;
        use_ptr[u] = p;
        return (p < uv.size()) ? uv[p] : kInf;
    };

    std::vector<int> static_cone(g.M, 1);
    for (int i = 0; i < g.N; ++i) {
        int u = g.num_roots + i;
        static_cone[u] = std::max(1, g.anc[i].popcount());
    }

    std::vector<int> reg_of(g.M, -1);
    std::vector<int> slot_node(max_regs, -1);
    std::vector<i128> slot_val(max_regs, 0);
    for (int r = 0; r < g.num_roots; ++r) {
        slot_val[r] = g.val[r];
        if (!uses[r].empty()) {
            reg_of[r] = r;
            slot_node[r] = r;
        }
    }

    // Dynamic recompute cost: count missing ancestors of `sn` not currently in registers (capped at 10)
    std::vector<int> visit_mark(g.M, 0);
    int visit_epoch = 0;
    auto dyn_recompute_cost = [&](int root_sn) -> int {
        if (root_sn < g.num_roots) return 999;
        if (g.val[root_sn] == 1) return 1;  // `1 = x / x` from ANY live register!
        ++visit_epoch;
        int cost = 0;
        bool impossible = false;
        auto dfs = [&](auto& self, int u) -> void {
            if (impossible || cost >= 10) return;
            if (u != root_sn && reg_of[u] >= 0) return;
            if (u < g.num_roots) { impossible = true; return; }
            if (visit_mark[u] == visit_epoch) return;
            visit_mark[u] = visit_epoch;
            if (u != root_sn && g.val[u] == 1) { ++cost; return; }
            ++cost;
            int la = g.left[u], lb = g.right[u];
            self(self, la);
            if (lb != la) self(self, lb);
        };
        dfs(dfs, root_sn);
        return impossible ? 999 : cost;
    };

    std::vector<uint8_t> pinned(max_regs, 0);
    bool failed = false;

    auto emit = [&](auto& self, int v, int now, int depth) -> int {
        if (failed) return -1;
        if (reg_of[v] >= 0) return reg_of[v];
        if (v < g.num_roots) { failed = true; return -1; }
        if (depth > 64 || static_cast<int>(out_prog.size()) >= op_cap) { failed = true; return -1; }

        // Special 1-op zero-ancestor re-derivation for value `1 = x / x` using any live register!
        bool use_div_self = false;
        int div_reg = -1;
        if (g.val[v] == 1 && (reg_of[g.left[v]] < 0 || reg_of[g.right[v]] < 0)) {
            for (int s = 0; s < max_regs; ++s) {
                if (slot_node[s] >= 0 && slot_val[s] > 0) {
                    use_div_self = true;
                    div_reg = s;
                    break;
                }
            }
        }

        int a = g.left[v], b = g.right[v];
        int ra = -1, rb = -1;
        char emit_op = g.op[v];
        if (use_div_self) {
            ra = div_reg;
            rb = div_reg;
            emit_op = '/';
            pinned[ra]++;
            pinned[rb]++;
        } else {
            ra = self(self, a, now, depth + 1);
            if (ra < 0) return -1;
            pinned[ra]++;
            rb = (b == a) ? ra : self(self, b, now, depth + 1);
            if (rb < 0) { pinned[ra]--; return -1; }
            pinned[rb]++;
        }

        int dst = -1;
        if (!use_div_self && v == order[now]) {
            if (pinned[ra] == 1 && next_use(a, now + 1) == kInf && (a >= g.num_roots || free_seeds)) {
                dst = ra;
            } else if (b != a && pinned[rb] == 1 && next_use(b, now + 1) == kInf && (b >= g.num_roots || free_seeds)) {
                dst = rb;
            }
        }
        if (dst < 0) {
            for (int s = 0; s < max_regs; ++s) {
                if (!pinned[s] && slot_node[s] < 0) { dst = s; break; }
            }
        }
        if (dst < 0) {
            // First check if any unpinned register is already dead (`nu == kInf`)
            for (int s = 0; s < max_regs; ++s) {
                if (pinned[s]) continue;
                int sn = slot_node[s];
                if (sn >= 0 && sn < g.num_roots && !free_seeds) continue;
                int nu = (sn < 0) ? kInf : next_use(sn, now + 1);
                if (nu == kInf) { dst = s; break; }
            }
        }
        if (dst < 0) {
            int best_s = -1;
            double best_score = -1e18;
            int best_cost = 1000000;
            int best_nu = -1;
            for (int s = 0; s < max_regs; ++s) {
                if (pinned[s]) continue;
                int sn = slot_node[s];
                // Never evict a starting value that is still needed later (`nu < kInf`)!
                if (sn >= 0 && sn < g.num_roots) continue;
                int nu = (sn < 0) ? kInf : next_use(sn, now + 1);
                int gap = std::max(1, nu - now);
                if (policy == 0) {
                    if (nu > best_nu) { best_nu = nu; best_s = s; }
                } else if (policy == 1) {
                    int dc = dyn_recompute_cost(sn);
                    if (dc < best_cost || (dc == best_cost && nu > best_nu)) {
                        best_cost = dc;
                        best_nu = nu;
                        best_s = s;
                    }
                } else if (policy == 2) {
                    int dc = dyn_recompute_cost(sn);
                    double sc = static_cast<double>(gap) / static_cast<double>(dc * dc);
                    if (sc > best_score) { best_score = sc; best_s = s; }
                } else {
                    int dc = std::min(dyn_recompute_cost(sn), static_cone[sn]);
                    double sc = static_cast<double>(gap) / static_cast<double>(1 + dc);
                    if (sc > best_score) { best_score = sc; best_s = s; }
                }
            }
            dst = best_s;
        }
        pinned[rb]--;
        pinned[ra]--;
        if (dst < 0) { failed = true; return -1; }

        i128 rv = 0;
        if (!eval_op_checked(emit_op, slot_val[ra], slot_val[rb], g.value_limit, rv) || rv != g.val[v]) {
            failed = true;
            return -1;
        }
        out_prog.push_back({emit_op, ra, rb, dst});
        int old_n = slot_node[dst];
        if (old_n >= 0) reg_of[old_n] = -1;
        slot_val[dst] = rv;
        if (v != order[now] || next_use(v, now + 1) < kInf) {
            slot_node[dst] = v;
            reg_of[v] = dst;
        } else {
            slot_node[dst] = -1;
        }
        return dst;
    };

    out_prog.reserve(static_cast<size_t>(g.N + 32));
    for (int now = 0; now < g.N; ++now) {
        int u = order[now];
        if (reg_of[u] < 0) {
            if (emit(emit, u, now, 0) < 0) return false;
        }
        for (int opnd : {g.left[u], g.right[u]}) {
            if (reg_of[opnd] >= 0 && next_use(opnd, now + 1) == kInf && (opnd >= g.num_roots || free_seeds)) {
                slot_node[reg_of[opnd]] = -1;
                reg_of[opnd] = -1;
            }
        }
    }
    return verify_phys_program_dag(g, max_regs, out_prog);
}

static bool belady_best_compile(
    const CompDAG& g,
    const std::vector<int>& order,
    int max_regs,
    std::vector<Instruction>& out_prog,
    int op_cap = 4096
) {
    bool found = false;
    int best_cap = op_cap;
    std::vector<Instruction> best_p;
    // Always run `free_seeds=false` (pins roots -> 100% zero-failure guarantee for on-demand recompute!)
    // plus fast `free_seeds=true` on top cost-aware policies to reclaim dead roots when safe.
    const std::pair<int, bool> runs[6] = {
        {1, false}, {2, false}, {3, false}, {0, false}, {1, true}, {2, true}
    };
    for (auto [pol, fs] : runs) {
        if (best_cap < g.N) break;
        std::vector<Instruction> cand;
        if (belady_on_demand_compile(g, order, max_regs, fs, pol, cand, best_cap)) {
            if (!found || cand.size() < best_p.size()) {
                best_p = std::move(cand);
                found = true;
                best_cap = static_cast<int>(best_p.size()) - 1;
                if (static_cast<int>(best_p.size()) <= g.N + 1) {
                    out_prog = std::move(best_p);
                    return true;
                }
            }
        }
    }
    if (found) {
        out_prog = std::move(best_p);
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Stage 3A: Fast Exact Min-Cut Trap Lower Bounds (2610.23328 Forward F & Reverse R)
// Adapted rigorously to Santa 2026's exact max(|L(X)|, 1 + |L_v(X)|) semantics!
// -----------------------------------------------------------------------------
// Flat-array Dinic Max-Flow (zero per-call inner vector allocations!)
struct Dinic {
    struct Edge {
        int to, cap, next;
    };
    int V = 0;
    std::vector<int> head, level, ptr, q;
    std::vector<Edge> edges;

    Dinic() {
        head.reserve(2048);
        level.reserve(2048);
        ptr.reserve(2048);
        q.reserve(2048);
        edges.reserve(16384);
    }

    void reset(int n) {
        V = n;
        head.assign(n, -1);
        level.resize(n);
        ptr.resize(n);
        q.resize(n);
        edges.clear();
    }

    inline void add_edge(int u, int v, int cap) {
        edges.push_back({v, cap, head[u]});
        head[u] = static_cast<int>(edges.size()) - 1;
        edges.push_back({u, 0, head[v]});
        head[v] = static_cast<int>(edges.size()) - 1;
    }

    bool bfs(int s, int t) {
        std::fill(level.begin(), level.end(), -1);
        int qh = 0, qt = 0;
        level[s] = 0;
        q[qt++] = s;
        while (qh < qt) {
            int u = q[qh++];
            for (int ei = head[u]; ei != -1; ei = edges[ei].next) {
                const auto& e = edges[ei];
                if (e.cap > 0 && level[e.to] < 0) {
                    level[e.to] = level[u] + 1;
                    if (e.to == t) return true;
                    q[qt++] = e.to;
                }
            }
        }
        return level[t] >= 0;
    }

    int dfs(int u, int t, int pushed) {
        if (pushed == 0 || u == t) return pushed;
        for (int& ei = ptr[u]; ei != -1; ei = edges[ei].next) {
            auto& e = edges[ei];
            if (e.cap > 0 && level[e.to] == level[u] + 1) {
                int tr = dfs(e.to, t, std::min(pushed, e.cap));
                if (tr > 0) {
                    e.cap -= tr;
                    edges[ei ^ 1].cap += tr;
                    return tr;
                }
            }
        }
        return 0;
    }

    int max_flow(int s, int t) {
        int flow = 0;
        while (bfs(s, t)) {
            std::copy(head.begin(), head.end(), ptr.begin());
            while (int pushed = dfs(s, t, 1000000)) {
                flow += pushed;
            }
        }
        return flow;
    }
};

// Compute min_{ideal X: in_A <= X <= in_B} |L_{skip_v}(X)| via a single Dinic min-cut!
// in_A, in_B are bitsets over computed nodes 0..N-1.
static int min_live_cut(const CompDAG& g, const DynBitSet& in_A, const DynBitSet& in_B,
                        int skip_v, Dinic& dinic) {
    const int N = g.N;
    const int R = g.num_roots;
    const int INF = 100000;

    // Assign compact vertex IDs ONLY to free computed nodes in B \ A!
    int free_id[kMaxTotalNodes];
    int n_free = 0;
    for (int i = 0; i < N; ++i) {
        if (in_B.test(i) && !in_A.test(i)) {
            free_id[i] = 2 + n_free++;
        } else {
            free_id[i] = -1;
        }
    }

    // Count how many gadget nodes we actually need
    int base_cost = 0;
    int n_gad = 0;
    int gad_id[kMaxTotalNodes];
    for (int u = 0; u < g.M; ++u) {
        gad_id[u] = -1;
        if (g.outdeg[u] == 0) continue;
        bool u_in_A = (u < R) ? true : in_A.test(u - R);
        bool u_in_B = (u < R) ? true : in_B.test(u - R);
        if (!u_in_B) continue;  // fixed outside X -> never live

        bool has_outside_B = false;
        bool has_free = false;
        for (int w : g.users[u]) {
            if (w == skip_v) continue;
            int wi = w - R;
            if (!in_B.test(wi)) {
                has_outside_B = true;
                break;
            } else if (!in_A.test(wi)) {
                has_free = true;
            }
        }
        if (has_outside_B) {
            if (u_in_A) {
                ++base_cost;  // guaranteed live!
            } else {
                // u is free, and has consumer fixed outside B -> direct edge u -> SNK (cap 1)
                gad_id[u] = -2;
            }
        } else if (has_free) {
            gad_id[u] = 2 + n_free + n_gad++;
        }
    }

    if (n_free == 0) return base_cost;

    const int SRC = 0, SNK = 1;
    dinic.reset(2 + n_free + n_gad);

    // Precedence edges among free computed nodes: w in X => p in X (w -> p, cap INF)
    for (int i = 0; i < N; ++i) {
        int fw = free_id[i];
        if (fw < 0) continue;
        int w = R + i;
        int a = g.left[w], b = g.right[w];
        if (a >= R && free_id[a - R] >= 0) dinic.add_edge(fw, free_id[a - R], INF);
        if (b != a && b >= R && free_id[b - R] >= 0) dinic.add_edge(fw, free_id[b - R], INF);
    }

    // Live gadget edges
    for (int u = 0; u < g.M; ++u) {
        int gid = gad_id[u];
        if (gid == -1) continue;
        bool u_in_A = (u < R) ? true : in_A.test(u - R);
        int src_v = u_in_A ? SRC : free_id[u - R];
        if (gid == -2) {
            dinic.add_edge(src_v, SNK, 1);
            continue;
        }
        dinic.add_edge(src_v, gid, 1);
        for (int w : g.users[u]) {
            if (w == skip_v) continue;
            int fw = free_id[w - R];
            if (fw >= 0) dinic.add_edge(gid, fw, INF);
        }
    }

    return base_cost + dinic.max_flow(SRC, SNK);
}

static inline int eval_trap_cost(const CompDAG& g, int v, const DynBitSet& in_A,
                                 const DynBitSet& in_B, Dinic& dinic) {
    int c1 = min_live_cut(g, in_A, in_B, -1, dinic);
    int c2 = 1 + min_live_cut(g, in_A, in_B, v, dinic);
    return std::max(c1, c2);
}

struct TrapResult {
    int forward_lb = 0;
    int reverse_lb = 0;
    int max_lb = 0;
    int cuts_run = 0;
    double elapsed_ms = 0.0;
};

TrapResult compute_trap_bounds(const CompDAG& g) {
    auto t0 = std::chrono::steady_clock::now();
    TrapResult res;
    const int N = g.N;
    const int R = g.num_roots;
    if (N == 0) {
        res.forward_lb = res.reverse_lb = res.max_lb = g.initial_live;
        return res;
    }

    Dinic dinic;
    int cuts = 0;

    // ---- 1. Forward Trap F ----
    {
        DynBitSet ideal_R(N);
        std::vector<int> rem_in = g.indeg_comp;
        std::vector<int> frontier;
        frontier.reserve(N);
        std::vector<int> cached_f(N, INT32_MAX);
        for (int i = 0; i < N; ++i) {
            if (rem_in[i] == 0) frontier.push_back(R + i);
        }

        int cur_F = std::max(1, g.initial_live);
        DynBitSet strict_anc(N);
        int admitted = 0;

        while (admitted < N) {
            // Fast path: admit any frontier node already certified <= cur_F!
            int fast_idx = -1;
            for (int idx = 0; idx < static_cast<int>(frontier.size()); ++idx) {
                if (cached_f[frontier[idx] - R] <= cur_F) {
                    fast_idx = idx;
                    break;
                }
            }
            if (fast_idx >= 0) {
                int v = frontier[fast_idx];
                frontier[fast_idx] = frontier.back();
                frontier.pop_back();
                ideal_R.set(v - R);
                ++admitted;
                for (int c : g.users[v]) {
                    if (--rem_in[c - R] == 0) frontier.push_back(c);
                }
                continue;
            }

            // Recompute f_v(R) for frontier nodes; break early if any <= cur_F!
            int best_idx = -1;
            int best_val = INT32_MAX;
            for (int idx = 0; idx < static_cast<int>(frontier.size()); ++idx) {
                int v = frontier[idx];
                int vi = v - R;
                strict_anc = g.anc[vi];
                strict_anc.reset(vi);
                int fv = eval_trap_cost(g, v, strict_anc, ideal_R, dinic);
                cuts += 2;
                cached_f[vi] = fv;
                if (fv < best_val) {
                    best_val = fv;
                    best_idx = idx;
                }
                if (fv <= cur_F) break;  // admissible immediately!
            }
            if (best_val > cur_F) cur_F = best_val;
            int v = frontier[best_idx];
            frontier[best_idx] = frontier.back();
            frontier.pop_back();
            ideal_R.set(v - R);
            ++admitted;
            for (int c : g.users[v]) {
                if (--rem_in[c - R] == 0) frontier.push_back(c);
            }
        }
        res.forward_lb = cur_F;
    }

    // ---- 2. Reverse Trap R ----
    {
        DynBitSet ideal_T(N);
        for (int i = 0; i < N; ++i) ideal_T.set(i);
        std::vector<int> rem_out(N);
        std::vector<int> maximals;
        maximals.reserve(N);
        std::vector<int> cached_q(N, INT32_MAX);
        for (int i = 0; i < N; ++i) {
            rem_out[i] = g.outdeg[R + i];
            if (rem_out[i] == 0) maximals.push_back(R + i);
        }

        int cur_R = std::max(1, g.initial_live);
        DynBitSet t_minus_v(N);
        DynBitSet v_minus_desc(N);
        int removed = 0;

        while (removed < N) {
            int fast_idx = -1;
            for (int idx = 0; idx < static_cast<int>(maximals.size()); ++idx) {
                if (cached_q[maximals[idx] - R] <= cur_R) {
                    fast_idx = idx;
                    break;
                }
            }
            if (fast_idx >= 0) {
                int v = maximals[fast_idx];
                maximals[fast_idx] = maximals.back();
                maximals.pop_back();
                ideal_T.reset(v - R);
                ++removed;
                int a = g.left[v], b = g.right[v];
                if (a >= R && --rem_out[a - R] == 0) maximals.push_back(a);
                if (b != a && b >= R && --rem_out[b - R] == 0) maximals.push_back(b);
                continue;
            }

            int best_idx = -1;
            int best_val = INT32_MAX;
            for (int idx = 0; idx < static_cast<int>(maximals.size()); ++idx) {
                int v = maximals[idx];
                int vi = v - R;
                t_minus_v = ideal_T;
                t_minus_v.reset(vi);
                for (int w = 0; w < v_minus_desc.nw; ++w) {
                    v_minus_desc.w[w] = ~g.desc[vi].w[w];
                }
                int qv = eval_trap_cost(g, v, t_minus_v, v_minus_desc, dinic);
                cuts += 2;
                cached_q[vi] = qv;
                if (qv < best_val) {
                    best_val = qv;
                    best_idx = idx;
                }
                if (qv <= cur_R) break;
            }
            if (best_val > cur_R) cur_R = best_val;
            int v = maximals[best_idx];
            maximals[best_idx] = maximals.back();
            maximals.pop_back();
            ideal_T.reset(v - R);
            ++removed;
            int a = g.left[v], b = g.right[v];
            if (a >= R && --rem_out[a - R] == 0) maximals.push_back(a);
            if (b != a && b >= R && --rem_out[b - R] == 0) maximals.push_back(b);
        }
        res.reverse_lb = cur_R;
    }

    res.max_lb = std::max(res.forward_lb, res.reverse_lb);
    res.cuts_run = cuts;
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

// -----------------------------------------------------------------------------
// Stage 4: Cost-Minimal Selective Rematerialization Compiler (Cap-2+ Remat)
// -----------------------------------------------------------------------------
struct AltRecipe {
    char op = 0;
    int a = -1;
    int b = -1;
};

struct RematCandidate {
    int est_cost = 0;       // net extra instructions (0 if DCE removes original!)
    int est_gain = 0;       // net registers freed across hot peak
    int anchor_ext = 0;     // extra steps any anchor must be extended past its current last_use
    int hot_covered = 0;    // hot steps spanned
    // Mode 0: clone cone nodes (in topo order), optionally overriding leaf recipes with alt_recipes
    // Mode 1: value-equivalent 1-op re-derivation of `target_v` from `(alt_a, alt_b, alt_op)`
    int mode = 0;
    std::vector<int> cone_nodes;  // original node IDs in topological order (computed only)
    std::unordered_map<int, AltRecipe> alt_recipes;  // optional zero-anchor override for nodes in cone
    // For each cone node u that gets late consumers rewired: (orig_u, split_pos)
    std::vector<std::pair<int, int>> rewire_specs;
    // Mode 1 fields:
    int target_v = -1;
    int split_pos = -1;
    int next_pos = -1;
    char alt_op = 0;
    int alt_a = -1, alt_b = -1;
};

// Apply a rematerialization move to g, preserving the inherited schedule order with
// newly spliced remat node(s) placed right BEFORE the earliest rewired late consumer!
static bool apply_remat_move(const CompDAG& g, const std::vector<int>& pos_of,
                             const RematCandidate& mv, CompDAG& out_dag) {
    out_dag = g;
    // Clear derived structures before rebuilding
    out_dag.users.clear();
    out_dag.outdeg.clear();
    out_dag.indeg_comp.clear();
    out_dag.topo_order.clear();
    out_dag.anc.clear();
    out_dag.desc.clear();

    const int R = g.num_roots;
    // Anchor all existing computed nodes to their exact current schedule positions (* 10)!
    out_dag.orig_pos.resize(g.N);
    for (int i = 0; i < g.N; ++i) {
        out_dag.orig_pos[i] = pos_of[R + i] * 10;
    }

    if (mv.mode == 1) {
        // Value-equivalent 1-op re-derivation: add 1 new node v' = alt_a alt_op alt_b
        int new_id = out_dag.num_roots + out_dag.N;
        if (new_id >= kMaxTotalNodes) return false;
        int first_late = g.N;
        int rewired = 0;
        for (int c : g.users[mv.target_v]) {
            if (pos_of[c] > mv.split_pos) {
                first_late = std::min(first_late, pos_of[c]);
                ++rewired;
            }
        }
        if (rewired == 0) return false;

        out_dag.N++;
        out_dag.val.push_back(g.val[mv.target_v]);
        out_dag.op.push_back(mv.alt_op);
        out_dag.left.push_back(mv.alt_a);
        out_dag.right.push_back(mv.alt_b);
        // Splice v' right BEFORE its earliest late consumer (AFTER the hot peak window!)
        out_dag.orig_pos.push_back(first_late * 10 - 1);

        for (int c : g.users[mv.target_v]) {
            if (pos_of[c] > mv.split_pos) {
                if (out_dag.left[c] == mv.target_v) out_dag.left[c] = new_id;
                if (out_dag.right[c] == mv.target_v) out_dag.right[c] = new_id;
            }
        }
        if (!out_dag.build_derived()) return false;
        out_dag = out_dag.dce();
        return out_dag.M <= kMaxTotalNodes;
    }

    // Mode 0: Clone cone_nodes in topological order
    if (out_dag.num_roots + out_dag.N + static_cast<int>(mv.cone_nodes.size()) > kMaxTotalNodes) {
        return false;
    }
    std::unordered_map<int, int> clone_of;
    clone_of.reserve(mv.cone_nodes.size() * 2 + 4);

    // Find earliest late consumer across all rewire_specs so cloned cone splices right BEFORE it!
    int first_late = g.N;
    for (const auto& [orig_u, sp] : mv.rewire_specs) {
        for (int c : g.users[orig_u]) {
            if (pos_of[c] > sp) first_late = std::min(first_late, pos_of[c]);
        }
    }
    if (first_late >= g.N) return false;

    const int n_cone = static_cast<int>(mv.cone_nodes.size());
    int cone_idx = 0;
    for (int orig_u : mv.cone_nodes) {
        if (orig_u < R) continue;
        int new_id = out_dag.num_roots + out_dag.N;
        clone_of[orig_u] = new_id;
        out_dag.N++;
        auto ait = mv.alt_recipes.find(orig_u);
        char use_op;
        int la, lb;
        if (ait != mv.alt_recipes.end()) {
            use_op = ait->second.op;
            la = ait->second.a;
            lb = ait->second.b;
        } else {
            use_op = g.op[orig_u];
            la = g.left[orig_u];
            lb = g.right[orig_u];
            if (clone_of.count(la)) la = clone_of[la];
            if (clone_of.count(lb)) lb = clone_of[lb];
        }
        out_dag.val.push_back(g.val[orig_u]);
        out_dag.op.push_back(use_op);
        out_dag.left.push_back(la);
        out_dag.right.push_back(lb);
        // Place cloned cone in exact topo order immediately BEFORE `first_late`
        out_dag.orig_pos.push_back(first_late * 10 - (n_cone - cone_idx));
        ++cone_idx;
    }

    int total_rewired = 0;
    for (const auto& [orig_u, sp] : mv.rewire_specs) {
        auto it = clone_of.find(orig_u);
        if (it == clone_of.end()) continue;
        int cid = it->second;
        for (int c : g.users[orig_u]) {
            if (pos_of[c] > sp) {
                if (out_dag.left[c] == orig_u) out_dag.left[c] = cid;
                if (out_dag.right[c] == orig_u) out_dag.right[c] = cid;
                ++total_rewired;
            }
        }
    }
    if (total_rewired == 0) return false;
    if (!out_dag.build_derived()) return false;
    out_dag = out_dag.dce();
    return out_dag.M <= kMaxTotalNodes;
}

// Enumerate candidate rematerialization moves given current schedule `order` with peak > max_regs
static std::vector<RematCandidate> generate_remat_candidates(const CompDAG& g,
                                                             const std::vector<int>& order,
                                                             int max_regs) {
    const int N = g.N;
    const int M = g.M;
    const int R = g.num_roots;

    std::vector<int> step_req, live_before;
    ScheduleMetrics sm = eval_schedule(g, order, &step_req, &live_before);
    if (!sm.valid || sm.peak <= max_regs) return {};

    std::vector<int> pos_of(M, -1);
    for (int t = 0; t < N; ++t) pos_of[order[t]] = t;

    std::vector<int> last_use(M, -1);
    for (int t = 0; t < N; ++t) {
        int u = order[t];
        last_use[g.left[u]] = t;
        last_use[g.right[u]] = t;
    }

    // Identify hot region: steps with req > max_regs, plus peak step(s)
    int first_hot = N, last_hot = -1, worst_t = 0;
    int total_hot = 0;
    std::vector<uint8_t> is_hot(N, 0);
    for (int t = 0; t < N; ++t) {
        if (step_req[t] > max_regs) {
            is_hot[t] = 1;
            ++total_hot;
            first_hot = std::min(first_hot, t);
            last_hot = std::max(last_hot, t);
        }
        if (step_req[t] == sm.peak) worst_t = t;
    }
    if (total_hot == 0) return {};

    // Prefix sum of hot steps AND max-peak steps to prioritize covering the actual peak!
    std::vector<int> hot_pref(N + 1, 0);
    std::vector<int> peak_pref(N + 1, 0);
    for (int t = 0; t < N; ++t) {
        hot_pref[t + 1] = hot_pref[t] + is_hot[t];
        peak_pref[t + 1] = peak_pref[t] + (step_req[t] == sm.peak ? 1 : 0);
    }

    // Nodes live across `worst_t` (i.e. pos_of[u] < worst_t && last_use[u] > worst_t)
    // And more generally nodes spanning ANY peak/hot step!
    std::vector<uint8_t> live_at_worst(M, 0);
    std::vector<int> hot_spanners;
    std::vector<int> best_split_of(M, -1);
    std::vector<int> best_next_of(M, -1);
    std::vector<int> best_gap_hot(M, 0);

    for (int u = 0; u < M; ++u) {
        if (g.outdeg[u] == 0) continue;
        int def_t = pos_of[u];  // -1 for roots
        if (def_t < worst_t && last_use[u] > worst_t) {
            live_at_worst[u] = 1;
        }
        if (u < R) continue;  // only rematerialize computed nodes directly

        // Find consumer gap (p_prev, p_next) maximizing (peak_steps_covered, hot_steps_covered)!
        std::vector<int> cpos;
        cpos.reserve(g.users[u].size());
        for (int c : g.users[u]) cpos.push_back(pos_of[c]);
        std::sort(cpos.begin(), cpos.end());

        int best_sp = -1;
        int best_nxt = -1;
        int best_pc = 0;
        int best_hc = 0;
        auto consider_gap = [&](int p1, int p2) {
            if (p2 <= p1 + 1) return;
            int pc = peak_pref[p2] - peak_pref[p1 + 1];
            int hc = hot_pref[p2] - hot_pref[p1 + 1];
            if (hc <= 0) return;
            if (pc > best_pc || (pc == best_pc && hc > best_hc) ||
                (pc == best_pc && hc == best_hc && p1 < worst_t && p2 > worst_t)) {
                best_pc = pc;
                best_hc = hc;
                best_sp = p1;
                best_nxt = p2;
            }
        };
        consider_gap(def_t, cpos[0]);
        for (size_t i = 0; i + 1 < cpos.size(); ++i) {
            consider_gap(cpos[i], cpos[i + 1]);
        }
        if (best_hc > 0) {
            hot_spanners.push_back(u);
            best_split_of[u] = best_sp;
            best_next_of[u] = best_nxt;
            best_gap_hot[u] = best_pc * 1000 + best_hc;
        }
    }

    // Precompute Value-Equivalent 1-Op Re-derivation map from `live_anchors` (nodes ALREADY live at worst_t!)
    // Store top-4 longest-lived anchor pairs per node `u` and validate acyclicity strictly against
    // `p2 = best_next_of[v]` (`pos_of[a] < p2 && pos_of[b] < p2`), unlocking zero-anchor-extension 1-op remats!
    std::vector<int> live_anchors;
    for (int u = 0; u < M; ++u) {
        if (live_at_worst[u]) live_anchors.push_back(u);
    }
    std::unordered_map<i128, std::vector<int>, I128Hash> all_by_val;
    all_by_val.reserve(N * 2 + 16);
    for (int i = 0; i < N; ++i) {
        int u = R + i;
        all_by_val[g.val[u]].push_back(u);
    }

    std::unordered_map<int, std::vector<AltRecipe>> alt_1op;
    if (!live_anchors.empty()) {
        int longest_x = live_anchors[0];
        for (int x : live_anchors) {
            if (last_use[x] > last_use[longest_x]) longest_x = x;
        }
        auto it1 = all_by_val.find(1);
        if (it1 != all_by_val.end()) {
            for (int u : it1->second) {
                if (u != longest_x) alt_1op[u].push_back({'/', longest_x, longest_x});
            }
        }
        const int n_la = static_cast<int>(live_anchors.size());
        for (int i = 0; i < n_la; ++i) {
            int x = live_anchors[i];
            i128 vx = g.val[x];
            for (int j = i; j < n_la; ++j) {
                int y = live_anchors[j];
                i128 vy = g.val[y];
                int pair_end = std::min(last_use[x], last_use[y]);
                auto reg_alt = [&](char op, int a, int b, i128 res) {
                    auto it = all_by_val.find(res);
                    if (it == all_by_val.end()) return;
                    for (int u : it->second) {
                        if (u == a || u == b) continue;
                        auto& vec = alt_1op[u];
                        if (vec.size() < 4) {
                            vec.push_back({op, a, b});
                        } else {
                            // Replace worst pair if this pair stays live longer!
                            int w_idx = 0;
                            int w_end = std::min(last_use[vec[0].a], last_use[vec[0].b]);
                            for (int k = 1; k < 4; ++k) {
                                int ke = std::min(last_use[vec[k].a], last_use[vec[k].b]);
                                if (ke < w_end) { w_end = ke; w_idx = k; }
                            }
                            if (pair_end > w_end) vec[w_idx] = {op, a, b};
                        }
                    }
                };
                i128 r;
                if (eval_op_checked('+', vx, vy, g.value_limit, r)) reg_alt('+', x, y, r);
                if (eval_op_checked('*', vx, vy, g.value_limit, r)) reg_alt('*', x, y, r);
                if (vx > vy) {
                    if (eval_op_checked('-', vx, vy, g.value_limit, r)) reg_alt('-', x, y, r);
                    if (eval_op_checked('/', vx, vy, g.value_limit, r)) reg_alt('/', x, y, r);
                } else if (vy > vx) {
                    if (eval_op_checked('-', vy, vx, g.value_limit, r)) reg_alt('-', y, x, r);
                    if (eval_op_checked('/', vy, vx, g.value_limit, r)) reg_alt('/', y, x, r);
                }
            }
        }
    }

    auto pick_best_alt = [&](int u, int before_pos, AltRecipe& out_r) -> bool {
        auto it = alt_1op.find(u);
        if (it == alt_1op.end()) return false;
        bool ok_r = false;
        int best_end = -1;
        for (const auto& cand : it->second) {
            if (pos_of[cand.a] < before_pos && pos_of[cand.b] < before_pos) {
                int end_t = std::min(last_use[cand.a], last_use[cand.b]);
                if (!ok_r || end_t > best_end) {
                    ok_r = true;
                    best_end = end_t;
                    out_r = cand;
                }
            }
        }
        return ok_r;
    };

    std::vector<RematCandidate> cands;

    // ---- Type A + Type C integrated: Minimal Closed Cones (size 1..4) rooted at free anchors OR alt_1op! ----
    for (int v : hot_spanners) {
        int v_sp = best_split_of[v];
        int v_nxt = best_next_of[v];
        bool zero_early_uses = (v_sp == pos_of[v]);  // ALL uses of v are late -> DCE deletes orig v (net cost 0!)
        // Direct Type C 1-op re-derivation for v itself (strictly acyclic whenever pos_of[a], pos_of[b] < v_nxt!)
        AltRecipe best_v_alt;
        if (pick_best_alt(v, v_nxt, best_v_alt)) {
            RematCandidate mv;
            mv.mode = 1;
            mv.target_v = v;
            mv.split_pos = v_sp;
            mv.next_pos = v_nxt;
            mv.alt_op = best_v_alt.op;
            mv.alt_a = best_v_alt.a;
            mv.alt_b = best_v_alt.b;
            mv.est_cost = zero_early_uses ? 0 : 1;
            mv.est_gain = 1;
            mv.anchor_ext = std::max(0, v_nxt - last_use[best_v_alt.a])
                          + std::max(0, v_nxt - last_use[best_v_alt.b]);
            mv.hot_covered = best_gap_hot[v];
            cands.push_back(std::move(mv));
        }

        // Recursive closed cone using live_at_worst as cost-0 anchors AND alt_1op as cost-1 zero-anchor leaves!
        std::vector<int> cone;
        std::unordered_map<int, AltRecipe> cone_alts;
        std::vector<uint8_t> in_cone(M, 0);
        int extra_anchors = 0;
        bool ok = true;

        auto collect = [&](auto&& self, int u) -> void {
            if (!ok || in_cone[u]) return;
            if (u < R) {
                if (!live_at_worst[u]) ++extra_anchors;
                return;
            }
            if (u != v && live_at_worst[u]) return;  // already live across peak -> FREE anchor!
            if (static_cast<int>(cone.size()) >= 4) {
                ok = false;
                return;
            }
            in_cone[u] = 1;
            // Check if non-root descendant u != v has a zero-anchor 1-op re-derivation valid before v_nxt!
            if (u != v) {
                AltRecipe u_alt;
                if (pick_best_alt(u, v_nxt, u_alt)) {
                    cone_alts[u] = u_alt;
                    cone.push_back(u);
                    return;
                }
            }
            int a = g.left[u], b = g.right[u];
            self(self, a);
            if (b != a) self(self, b);
            cone.push_back(u);  // post-order = topological order!
        };
        collect(collect, v);

        if (ok && !cone.empty()) {
            RematCandidate mv;
            mv.mode = 0;
            mv.cone_nodes = cone;
            mv.alt_recipes = std::move(cone_alts);
            int evicted = 0;
            int hot_cov = 0;
            for (int cu : cone) {
                if (best_split_of[cu] >= 0) {
                    mv.rewire_specs.push_back({cu, best_split_of[cu]});
                    ++evicted;
                    hot_cov = std::max(hot_cov, best_gap_hot[cu]);
                }
            }
            mv.est_cost = static_cast<int>(cone.size());
            if (cone.size() == 1 && cone[0] == v && zero_early_uses) mv.est_cost = 0;
            mv.est_gain = evicted - extra_anchors;
            int a_ext = 0;
            for (int cu : cone) {
                auto ait = mv.alt_recipes.find(cu);
                int pa = (ait != mv.alt_recipes.end()) ? ait->second.a : g.left[cu];
                int pb = (ait != mv.alt_recipes.end()) ? ait->second.b : g.right[cu];
                if (!in_cone[pa]) a_ext += std::max(0, v_nxt - last_use[pa]);
                if (pb != pa && !in_cone[pb]) a_ext += std::max(0, v_nxt - last_use[pb]);
            }
            mv.anchor_ext = a_ext;
            mv.hot_covered = hot_cov;
            if (mv.est_gain >= 1) {
                cands.push_back(std::move(mv));
            }
        }
    }

    // ---- Type B: Fanout-Collapse Cones (keep 1 dead ancestor/root `a` alive to evict >= 2 hot spanners!) ----
    std::unordered_map<int, std::vector<int>> dead_anchor_users;
    for (int v : hot_spanners) {
        int a = g.left[v], b = g.right[v];
        bool a_live = live_at_worst[a] != 0;
        bool b_live = live_at_worst[b] != 0;
        if (!a_live && (b_live || b == a)) {
            dead_anchor_users[a].push_back(v);
        } else if (!b_live && a_live) {
            dead_anchor_users[b].push_back(v);
        }
    }
    for (const auto& [anchor, vs] : dead_anchor_users) {
        if (vs.size() < 2) continue;
        std::vector<int> chosen = vs;
        std::sort(chosen.begin(), chosen.end(),
                  [&](int x, int y) { return best_gap_hot[x] > best_gap_hot[y]; });
        if (chosen.size() > 4) chosen.resize(4);
        std::sort(chosen.begin(), chosen.end(),
                  [&](int x, int y) { return pos_of[x] < pos_of[y]; });
        RematCandidate mv;
        mv.mode = 0;
        mv.cone_nodes = chosen;
        int hc = 0;
        for (int v : chosen) {
            mv.rewire_specs.push_back({v, best_split_of[v]});
            hc = std::max(hc, best_gap_hot[v]);
        }
        mv.est_cost = static_cast<int>(chosen.size());
        mv.est_gain = static_cast<int>(chosen.size()) - 1;
        mv.hot_covered = hc;
        cands.push_back(std::move(mv));
    }

    // ---- Fallback Type D: If no clean zero-penalty candidates exist, try depth-1/2 cones from ANY ancestor ----
    if (cands.size() < 8) {
        for (int v : hot_spanners) {
            // Try duplicating v + its 1 or 2 non-root parents (even if some anchors aren't live_at_worst)
            std::vector<int> cone;
            int a = g.left[v], b = g.right[v];
            if (a >= R && !live_at_worst[a]) cone.push_back(a);
            if (b != a && b >= R && !live_at_worst[b]) cone.push_back(b);
            std::sort(cone.begin(), cone.end(), [&](int x, int y) { return pos_of[x] < pos_of[y]; });
            cone.push_back(v);
            RematCandidate mv;
            mv.mode = 0;
            mv.cone_nodes = cone;
            mv.rewire_specs = {{v, best_split_of[v]}};
            mv.est_cost = static_cast<int>(cone.size());
            mv.est_gain = 1;
            mv.hot_covered = best_gap_hot[v];
            cands.push_back(std::move(mv));
        }
    }

    // Sort candidates: Tier 0 (net cost 0 DCE rewires!) -> Tier 1 (cost 1, zero anchor_ext) -> cost/gain -> -hot_covered
    std::sort(cands.begin(), cands.end(), [](const RematCandidate& a, const RematCandidate& b) {
        double ra = static_cast<double>(a.est_cost) / std::max(1, a.est_gain);
        double rb = static_cast<double>(b.est_cost) / std::max(1, b.est_gain);
        if (std::abs(ra - rb) > 1e-9) return ra < rb;
        if (a.est_cost != b.est_cost) return a.est_cost < b.est_cost;
        bool a_zero_ext = (a.anchor_ext == 0);
        bool b_zero_ext = (b.anchor_ext == 0);
        if (a_zero_ext != b_zero_ext) return a_zero_ext > b_zero_ext;
        if (a.anchor_ext != b.anchor_ext) return a.anchor_ext < b.anchor_ext;
        return a.hot_covered > b.hot_covered;
    });

    // Deduplicate moves targeting the exact same (mode, target_v/cone_nodes)
    std::vector<RematCandidate> dedup;
    std::set<std::pair<int, std::vector<int>>> seen_moves;
    for (auto& mv : cands) {
        std::vector<int> sig = (mv.mode == 1) ? std::vector<int>{mv.target_v, mv.split_pos} : mv.cone_nodes;
        if (seen_moves.insert({mv.mode, sig}).second) {
            dedup.push_back(std::move(mv));
            if (dedup.size() >= 36) break;
        }
    }
    return dedup;
}

struct RematResult {
    bool success = false;
    CompDAG dag;
    std::vector<int> order;
    ScheduleMetrics metrics;
    int remat_ops = 0;
};

RematResult run_stage4_remat(const CompDAG& init_dag, const std::vector<int>& init_order,
                             int max_regs, int max_remat_ops, int beam_width) {
    RematResult best_res;
    ScheduleMetrics m0 = eval_schedule(init_dag, init_order);
    if (m0.valid && m0.peak <= max_regs) {
        best_res.success = true;
        best_res.dag = init_dag;
        best_res.order = init_order;
        best_res.metrics = m0;
        best_res.remat_ops = 0;
        return best_res;
    }

    const int base_N = init_dag.N;
    const int remat_beam = 8;  // states kept per remat_ops layer

    struct RState {
        CompDAG dag;
        std::vector<int> order;
        ScheduleMetrics metrics;
        int hot_steps = 0;
        int zero_cost_depth = 0;
    };

    auto count_hot = [&](const CompDAG& d, const std::vector<int>& ord) -> int {
        std::vector<int> req;
        eval_schedule(d, ord, &req, nullptr);
        int h = 0;
        for (int r : req) if (r > max_regs) ++h;
        return h;
    };

    // Bucket states by extra instructions: layer `cost = dag.N - base_N` in [0 .. max_remat_ops]
    std::vector<std::vector<RState>> layers(max_remat_ops + 1);
    layers[0].push_back({init_dag, init_order, m0, count_hot(init_dag, init_order), 0});

    for (int extra = 0; extra <= max_remat_ops; ++extra) {
        for (int zpass = 0; zpass < 3; ++zpass) {
            auto& layer = layers[extra];
            if (layer.empty()) break;
            if (best_res.success && extra >= best_res.remat_ops) break;

            // Sort layer by (peak, hot_steps, steps_at_peak, sum_live)
            std::sort(layer.begin(), layer.end(), [](const RState& a, const RState& b) {
                if (a.metrics.peak != b.metrics.peak) return a.metrics.peak < b.metrics.peak;
                if (a.hot_steps != b.hot_steps) return a.hot_steps < b.hot_steps;
                if (a.metrics.steps_at_peak != b.metrics.steps_at_peak)
                    return a.metrics.steps_at_peak < b.metrics.steps_at_peak;
                return a.metrics.sum_live < b.metrics.sum_live;
            });
            if (static_cast<int>(layer.size()) > remat_beam) layer.resize(remat_beam);

            std::vector<RState> cur_batch;
            cur_batch.swap(layer);
            std::vector<RState> next_zero_cost;

            for (const auto& st : cur_batch) {
                if (best_res.success && extra >= best_res.remat_ops) break;

                std::vector<int> pos_of(st.dag.M, -1);
                for (int t = 0; t < st.dag.N; ++t) pos_of[st.order[t]] = t;

                auto cands = generate_remat_candidates(st.dag, st.order, max_regs);

                // Phase 1: Instant inherited-order splice evaluation (~2us!) + Stage 1 screening!
                struct Screened {
                    CompDAG dag;
                    std::vector<int> order;
                    ScheduleMetrics metrics;
                    int actual_extra;
                    int nhot;
                };
                std::vector<Screened> screened;
                screened.reserve(28);

                int tried = 0;
                for (const auto& mv : cands) {
                    if (extra + mv.est_cost > max_remat_ops) continue;
                    if (best_res.success && extra + mv.est_cost >= best_res.remat_ops) continue;

                    CompDAG next_dag;
                    if (!apply_remat_move(st.dag, pos_of, mv, next_dag)) continue;
                    int actual_extra = std::max(0, next_dag.N - base_N);
                    if (actual_extra > max_remat_ops) continue;
                    if (best_res.success && actual_extra >= best_res.remat_ops) continue;

                    // 1a) Instant inherited-order splice (`next_dag.topo_order` preserves `st.order`!)
                    std::vector<int> best_cand_ord = next_dag.topo_order;
                    ScheduleMetrics best_cand_m = eval_schedule(next_dag, best_cand_ord);

                    // 1b) Quick Stage 1 check (keep better of inherited splice vs Stage 1!)
                    if (!best_cand_m.valid || best_cand_m.peak > max_regs) {
                        Stage1Result s1 = run_stage1(next_dag, max_regs, false, 4);
                        if (s1.best_metrics.valid && (!best_cand_m.valid || is_better_metrics(s1.best_metrics, best_cand_m))) {
                            best_cand_m = s1.best_metrics;
                            best_cand_ord = std::move(s1.best_order);
                        }
                    }
                    if (!best_cand_m.valid) continue;

                    if (best_cand_m.peak <= max_regs) {
                        if (!best_res.success || actual_extra < best_res.remat_ops ||
                            (actual_extra == best_res.remat_ops &&
                             is_better_metrics(best_cand_m, best_res.metrics))) {
                            best_res.success = true;
                            best_res.dag = std::move(next_dag);
                            best_res.order = std::move(best_cand_ord);
                            best_res.metrics = best_cand_m;
                            best_res.remat_ops = actual_extra;
                        }
                        if (actual_extra <= extra) break;
                        continue;
                    }

                    int nhot = count_hot(next_dag, best_cand_ord);
                    screened.push_back({std::move(next_dag), std::move(best_cand_ord),
                                        best_cand_m, actual_extra, nhot});
                    if (++tried >= 28) break;
                }

                // Phase 2: Sort screened candidates and run targeted Stage 2 Beam + fast Sched-SA on top 10!
                if (!best_res.success || best_res.remat_ops > extra) {
                    std::sort(screened.begin(), screened.end(),
                              [](const Screened& a, const Screened& b) {
                                  if (a.metrics.peak != b.metrics.peak) return a.metrics.peak < b.metrics.peak;
                                  if (a.actual_extra != b.actual_extra) return a.actual_extra < b.actual_extra;
                                  return a.nhot < b.nhot;
                              });
                    int beam_budget = 10;
                    int pushed_fallback = 0;
                    for (auto& sc : screened) {
                        if (best_res.success && sc.actual_extra >= best_res.remat_ops) continue;
                        if (beam_budget > 0 && beam_width > 0 && sc.metrics.peak <= st.metrics.peak + 2) {
                            --beam_budget;
                            ScheduleMetrics bm;
                            int bw = std::min(beam_width, 128);
                            auto bord = run_stage2_beam(sc.dag, bw, sc.metrics.peak - 1, 0.0,
                                                        false, sc.order, bm);
                            if (is_better_metrics(bm, sc.metrics)) {
                                sc.metrics = bm;
                                sc.order = std::move(bord);
                                sc.nhot = count_hot(sc.dag, sc.order);
                            }
                            if (sc.metrics.peak > max_regs && sc.metrics.peak <= max_regs + 2) {
                                ScheduleMetrics sm_sa;
                                auto sord_sa = run_stage2_5_sched_sa(
                                    sc.dag, sc.order, max_regs, false, 0, 50000, 20.0, sm_sa);
                                if (is_better_metrics(sm_sa, sc.metrics)) {
                                    sc.metrics = sm_sa;
                                    sc.order = std::move(sord_sa);
                                    sc.nhot = count_hot(sc.dag, sc.order);
                                }
                            }
                        }
                        if (sc.metrics.peak <= max_regs) {
                            if (!best_res.success || sc.actual_extra < best_res.remat_ops ||
                                (sc.actual_extra == best_res.remat_ops &&
                                 is_better_metrics(sc.metrics, best_res.metrics))) {
                                best_res.success = true;
                                best_res.dag = std::move(sc.dag);
                                best_res.order = std::move(sc.order);
                                best_res.metrics = sc.metrics;
                                best_res.remat_ops = sc.actual_extra;
                            }
                            if (sc.actual_extra <= extra) break;
                            continue;
                        }
                        bool made_progress = (sc.metrics.peak < st.metrics.peak) ||
                                             (sc.metrics.peak == st.metrics.peak && sc.nhot < st.hot_steps);
                        if (sc.actual_extra <= extra) {
                            // Zero-cost (+0 op) improvement: allow chaining in next zero-cost sub-pass!
                            if (made_progress && st.zero_cost_depth < 2) {
                                next_zero_cost.push_back(
                                    {std::move(sc.dag), std::move(sc.order), sc.metrics, sc.nhot, st.zero_cost_depth + 1});
                            }
                        } else if (made_progress || pushed_fallback < 2) {
                            if (!made_progress) ++pushed_fallback;
                            if (sc.actual_extra <= max_remat_ops) {
                                layers[sc.actual_extra].push_back(
                                    {std::move(sc.dag), std::move(sc.order), sc.metrics, sc.nhot, 0});
                            }
                        }
                    }
                }
            }
            if (!next_zero_cost.empty() && (!best_res.success || best_res.remat_ops > extra)) {
                layers[extra] = std::move(next_zero_cost);
            } else {
                break;
            }
        }
        // If we already found a valid solution at <= extra, return immediately (minimum remat_ops!)
        if (best_res.success && best_res.remat_ops <= extra) {
            break;
        }
    }

    // Final tightening pass: if best_res succeeded, try wider beam to minimize its peak further!
    if (best_res.success && beam_width >= 128) {
        ScheduleMetrics bm;
        auto bord = run_stage2_beam(best_res.dag, std::min(beam_width, 256),
                                    best_res.metrics.peak, 0.0, true, best_res.order, bm);
        if (is_better_metrics(bm, best_res.metrics)) {
            best_res.metrics = bm;
            best_res.order = std::move(bord);
        }
    }
    return best_res;
}

// -----------------------------------------------------------------------------
// Unified High-Level Compile Entrypoint
// -----------------------------------------------------------------------------
struct CompileConfig {
    int max_regs = 48;
    int stage_limit = 4;       // 1=stage1, 2=stage2, 3=trap, 4=remat
    int beam_width = 256;
    double orig_penalty = 0.0;
    bool minimize_peak = false;
    bool compute_trap = true;
    bool allow_remat = true;
    int max_remat_ops = 12;
    int stage1_restarts = 16;
};

struct CompileOutput {
    bool valid = false;
    int total_instructions = 0;
    int dag_nodes = 0;
    int peak_live = 0;
    int steps_at_peak = 0;
    double mean_live = 0.0;
    int trap_f = 0;
    int trap_r = 0;
    int trap_lb = 0;
    int remat_count = 0;
    int stage_used = 0;  // 1=stage1, 2=stage2, 4=remat, 0=failed
    double elapsed_ms = 0.0;
    std::vector<Instruction> program;
    std::vector<int> best_order;
};

CompileOutput compile_dag_cpp(const CompDAG& input_dag, const CompileConfig& cfg) {
    auto t0 = std::chrono::steady_clock::now();
    CompileOutput out;
    out.dag_nodes = input_dag.N;

    CompDAG g = input_dag;
    if (!g.build_derived()) return out;
    g = g.dce();
    out.dag_nodes = g.N;

    if (g.N == 0) {
        out.valid = pack_and_verify(g, {}, cfg.max_regs, out.program, out.peak_live);
        out.stage_used = 1;
        out.trap_f = out.trap_r = out.trap_lb = g.initial_live;
        auto t1 = std::chrono::steady_clock::now();
        out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return out;
    }

    // ---- Stage 1: Ultra-Fast Heuristics ----
    Stage1Result s1 = run_stage1(g, cfg.max_regs, cfg.minimize_peak, cfg.stage1_restarts);
    std::vector<int> best_order = s1.best_order;
    ScheduleMetrics best_m = s1.best_metrics;
    int stage_used = 1;

    // Optional Stage 3A Trap LB early check (skip beam if Stage 1 already hit Trap LB!)
    TrapResult tr;
    bool trap_computed = false;
    if (cfg.compute_trap && cfg.minimize_peak && best_m.valid) {
        tr = compute_trap_bounds(g);
        trap_computed = true;
    }

    // ---- Stage 2: BitSet Beam Search ----
    bool need_beam = false;
    if (cfg.stage_limit >= 2 && cfg.beam_width > 0 && best_m.valid) {
        if (best_m.peak > cfg.max_regs) {
            need_beam = true;
        } else if (cfg.minimize_peak && (!trap_computed || best_m.peak > tr.max_lb)) {
            need_beam = true;
        }
    }
    if (need_beam) {
        if (cfg.minimize_peak) {
            // Single direct beam run at requested width (no redundant W=128 + W=256 double work!)
            ScheduleMetrics bm;
            auto bord = run_stage2_beam(g, cfg.beam_width, best_m.peak, cfg.orig_penalty,
                                        true, best_order, bm);
            if (is_better_metrics(bm, best_m)) {
                best_m = bm;
                best_order = std::move(bord);
                stage_used = 2;
            }
        } else {
            // Feasibility mode: try fast W=min(128, beam_width) first; escalate if still > max_regs
            int w1 = std::min(128, cfg.beam_width);
            ScheduleMetrics bm;
            auto bord = run_stage2_beam(g, w1, best_m.peak - 1, cfg.orig_penalty,
                                        false, best_order, bm);
            if (is_better_metrics(bm, best_m)) {
                best_m = bm;
                best_order = std::move(bord);
                stage_used = 2;
            }
            if (cfg.beam_width > w1 && best_m.peak > cfg.max_regs) {
                if (cfg.compute_trap && !trap_computed) {
                    tr = compute_trap_bounds(g);
                    trap_computed = true;
                }
                if (!trap_computed || tr.max_lb <= cfg.max_regs) {
                    ScheduleMetrics bm2;
                    auto bord2 = run_stage2_beam(g, cfg.beam_width, best_m.peak - 1,
                                                 cfg.orig_penalty, false, best_order, bm2);
                    if (is_better_metrics(bm2, best_m)) {
                        best_m = bm2;
                        best_order = std::move(bord2);
                        stage_used = 2;
                    }
                }
            }
        }
    }

    // ---- Stage 3A: Trap Lower Bound ----
    if (cfg.compute_trap && !trap_computed && cfg.stage_limit >= 3) {
        tr = compute_trap_bounds(g);
        trap_computed = true;
    }
    if (trap_computed) {
        out.trap_f = tr.forward_lb;
        out.trap_r = tr.reverse_lb;
        out.trap_lb = tr.max_lb;
    }

    // ---- Stage 2.5: Topological Valid-Window Quadratic-Pressure SA (`Sched`) ----
    // Runs only when Beam still > max_regs (and Trap LB allows <= max_regs!) OR minimize_peak > Trap LB.
    bool need_sched_sa = false;
    if (cfg.stage_limit >= 2 && cfg.beam_width > 0 && best_m.valid && g.N > 2) {
        if (best_m.peak > cfg.max_regs) {
            if (!trap_computed || tr.max_lb <= cfg.max_regs) need_sched_sa = true;
        } else if (cfg.minimize_peak && (!trap_computed || best_m.peak > tr.max_lb)) {
            need_sched_sa = true;
        }
    }
    if (need_sched_sa) {
        int sa_iters = (cfg.beam_width >= 256) ? 450000 : ((cfg.beam_width >= 128) ? 250000 : 80000);
        double sa_ms = (cfg.beam_width >= 256) ? 160.0 : ((cfg.beam_width >= 128) ? 80.0 : 25.0);
        ScheduleMetrics sm;
        auto sord = run_stage2_5_sched_sa(
            g, best_order, cfg.max_regs, cfg.minimize_peak,
            trap_computed ? tr.max_lb : 0, sa_iters, sa_ms, sm);
        if (is_better_metrics(sm, best_m)) {
            best_m = sm;
            best_order = std::move(sord);
            stage_used = 2;
        }
    }

    // ---- Emit one-shot program if feasible ----
    if (best_m.valid && best_m.peak <= cfg.max_regs) {
        int pk = 0;
        if (pack_and_verify(g, best_order, cfg.max_regs, out.program, pk)) {
            out.valid = true;
            out.total_instructions = static_cast<int>(out.program.size());
            out.peak_live = pk;
            out.steps_at_peak = best_m.steps_at_peak;
            out.mean_live = static_cast<double>(best_m.sum_live) / std::max(1, g.N);
            out.remat_count = 0;
            out.stage_used = stage_used;
            out.best_order = std::move(best_order);
            auto t1 = std::chrono::steady_clock::now();
            out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return out;
        }
    }

    // ---- Stage 4: Cost-Minimal Selective Rematerialization (+ O(N) Belady Safety Net) ----
    if (cfg.stage_limit >= 4 && cfg.allow_remat && best_m.valid && best_m.peak > cfg.max_regs) {
        // Fast <0.1ms Belady upper bound check (strictly within cfg.max_remat_ops)
        std::vector<Instruction> bel_prog;
        bool bel_ok = belady_best_compile(g, best_order, cfg.max_regs, bel_prog,
                                          std::min(4096, g.N + cfg.max_remat_ops));
        int eff_max_remat = cfg.max_remat_ops;
        bool try_stage4 = (eff_max_remat >= 0);
        if (bel_ok) {
            int bel_remat = static_cast<int>(bel_prog.size()) - g.N;
            if (bel_remat <= 0) {
                out.valid = true;
                out.total_instructions = static_cast<int>(bel_prog.size());
                out.peak_live = cfg.max_regs;
                out.steps_at_peak = 1;
                out.mean_live = static_cast<double>(best_m.sum_live) / std::max(1, g.N);
                out.remat_count = 0;
                out.stage_used = 4;
                out.program = std::move(bel_prog);
                out.best_order = std::move(best_order);
                auto t1 = std::chrono::steady_clock::now();
                out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                return out;
            }
            // When bel_remat == 1, still allow Stage 4 layer 0 (Tier-0 0-op DCE rewires -> rm=0!)
            eff_max_remat = std::min(eff_max_remat, bel_remat - 1);
            try_stage4 = (eff_max_remat >= 0);
        }

        RematResult rr = try_stage4
            ? run_stage4_remat(g, best_order, cfg.max_regs, eff_max_remat, cfg.beam_width)
            : RematResult{};
        if (rr.success) {
            int pk = 0;
            if (pack_and_verify(rr.dag, rr.order, cfg.max_regs, out.program, pk)) {
                out.valid = true;
                out.total_instructions = static_cast<int>(out.program.size());
                out.peak_live = pk;
                out.steps_at_peak = rr.metrics.steps_at_peak;
                out.mean_live = static_cast<double>(rr.metrics.sum_live) / std::max(1, rr.dag.N);
                out.remat_count = out.total_instructions - g.N;
                out.stage_used = 4;
                out.best_order = std::move(rr.order);
                auto t1 = std::chrono::steady_clock::now();
                out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                return out;
            }
        }
        if (bel_ok && static_cast<int>(bel_prog.size()) - g.N <= cfg.max_remat_ops) {
            out.valid = true;
            out.total_instructions = static_cast<int>(bel_prog.size());
            out.peak_live = cfg.max_regs;
            out.steps_at_peak = 1;
            out.mean_live = static_cast<double>(best_m.sum_live) / std::max(1, g.N);
            out.remat_count = std::max(0, out.total_instructions - g.N);
            out.stage_used = 4;
            out.program = std::move(bel_prog);
            out.best_order = std::move(best_order);
            auto t1 = std::chrono::steady_clock::now();
            out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return out;
        }
    }

    // Failed to fit within max_regs (return diagnostics + best one-shot order)
    out.valid = false;
    out.peak_live = best_m.valid ? best_m.peak : -1;
    out.steps_at_peak = best_m.steps_at_peak;
    out.mean_live = best_m.valid ? static_cast<double>(best_m.sum_live) / std::max(1, g.N) : 0.0;
    out.best_order = std::move(best_order);
    auto t1 = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

}  // namespace regc

// =============================================================================
// C ABI for zero-overhead Python ctypes integration!
// All 64-bit signed values fit comfortably in int64_t because value_limit <= 10^18 < 2^63-1 (~9.22e18).
// (Internally converted to __int128 for exact overflow-free arithmetic!)
// =============================================================================
extern "C" {

struct CCompileOptions {
    int max_regs;
    int stage_limit;      // 1=stage1, 2=stage2, 3=trap, 4=remat
    int beam_width;
    double orig_penalty;
    int minimize_peak;    // 0 or 1
    int compute_trap;     // 0 or 1
    int allow_remat;      // 0 or 1
    int max_remat_ops;
    int stage1_restarts;
};

struct CCompileResult {
    int valid;
    int total_instructions;
    int dag_nodes;
    int peak_live;
    int steps_at_peak;
    double mean_live;
    int trap_f;
    int trap_r;
    int trap_lb;
    int remat_count;
    int stage_used;
    double elapsed_ms;
};

// Compile a DAG passed via flat C arrays:
// - sv[0..n_sv-1]: starting values
// - targets[0..n_targets-1]: target values
// - node_val[0..n_nodes-1]: computed node values
// - node_op[0..n_nodes-1]: char '+', '-', '*', '/'
// - node_left[0..n_nodes-1], node_right[0..n_nodes-1]: unified IDs (0..n_sv-1 = roots, n_sv..n_sv+n_nodes-1 = computed)
// - node_orig_pos[0..n_nodes-1]: preferred order indices (nullable)
// Output buffers (caller-allocated, capacity >= max_out_instrs):
// - out_op, out_i, out_j, out_d: emitted register instructions
// - out_order (nullable, capacity >= n_nodes): best one-shot schedule node IDs (0..n_nodes-1 relative to computed)
int regc_compile_dag(
    int n_sv, const int64_t* sv,
    int n_targets, const int64_t* targets,
    int64_t value_limit,
    int n_nodes,
    const int64_t* node_val,
    const char* node_op,
    const int* node_left,
    const int* node_right,
    const int* node_orig_pos,
    const CCompileOptions* opts,
    int max_out_instrs,
    char* out_op,
    int* out_i,
    int* out_j,
    int* out_d,
    int* out_order,
    CCompileResult* res_out
) {
    if (!opts || !res_out) return -1;
    regc::CompDAG g;
    g.num_roots = n_sv;
    g.N = n_nodes;
    g.max_regs = opts->max_regs;
    g.value_limit = static_cast<regc::i128>(value_limit);
    g.targets.reserve(n_targets);
    for (int i = 0; i < n_targets; ++i) g.targets.push_back(static_cast<regc::i128>(targets[i]));
    std::sort(g.targets.begin(), g.targets.end());
    g.targets.erase(std::unique(g.targets.begin(), g.targets.end()), g.targets.end());

    g.val.resize(n_sv + n_nodes);
    g.op.resize(n_sv + n_nodes, 0);
    g.left.resize(n_sv + n_nodes, -1);
    g.right.resize(n_sv + n_nodes, -1);
    for (int r = 0; r < n_sv; ++r) g.val[r] = static_cast<regc::i128>(sv[r]);
    for (int i = 0; i < n_nodes; ++i) {
        int u = n_sv + i;
        g.val[u] = static_cast<regc::i128>(node_val[i]);
        g.op[u] = node_op[i];
        g.left[u] = node_left[i];
        g.right[u] = node_right[i];
    }
    g.orig_pos.resize(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        g.orig_pos[i] = node_orig_pos ? node_orig_pos[i] : i;
    }

    regc::CompileConfig cfg;
    cfg.max_regs = opts->max_regs;
    cfg.stage_limit = opts->stage_limit;
    cfg.beam_width = opts->beam_width;
    cfg.orig_penalty = opts->orig_penalty;
    cfg.minimize_peak = (opts->minimize_peak != 0);
    cfg.compute_trap = (opts->compute_trap != 0);
    cfg.allow_remat = (opts->allow_remat != 0);
    cfg.max_remat_ops = opts->max_remat_ops;
    cfg.stage1_restarts = opts->stage1_restarts;

    regc::CompileOutput out = regc::compile_dag_cpp(g, cfg);
    res_out->valid = out.valid ? 1 : 0;
    res_out->total_instructions = out.total_instructions;
    res_out->dag_nodes = out.dag_nodes;
    res_out->peak_live = out.peak_live;
    res_out->steps_at_peak = out.steps_at_peak;
    res_out->mean_live = out.mean_live;
    res_out->trap_f = out.trap_f;
    res_out->trap_r = out.trap_r;
    res_out->trap_lb = out.trap_lb;
    res_out->remat_count = out.remat_count;
    res_out->stage_used = out.stage_used;
    res_out->elapsed_ms = out.elapsed_ms;

    if (out.valid && static_cast<int>(out.program.size()) <= max_out_instrs) {
        for (size_t k = 0; k < out.program.size(); ++k) {
            out_op[k] = out.program[k].op;
            out_i[k] = out.program[k].i;
            out_j[k] = out.program[k].j;
            out_d[k] = out.program[k].d;
        }
    } else if (out.valid) {
        res_out->valid = 0;
        return -2;
    }
    if (out_order && !out.best_order.empty()) {
        // Strictly bound by caller's documented capacity `n_nodes` (and `max_out_instrs`) to prevent heap overflow (#518)
        int lim = std::min(static_cast<int>(out.best_order.size()), std::min(n_nodes, max_out_instrs));
        for (int k = 0; k < lim; ++k) out_order[k] = out.best_order[k] - n_sv;
    }
    return 0;
}

int regc_trap_bounds(
    int n_sv, const int64_t* sv,
    int n_targets, const int64_t* targets,
    int64_t value_limit,
    int n_nodes,
    const int64_t* node_val,
    const char* node_op,
    const int* node_left,
    const int* node_right,
    int* out_f, int* out_r, int* out_max, double* out_ms
) {
    regc::CompDAG g;
    g.num_roots = n_sv;
    g.N = n_nodes;
    g.value_limit = static_cast<regc::i128>(value_limit);
    for (int i = 0; i < n_targets; ++i) g.targets.push_back(static_cast<regc::i128>(targets[i]));
    g.val.resize(n_sv + n_nodes);
    g.op.resize(n_sv + n_nodes, 0);
    g.left.resize(n_sv + n_nodes, -1);
    g.right.resize(n_sv + n_nodes, -1);
    for (int r = 0; r < n_sv; ++r) g.val[r] = static_cast<regc::i128>(sv[r]);
    for (int i = 0; i < n_nodes; ++i) {
        int u = n_sv + i;
        g.val[u] = static_cast<regc::i128>(node_val[i]);
        g.op[u] = node_op[i];
        g.left[u] = node_left[i];
        g.right[u] = node_right[i];
    }
    if (!g.build_derived()) return -1;
    regc::TrapResult tr = regc::compute_trap_bounds(g);
    if (out_f) *out_f = tr.forward_lb;
    if (out_r) *out_r = tr.reverse_lb;
    if (out_max) *out_max = tr.max_lb;
    if (out_ms) *out_ms = tr.elapsed_ms;
    return 0;
}

// Fast O(N) (<0.1ms) Belady physical-length oracle (returns verified 48r instruction count, or -1)
int regc_belady_phys_len(
    int n_sv, const int64_t* sv,
    int n_targets, const int64_t* targets,
    int64_t value_limit,
    int max_regs,
    int n_nodes,
    const int64_t* node_val,
    const char* node_op,
    const int* node_left,
    const int* node_right,
    const int* node_orig_pos,
    int max_out_instrs,
    char* out_op,
    int* out_i,
    int* out_j,
    int* out_d
) {
    regc::CompDAG g;
    g.num_roots = n_sv;
    g.N = n_nodes;
    g.max_regs = max_regs;
    g.value_limit = static_cast<regc::i128>(value_limit);
    g.targets.reserve(n_targets);
    for (int i = 0; i < n_targets; ++i) g.targets.push_back(static_cast<regc::i128>(targets[i]));
    std::sort(g.targets.begin(), g.targets.end());
    g.targets.erase(std::unique(g.targets.begin(), g.targets.end()), g.targets.end());
    g.val.resize(n_sv + n_nodes);
    g.op.resize(n_sv + n_nodes, 0);
    g.left.resize(n_sv + n_nodes, -1);
    g.right.resize(n_sv + n_nodes, -1);
    for (int r = 0; r < n_sv; ++r) g.val[r] = static_cast<regc::i128>(sv[r]);
    for (int i = 0; i < n_nodes; ++i) {
        int u = n_sv + i;
        g.val[u] = static_cast<regc::i128>(node_val[i]);
        g.op[u] = node_op[i];
        g.left[u] = node_left[i];
        g.right[u] = node_right[i];
    }
    g.orig_pos.resize(n_nodes);
    for (int i = 0; i < n_nodes; ++i) g.orig_pos[i] = node_orig_pos ? node_orig_pos[i] : i;
    if (!g.build_derived()) return -1;
    g = g.dce();
    if (g.N == 0) return 0;

    // Quick Stage-1 best order (0 random restarts, <0.05ms) + input topo order
    regc::Stage1Result s1 = regc::run_stage1(g, max_regs, false, 0);
    std::vector<regc::Instruction> best_p;
    bool ok = false;
    if (s1.best_metrics.valid && s1.best_metrics.peak <= max_regs) {
        int pk = 0;
        if (regc::pack_and_verify(g, s1.best_order, max_regs, best_p, pk)) ok = true;
    }
    if (!ok) {
        if (s1.best_metrics.valid) {
            ok = regc::belady_best_compile(g, s1.best_order, max_regs, best_p, 4096);
        }
        std::vector<regc::Instruction> p_topo;
        int cap = ok ? static_cast<int>(best_p.size()) - 1 : 4096;
        if (cap >= g.N && regc::belady_best_compile(g, g.topo_order, max_regs, p_topo, cap)) {
            best_p = std::move(p_topo);
            ok = true;
        }
    }
    if (!ok) return -1;
    int plen = static_cast<int>(best_p.size());
    if (out_op && out_i && out_j && out_d && plen <= max_out_instrs) {
        for (int k = 0; k < plen; ++k) {
            out_op[k] = best_p[k].op;
            out_i[k] = best_p[k].i;
            out_j[k] = best_p[k].j;
            out_d[k] = best_p[k].d;
        }
    }
    return plen;
}

}  // extern "C"

#ifdef REG_COMPILER_CLI
// =============================================================================
// Standalone CLI for benchmarking & direct DAG compilation from stdin/files
// =============================================================================
int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    if (argc >= 2 && std::string(argv[1]) == "--help") {
        std::cout << "Usage: reg_compiler [--beam W] [--regs R] [--remat-max K] [--min-peak]\n"
                  << "Reads DAG spec from stdin:\n"
                  << "  n_sv n_targets value_limit n_nodes\n"
                  << "  sv_0 ... sv_{n_sv-1}\n"
                  << "  tg_0 ... tg_{n_targets-1}\n"
                  << "  (n_nodes lines): op left_id right_id val [orig_pos]\n"
                  << "Outputs JSON result.\n";
        return 0;
    }

    regc::CompileConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--beam" && i + 1 < argc) cfg.beam_width = std::stoi(argv[++i]);
        else if (a == "--regs" && i + 1 < argc) cfg.max_regs = std::stoi(argv[++i]);
        else if (a == "--remat-max" && i + 1 < argc) cfg.max_remat_ops = std::stoi(argv[++i]);
        else if (a == "--stage" && i + 1 < argc) cfg.stage_limit = std::stoi(argv[++i]);
        else if (a == "--min-peak") cfg.minimize_peak = true;
        else if (a == "--no-remat") cfg.allow_remat = false;
        else if (a == "--no-trap") cfg.compute_trap = false;
    }

    int n_sv = 0, n_tg = 0, n_nodes = 0;
    long long vl = 0;
    if (!(std::cin >> n_sv >> n_tg >> vl >> n_nodes)) {
        std::cerr << "Failed reading DAG header from stdin.\n";
        return 1;
    }
    regc::CompDAG g;
    g.num_roots = n_sv;
    g.N = n_nodes;
    g.max_regs = cfg.max_regs;
    g.value_limit = static_cast<regc::i128>(vl);
    g.val.resize(n_sv + n_nodes);
    g.op.resize(n_sv + n_nodes, 0);
    g.left.resize(n_sv + n_nodes, -1);
    g.right.resize(n_sv + n_nodes, -1);
    g.orig_pos.resize(n_nodes);

    for (int r = 0; r < n_sv; ++r) {
        long long v;
        std::cin >> v;
        g.val[r] = static_cast<regc::i128>(v);
    }
    g.targets.resize(n_tg);
    for (int t = 0; t < n_tg; ++t) {
        long long v;
        std::cin >> v;
        g.targets[t] = static_cast<regc::i128>(v);
    }
    for (int i = 0; i < n_nodes; ++i) {
        std::string ops;
        int la, lb;
        long long v;
        std::cin >> ops >> la >> lb >> v;
        int u = n_sv + i;
        g.op[u] = ops[0];
        g.left[u] = la;
        g.right[u] = lb;
        g.val[u] = static_cast<regc::i128>(v);
        g.orig_pos[i] = i;
    }

    auto out = regc::compile_dag_cpp(g, cfg);
    std::cout << "{\"valid\":" << (out.valid ? "true" : "false")
              << ",\"total_instructions\":" << out.total_instructions
              << ",\"dag_nodes\":" << out.dag_nodes
              << ",\"peak_live\":" << out.peak_live
              << ",\"trap_f\":" << out.trap_f
              << ",\"trap_r\":" << out.trap_r
              << ",\"trap_lb\":" << out.trap_lb
              << ",\"remat_count\":" << out.remat_count
              << ",\"stage_used\":" << out.stage_used
              << ",\"elapsed_ms\":" << out.elapsed_ms
              << ",\"program\":[";
    for (size_t k = 0; k < out.program.size(); ++k) {
        if (k) std::cout << ",";
        std::cout << "[\"" << out.program[k].op << "\","
                  << out.program[k].i << ","
                  << out.program[k].j << ","
                  << out.program[k].d << "]";
    }
    std::cout << "]}\n";
    return out.valid ? 0 : 2;
}
#endif

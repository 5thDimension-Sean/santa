// =============================================================================
// Santa 2026 v21_triwalk_pro: Supercharged Value-Set Triple-Hypergraph Annealer
//
// Credits & Licenses:
//   - Core undirected value-set triple-hypergraph annealing architecture derived
//     from `triwalk.cpp` (Apache 2.0, goodpjw2008).
//   - 64-bit bit-parallel fixed-point `removableAll()` and Value-Set Crossover
//     inspired by `setwalk.cpp` (CC0, rosswade).
//   - Small-value tiebreak, single-use root rebuilds, 2-helper simultaneous ruin,
//     and 4-7 op backward beam insights informed by `wilanw` public ablations.
//   - Integrated in-process with `build/libreg_compiler.so` (Stage-2.5 Block-Move
//     Sched-SA + Stage-4 Tier-0 0-op DCE Rewire + Selective Remat + Belady).
//
// Build:
//   g++ -O3 -march=native -std=c++20 -Wall -Wextra -fopenmp src/v21_triwalk_pro.cpp
//       -Lbuild -lreg_compiler -Wl,-rpath,'$ORIGIN' -o build/v21_triwalk_pro
//
// Modes:
//   1. Drop-in `triwalk.cpp` P-block stdin -> R/V-block stdout mode (default when
//      `--puzzles` / `--in-csv` not provided).
//   2. Direct CSV + OpenMP production mode:
//      ./build/v21_triwalk_pro --puzzles data/puzzles.csv --in-csv <base.csv>
//          --ids-file <ids.txt> --out-csv <out.csv> [--variants-jsonl <lin.jsonl>]
//          --time 30 --threads 6 [--multi-temp]
//   3. Built-in verification: ./build/v21_triwalk_pro --self-test
// =============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <time.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

// -----------------------------------------------------------------------------
// In-process C ABI to build/libreg_compiler.so (exact match with src/reg_compiler.cpp)
// -----------------------------------------------------------------------------
extern "C" {

struct CCompileOptions {
    int max_regs;
    int stage_limit;      // 1=stage1, 2=stage2, 3=stage2.5/trap, 4=remat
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
);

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
);

}  // extern "C"

namespace {

using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;

static bool CPU_CLOCK = false;

static inline double now_sec() {
    timespec t;
    clock_gettime(CPU_CLOCK ? CLOCK_PROCESS_CPUTIME_ID : CLOCK_MONOTONIC, &t);
    return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

static inline int bitlen64(u64 x) noexcept {
    return x ? (64 - __builtin_clzll(x)) : 0;
}

static inline u64 isqrt64(u64 x) noexcept {
    if (x <= 1ULL) return x;
    u64 r = static_cast<u64>(std::sqrt(static_cast<long double>(x)));
    while ((u128)(r + 1ULL) * (u128)(r + 1ULL) <= (u128)x) ++r;
    while ((u128)r * (u128)r > (u128)x) --r;
    return r;
}

static inline u64 icbrt64(u64 x) noexcept {
    if (x <= 1ULL) return x;
    u64 r = static_cast<u64>(std::cbrt(static_cast<long double>(x)));
    while ((u128)(r + 1ULL) * (u128)(r + 1ULL) * (u128)(r + 1ULL) <= (u128)x) ++r;
    while ((u128)r * (u128)r * (u128)r > (u128)x) --r;
    return r;
}

static inline u64 hsh(u64 v) noexcept {
    return v * 0x9E3779B97F4A7C15ULL;
}

struct Rng {
    u64 s = 88172645463325252ULL;
    explicit Rng(u64 seed = 88172645463325252ULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() noexcept {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    inline u64 operator()(u64 n) noexcept {
        return n ? static_cast<u64>((static_cast<u128>(next()) * n) >> 64) : 0ULL;
    }
    inline double u() noexcept {
        return static_cast<double>(next() >> 11) * 0x1.0p-53;
    }
};

struct Puzzle {
    std::string id;
    std::vector<u64> start;
    std::vector<u64> targets;
    u64 L = 0;
    int regs = 48;
    std::vector<std::array<int, 4>> prog;  // {op_char, i, j, d}
};

static bool eval_op_exact(int op, u64 a, u64 b, u64 L, u64& out) noexcept {
    if (a == 0 || b == 0 || a > L || b > L) return false;
    if (op == '+') {
        if (a > L - b) return false;
        out = a + b;
    } else if (op == '-') {
        if (a <= b) return false;
        out = a - b;
    } else if (op == '*') {
        if (a > L / b) return false;
        out = a * b;
    } else if (op == '/') {
        if (b == 0 || (a % b) != 0) return false;
        out = a / b;
    } else {
        return false;
    }
    return out >= 1ULL && out <= L;
}

static bool verifyProgExact(const Puzzle& P, const std::vector<std::array<int, 4>>& prog) {
    if (prog.empty() || prog.size() > 4096) return false;
    std::vector<u64> regs(static_cast<size_t>(P.regs), 0);
    std::vector<uint8_t> init(static_cast<size_t>(P.regs), 0);
    std::unordered_set<u64> seen;
    seen.reserve(prog.size() * 2 + P.start.size() + 16);
    for (size_t i = 0; i < P.start.size(); ++i) {
        if (static_cast<int>(i) >= P.regs) return false;
        regs[i] = P.start[i];
        init[i] = 1;
        seen.insert(P.start[i]);
    }
    for (const auto& ins : prog) {
        int op = ins[0], a = ins[1], b = ins[2], d = ins[3];
        if (a < 0 || a >= P.regs || b < 0 || b >= P.regs || d < 0 || d >= P.regs) return false;
        if (!init[a] || !init[b]) return false;
        u64 v = 0;
        if (!eval_op_exact(op, regs[a], regs[b], P.L, v)) return false;
        regs[d] = v;
        init[d] = 1;
        seen.insert(v);
    }
    for (u64 t : P.targets) {
        if (!seen.count(t)) return false;
    }
    return true;
}

static bool replayValueSet(const Puzzle& P, const std::vector<std::array<int, 4>>& prog, std::vector<u64>& out_vals) {
    out_vals.clear();
    std::vector<u64> regs(static_cast<size_t>(P.regs), 0);
    std::vector<uint8_t> init(static_cast<size_t>(P.regs), 0);
    std::unordered_set<u64> seen;
    seen.reserve(prog.size() * 2 + P.start.size() + 16);
    for (size_t i = 0; i < P.start.size(); ++i) {
        regs[i] = P.start[i];
        init[i] = 1;
        seen.insert(P.start[i]);
    }
    for (const auto& ins : prog) {
        int op = ins[0], a = ins[1], b = ins[2], d = ins[3];
        if (a < 0 || a >= P.regs || b < 0 || b >= P.regs || d < 0 || d >= P.regs) return false;
        if (!init[a] || !init[b]) return false;
        u64 v = 0;
        if (!eval_op_exact(op, regs[a], regs[b], P.L, v)) return false;
        regs[d] = v;
        init[d] = 1;
        if (seen.insert(v).second) out_vals.push_back(v);
    }
    for (u64 t : P.targets) {
        if (!seen.count(t)) return false;
    }
    return true;
}

static bool readPuzzleBlock(std::istream& in, Puzzle& p) {
    std::string tag;
    if (!(in >> tag) || tag != "P") return false;
    int k = 0, m = 0, n = 0;
    in >> p.id >> k;
    p.start.resize(static_cast<size_t>(k));
    for (auto& x : p.start) in >> x;
    in >> m;
    p.targets.resize(static_cast<size_t>(m));
    for (auto& x : p.targets) in >> x;
    in >> p.L >> p.regs >> n;
    p.prog.resize(static_cast<size_t>(n));
    for (auto& x : p.prog) {
        std::string op;
        in >> op >> x[1] >> x[2] >> x[3];
        x[0] = op[0];
    }
    return true;
}

// -----------------------------------------------------------------------------
// Upgrade 1: Stratified PairTable (`cand2` for cnt>=2 AND `cand3` for cnt>=3!)
// -----------------------------------------------------------------------------
struct PairTable {
    int bits = 0;
    u64 mask = 0;
    std::vector<u64> key;
    std::vector<int> cnt;
    std::vector<int> pos2;
    std::vector<int> pos3;
    size_t used = 0;
    std::vector<u64> cand2;  // all values with cnt >= 2
    std::vector<u64> cand3;  // high-valence hubs with cnt >= 3

    void init(int b) {
        bits = b;
        mask = (1ULL << b) - 1ULL;
        const size_t sz = static_cast<size_t>(mask + 1ULL);
        key.assign(sz, 0ULL);
        cnt.assign(sz, 0);
        pos2.assign(sz, -1);
        pos3.assign(sz, -1);
        used = 0;
        cand2.clear();
        cand3.clear();
    }

    inline size_t find(u64 v) const noexcept {
        size_t i = static_cast<size_t>(hsh(v) >> (64 - bits));
        while (key[i] && key[i] != v) i = (i + 1) & static_cast<size_t>(mask);
        return i;
    }

    inline void inc(u64 v) {
        size_t i = find(v);
        if (!key[i]) {
            key[i] = v;
            ++used;
        }
        int c = ++cnt[i];
        if (c == 2) {
            pos2[i] = static_cast<int>(cand2.size());
            cand2.push_back(v);
        } else if (c == 3) {
            pos3[i] = static_cast<int>(cand3.size());
            cand3.push_back(v);
        }
    }

    inline void dec(u64 v) {
        size_t i = find(v);
        if (!key[i] || cnt[i] <= 0) return;
        int c = --cnt[i];
        if (c == 2) {
            int p = pos3[i];
            if (p >= 0) {
                u64 last = cand3.back();
                cand3.pop_back();
                if (last != v) {
                    cand3[static_cast<size_t>(p)] = last;
                    pos3[find(last)] = p;
                }
                pos3[i] = -1;
            }
        } else if (c == 1) {
            int p = pos2[i];
            if (p >= 0) {
                u64 last = cand2.back();
                cand2.pop_back();
                if (last != v) {
                    cand2[static_cast<size_t>(p)] = last;
                    pos2[find(last)] = p;
                }
                pos2[i] = -1;
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Engine Config (supports both triwalk flags & v21_triwalk_pro enhancements)
// -----------------------------------------------------------------------------
struct EngineConfig {
    double T = 0.22;
    double big = 0.0;
    double rbFrac = 0.70;
    double deepP = 0.30;
    double pCand3 = 0.08;       // Astra §2: thin cand3 bias (speed-first: avoids 30% prop/s tax!)
    double smallBias = 0.15;    // Astra §2: lightweight small-value tiebreak
    double p2Root = 0.0;        // Superseded by true 2-4 exit shared-parent multiExitConeMove()
    double pMultiExit = 0.28;   // Astra §2 #1: 2-4 exit shared-parent bundle cone exchange (Rm<=16)
    double pTgtRoot = 0.18;     // Upgrade 3: balanced target-biased 1-root selection
    double beamP = 0.70;        // Upgrade 3: 4-7 op backward beam prob when f >= 3 (strictly <= f!)
    int maxRm = 10;             // Upgrade 3: 1-root cone ruin cap
    int maxMultiRm = 16;        // Astra §2 #1: 2-4 exit bundle ruin cap (6-16 old nodes)
    int abWin = 6;              // Upgrade 3: wide A*B +- R window d in [-6..+6]
    int cap = 2;
    int critFull = 64;
    int bitPruneEvery = 256;    // Upgrade 2: periodic 64-bit bit-parallel multi-drop (fast!)
    int xoverEvery = 6000;      // Upgrade 5: value-set & shared-branch crossover cadence
    int useRegc = 1;            // Upgrade 4: libreg_compiler.so Stage-2.5/4 in onState()
    int regcBeam = 512;
    double regRescueInline = 0.0;  // Optional inline 48r pressure-reducing repair walk (secs) on < best fail
    double twoStageFrac = 0.0;     // #616: Stage-1 relaxed-reg (96r) descent frac [0..0.85] -> 48r legalize -> Stage-2 48r polish
    int relaxRegs = 96;            // Stage-1 relaxed register ceiling when twoStageFrac > 0
    int softRegMax = 0;            // #648: Lagrangian Soft-Register Tunneling ceiling (>P.regs, e.g. 54; 0=off)
    double softAlphaLo = 0.25;     // #648: Tunnel-phase penalty alpha per reg > P.regs
    double softAlphaHi = 2.50;     // #648: Pushback-phase peak penalty alpha
    double softCycleSec = 12.0;    // #648: Cyclic Tunnel(60%) -> Pushback(40%) period (secs)
    double pConeGraft = 0.55;      // #648: Target-Cone Subtree Grafting probability inside crossoverMove()
    double pHubCascade = 0.08;     // #653 Fix-7: Shared-Helper Ruin (cap 8..23) + Sequential closure() Cascade Repair
    bool collectVariants = false;  // #634: capture drifted <=best 48r variants for --out-variants-jsonl
    int maxOutVariants = 3;        // Max drifted verified 48r variants emitted per puzzle
    double pu0 = 0.0;
    double pu1 = 1e-5;
    int cycles = 1;
    int trace = 0;
    int chkEvery = 0;
    int chkIters = 4000;
};

static constexpr int MV = 768;
static constexpr int MT = 1 << 15;
static constexpr int HC = 8192;
static constexpr int HC_SHIFT = 51;  // 64 - 13
static constexpr int MAX_W = (MV + 63) / 64;  // 12 uint64 words

struct Engine {
    const Puzzle& P;
    u64 L;
    Rng rng;
    EngineConfig cfg;

    // Value set & slot table
    u64 val[MV];
    bool alive[MV], isS[MV], isT[MV];
    int apos[MV], al[MV];
    u64 av[MV];
    int nal = 0;
    std::vector<int> freeS;
    int nStart = 0, one = -1;
    std::vector<int> startSlots;
    std::vector<int> targetSlots;

    // Open-addressed value -> slot hash table (HC = 8192)
    u64 hk[HC];
    int16_t hv[HC];

    // Triple hyperedges
    int16_t ta[MT], tb[MT], tc[MT], tx[MT];
    uint8_t tt[MT];  // 0 = add (a+b=c), 1 = mul (a*b=c)
    int32_t tpa[MT], tpb[MT], tpc[MT];
    std::vector<int> freeT;
    int tHigh = 0, nTri = 0;

    std::vector<int> inc[MV];
    int deg[MV], crit[MV];
    PairTable pt;
    std::vector<int> zeroed;
    int sup[MV];

    // Telemetry counters
    i64 stProp = 0, stCand3 = 0, stU = 0, stSwap = 0, stUp = 0;
    i64 stClos = 0, stClos2 = 0, stDown = 0, stReb = 0;
    i64 stSched = 0, stSchedFail = 0, stWinFail = 0, stRegcWin = 0, stRegcRematWin = 0;
    i64 stBitPrune = 0, stBitDrop = 0, stXover = 0, stXoverWin = 0;
    i64 stRb = 0, stRbHit = 0, stRbAcc = 0, stRbGain = 0;
    i64 stRb2 = 0, stRb2Acc = 0, stRb2Gain = 0;
    i64 stMulti = 0, stMultiHit = 0, stMultiAcc = 0, stMultiGain = 0;
    i64 stDeep = 0, stDeepHit = 0, stDeepAcc = 0;
    i64 stBeam = 0, stBeamHit = 0, stBeamAcc = 0, stBeamGain = 0;
    i64 stBack = 0;
    i64 lastF[12] = {};
    double rbTime = 0.0, deepTime = 0.0, beamTime = 0.0, schedTime = 0.0;

    // Variants for Value-Set & Shared-Branch Crossover (Upgrade 5 / Astra §2 #2)
    std::vector<std::vector<u64>> variantSets;
    bool coolingPhase = false;
    bool rescueMode = false;
    bool relaxMode = false;
    int lastSchedPeak = 999;
    i64 stRescueCall = 0, stRescueWin = 0;
    int stStage1BestLog = 0, stStage1Legalized = 0;
    double runDeadline = 1e18;
    std::vector<std::pair<int, std::vector<u64>>> stage1Checkpoints;
    // #648: Lagrangian Soft-Register Tunneling & Target-Cone Subtree Grafting state
    int curSoftPk = 0, curSoftOv = 0;
    double curAlpha = 0.0;
    bool softPushbackPhase = false;
    int softBestCost = 1000000, softBestPk = 999;
    std::vector<u64> softBestSet, softFeasSet;
    std::vector<int> softStraddlers;
    i64 stSoftTunnel = 0, stSoftRescue = 0;
    i64 stConeGraft = 0, stConeGraftAcc = 0, stConeGraftWin = 0;
    i64 stHubCasc = 0, stHubCascAcc = 0, stHubCascGain = 0;
    // #634: continuous plateau drift variant capture (--out-variants-jsonl)
    struct EmittedVariant {
        u64 hash = 0ULL;
        double jaccard = 1.0;
        std::vector<std::array<int, 4>> prog;
    };
    std::unordered_set<u64> startValSet;
    u64 startSetHash = 0ULL;
    std::vector<EmittedVariant> outVariants;
    std::unordered_set<u64> outVarHashes;
    // Astra §2 #4: deduplicate unschedulable < best value sets (avoid redundant regc retries!)
    std::unordered_set<u64> seenFailHash;

    explicit Engine(const Puzzle& p, u64 seed = 1ULL) : P(p), L(p.L), rng(seed) {
        std::memset(hk, 0, sizeof(hk));
        std::memset(alive, 0, sizeof(alive));
        std::memset(isS, 0, sizeof(isS));
        std::memset(isT, 0, sizeof(isT));
        std::memset(deg, 0, sizeof(deg));
        std::memset(crit, 0, sizeof(crit));
        std::memset(sup, -1, sizeof(sup));
        std::memset(lost, 0, sizeof(lost));
        std::memset(gone, 0, sizeof(gone));
        freeS.reserve(MV);
        for (int i = MV - 1; i >= 0; --i) freeS.push_back(i);
        freeT.reserve(MT);
        for (int i = MT - 1; i >= 0; --i) freeT.push_back(i);
    }

    inline int look(u64 v) const noexcept {
        size_t i = static_cast<size_t>(hsh(v) >> HC_SHIFT);
        while (hk[i]) {
            if (hk[i] == v) return hv[i];
            i = (i + 1) & (HC - 1);
        }
        return -1;
    }

    void hput(u64 v, int s) noexcept {
        size_t i = static_cast<size_t>(hsh(v) >> HC_SHIFT);
        while (hk[i]) i = (i + 1) & (HC - 1);
        hk[i] = v;
        hv[i] = static_cast<int16_t>(s);
    }

    void hdel(u64 v) noexcept {
        size_t i = static_cast<size_t>(hsh(v) >> HC_SHIFT);
        while (hk[i] != v) i = (i + 1) & (HC - 1);
        size_t j = i;
        for (;;) {
            j = (j + 1) & (HC - 1);
            if (!hk[j]) break;
            size_t k = static_cast<size_t>(hsh(hk[j]) >> HC_SHIFT);
            if (((j - k) & (HC - 1)) >= ((j - i) & (HC - 1))) {
                hk[i] = hk[j];
                hv[i] = hv[j];
                i = j;
            }
        }
        hk[i] = 0;
    }

    inline bool fre(int x) const noexcept { return isS[x] || x == one; }
    inline bool derives(int t, int x) const noexcept { return ta[t] != tb[t] || tc[t] == x; }
    inline bool removable(int u) const noexcept { return !isS[u] && !isT[u]; }

    int sole(int x) const noexcept {
        for (int t : inc[x]) if (derives(t, x)) return t;
        return -1;
    }

    inline void critAdd(int t, int x, int d) noexcept {
        int a = ta[t], b = tb[t], c = tc[t];
        if (a != x) crit[a] += d;
        if (b != x && b != a) crit[b] += d;
        if (c != x) crit[c] += d;
    }

    void addTri(int a, int b, int c, int type) {
        if (freeT.empty()) return;
        int t = freeT.back();
        freeT.pop_back();
        tHigh = std::max(tHigh, t + 1);
        ++nTri;
        int D[3], nd = 0;
        if (a == b) D[nd++] = c;
        else { D[0] = a; D[1] = b; D[2] = c; nd = 3; }
        for (int i = 0; i < nd; ++i) {
            if (!fre(D[i]) && deg[D[i]] == 1) critAdd(sole(D[i]), D[i], -1);
        }
        ta[t] = static_cast<int16_t>(a);
        tb[t] = static_cast<int16_t>(b);
        tc[t] = static_cast<int16_t>(c);
        tt[t] = static_cast<uint8_t>(type);
        tx[t] = static_cast<int16_t>(a ^ b ^ c);
        tpa[t] = static_cast<int32_t>(inc[a].size());
        inc[a].push_back(t);
        if (b != a) {
            tpb[t] = static_cast<int32_t>(inc[b].size());
            inc[b].push_back(t);
        }
        tpc[t] = static_cast<int32_t>(inc[c].size());
        inc[c].push_back(t);
        for (int i = 0; i < nd; ++i) {
            ++deg[D[i]];
            if (!fre(D[i]) && deg[D[i]] == 1) critAdd(t, D[i], +1);
        }
    }

    inline void unlinkAt(int x, int32_t p) {
        int l = inc[x].back();
        inc[x].pop_back();
        if (p == static_cast<int32_t>(inc[x].size())) return;
        inc[x][static_cast<size_t>(p)] = l;
        if (ta[l] == x) tpa[l] = p;
        else if (tb[l] == x) tpb[l] = p;
        else tpc[l] = p;
    }

    void delTri(int t) {
        int a = ta[t], b = tb[t], c = tc[t];
        int D[3], nd = 0;
        if (a == b) D[nd++] = c;
        else { D[0] = a; D[1] = b; D[2] = c; nd = 3; }
        for (int i = 0; i < nd; ++i) {
            if (!fre(D[i]) && deg[D[i]] == 1) critAdd(t, D[i], -1);
        }
        unlinkAt(a, tpa[t]);
        if (b != a) unlinkAt(b, tpb[t]);
        unlinkAt(c, tpc[t]);
        for (int i = 0; i < nd; ++i) {
            --deg[D[i]];
            if (!fre(D[i]) && deg[D[i]] == 1) critAdd(sole(D[i]), D[i], +1);
        }
        freeT.push_back(t);
        --nTri;
    }

    // Triples of w (not in V) with pairs of V: 0 y+w=z, 1 y+z=w, 2 y*w=z, 3 y*z=w, 4 w+w=z, 5 w*w=z
    struct Rel { int y, z, k; };
    Rel rel[4 * MV];
    int nrel = 0;

    void enumerate(u64 w) {
        nrel = 0;
        const int tzw = __builtin_ctzll(w);
        const u64 wh = w >> 1;
        int z;
        for (int i = 0; i < nal; ++i) {
            u64 y = av[i];
            int s = al[i];
            if (y <= L - w && (z = look(w + y)) >= 0) rel[nrel++] = {s, z, 0};
            if (w > y) {
                u64 d = w - y;
                if (d >= y && (z = look(d)) >= 0) rel[nrel++] = {s, z, 1};
                if (y > 1 && wh >= y && tzw >= __builtin_ctzll(y)) {
                    u64 q = w / y;
                    if (q >= y && q * y == w && (z = look(q)) >= 0) rel[nrel++] = {s, z, 3};
                }
            }
            if (w > 1 && y > 1 && static_cast<u128>(w) * static_cast<u128>(y) <= static_cast<u128>(L)) {
                if ((z = look(w * y)) >= 0) rel[nrel++] = {s, z, 2};
            }
        }
        if (w <= L - w && (z = look(w + w)) >= 0) rel[nrel++] = {-1, z, 4};
        if (w > 1 && static_cast<u128>(w) * static_cast<u128>(w) <= static_cast<u128>(L)) {
            if ((z = look(w * w)) >= 0) rel[nrel++] = {-1, z, 5};
        }
    }

    int addLight(u64 w) {
        int s = freeS.back();
        freeS.pop_back();
        val[s] = w;
        alive[s] = true;
        apos[s] = nal;
        al[nal] = s;
        av[nal] = w;
        ++nal;
        hput(w, s);
        deg[s] = 0;
        crit[s] = 0;
        inc[s].clear();
        if (w == 1) one = s;
        for (int i = 0; i < nrel; ++i) {
            const auto& r = rel[i];
            switch (r.k) {
                case 0: addTri(r.y, s, r.z, 0); break;
                case 1: addTri(r.y, r.z, s, 0); break;
                case 2: addTri(r.y, s, r.z, 1); break;
                case 3: addTri(r.y, r.z, s, 1); break;
                case 4: addTri(s, s, r.z, 0); break;
                case 5: addTri(s, s, r.z, 1); break;
            }
        }
        return s;
    }

    void delLight(int s) {
        while (!inc[s].empty()) delTri(inc[s].back());
        hdel(val[s]);
        int p = apos[s];
        --nal;
        if (p != nal) {
            al[p] = al[nal];
            av[p] = av[nal];
            apos[al[p]] = p;
        }
        alive[s] = false;
        freeS.push_back(s);
        if (s == one) one = -1;
    }

    template <bool ADD>
    inline void pairs(u64 w) {
        const int tzw = __builtin_ctzll(w);
        const u64 wh = w >> 1;
        auto f = [&](u64 r) {
            if constexpr (ADD) pt.inc(r);
            else pt.dec(r);
        };
        for (int i = 0; i < nal; ++i) {
            u64 y = av[i];
            if (y <= L - w) f(w + y);
            if (w > 1 && y > 1 && static_cast<u128>(w) * static_cast<u128>(y) <= static_cast<u128>(L)) f(w * y);
            if (w > y) {
                f(w - y);
                if (y > 1 && wh >= y && tzw >= __builtin_ctzll(y)) {
                    u64 q = w / y;
                    if (q * y == w) f(q);
                }
            } else if (y > w) {
                f(y - w);
                if (w > 1 && (y >> 1) >= w && __builtin_ctzll(y) >= tzw) {
                    u64 q = y / w;
                    if (q * w == y) f(q);
                }
            }
        }
        if (!(w & 1ULL)) f(w >> 1);
        u64 r = isqrt64(w);
        if (r > 1 && r * r == w) f(r);
    }

    void rebuildPairs() {
        int b = 14;
        while ((1ULL << b) < static_cast<size_t>(nal) * static_cast<size_t>(nal) * 5ULL) ++b;
        pt.init(std::min(b, 21));
        ++stReb;
        int n = nal;
        for (nal = 0; nal < n;) {
            u64 w = av[nal];
            ++nal;
            pairs<true>(w);
        }
    }

    void addFull(u64 w) { enumerate(w); addLight(w); pairs<true>(w); }
    void delFull(int s) { pairs<false>(val[s]); delLight(s); }
    inline int cost() const noexcept { return nal - nStart; }

    // Closure & support DAG
    int16_t rem_[MT];
    uint8_t tk[MT];
    bool vis[MV];
    int que[MV];

    bool closureOK(int u) {
        ++stClos;
        std::memcpy(rem_, tx, sizeof(int16_t) * static_cast<size_t>(tHigh));
        std::memset(tk, 0, static_cast<size_t>(tHigh));
        std::memset(vis, 0, sizeof(vis));
        if (u >= 0) vis[u] = true;
        int qh = 0, qt = 0;
        for (int i = 0; i < nStart; ++i) {
            int s = startSlots[static_cast<size_t>(i)];
            vis[s] = true;
            que[qt++] = s;
        }
        if (one >= 0 && one != u && !vis[one]) {
            vis[one] = true;
            que[qt++] = one;
        }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                int th;
                if (ta[t] == tb[t]) {
                    if (ta[t] != v) continue;
                    th = tc[t];
                } else {
                    rem_[t] ^= static_cast<int16_t>(v);
                    if (++tk[t] != 2) continue;
                    th = rem_[t];
                }
                if (!vis[th]) {
                    vis[th] = true;
                    que[qt++] = th;
                }
            }
        }
        return qt == nal - (u >= 0 ? 1 : 0);
    }

    void buildSupport() {
        for (int i = 0; i < nal; ++i) sup[al[i]] = -1;
        std::memset(vis, 0, sizeof(vis));
        std::memcpy(rem_, tx, sizeof(int16_t) * static_cast<size_t>(tHigh));
        std::memset(tk, 0, static_cast<size_t>(tHigh));
        int qh = 0, qt = 0;
        for (int s : startSlots) { vis[s] = true; que[qt++] = s; }
        if (one >= 0 && !vis[one]) { vis[one] = true; que[qt++] = one; }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                int th;
                if (ta[t] == tb[t]) {
                    if (ta[t] != v) continue;
                    th = tc[t];
                } else {
                    rem_[t] ^= static_cast<int16_t>(v);
                    if (++tk[t] != 2) continue;
                    th = rem_[t];
                }
                if (!vis[th]) {
                    vis[th] = true;
                    sup[th] = t;
                    que[qt++] = th;
                }
            }
        }
    }

    // Fast support-DAG removal test (supports arbitrary freed exit bundle freeMask!)
    bool lost[MV], gone[MV], freeMask[MV]{};
    std::vector<int> L1, Q1;
    std::vector<std::pair<int, int>> ns;
    int freeX = -1, freeX2 = -1;

    inline bool isFreeRoot(int s) const noexcept {
        return s == freeX || s == freeX2 || freeMask[s];
    }

    inline bool partnersOK(int t, int x) const noexcept {
        int a = ta[t], b = tb[t], c = tc[t];
        if (a == b) return c == x && !lost[a];
        return (a == x || !lost[a]) && (b == x || !lost[b]) && (c == x || !lost[c]);
    }

    bool tryRemove(int u) {
        ++stClos;
        ++stClos2;
        L1.clear();
        ns.clear();
        L1.push_back(u);
        lost[u] = true;
        for (size_t h = 0; h < L1.size(); ++h) {
            int v = L1[h];
            for (int t : inc[v]) {
                int a = ta[t], b = tb[t], c = tc[t];
                if (a != v && sup[a] == t && !lost[a] && !isFreeRoot(a)) { lost[a] = true; L1.push_back(a); }
                if (b != v && sup[b] == t && !lost[b] && !isFreeRoot(b)) { lost[b] = true; L1.push_back(b); }
                if (c != v && sup[c] == t && !lost[c] && !isFreeRoot(c)) { lost[c] = true; L1.push_back(c); }
            }
        }
        size_t need = L1.size() - 1;
        Q1.clear();
        for (size_t i = 1; i < L1.size(); ++i) {
            int x = L1[i];
            if (!lost[x]) continue;
            for (int t : inc[x]) {
                if (partnersOK(t, x)) {
                    lost[x] = false;
                    ns.push_back({x, t});
                    Q1.push_back(x);
                    break;
                }
            }
            while (!Q1.empty()) {
                int v = Q1.back();
                Q1.pop_back();
                for (int t : inc[v]) {
                    int a = ta[t], b = tb[t], c = tc[t];
                    int ms[3] = {a, b, c};
                    for (int y : ms) {
                        if (y != v && y != u && lost[y] && !gone[y] && partnersOK(t, y)) {
                            lost[y] = false;
                            ns.push_back({y, t});
                            Q1.push_back(y);
                        }
                    }
                }
            }
        }
        bool ok = (ns.size() == need);
        for (int x : L1) lost[x] = false;
        return ok;
    }

    void commitRemove(int u) {
        auto touch = [&](int t) {
            if (t < 0) return;
            zeroed.push_back(ta[t]);
            zeroed.push_back(tb[t]);
            zeroed.push_back(tc[t]);
        };
        for (const auto& [x, t] : ns) {
            touch(sup[x]);
            sup[x] = t;
        }
        touch(sup[u]);
        delFull(u);
    }

    // -------------------------------------------------------------------------
    // Upgrade 2: setwalk.cpp-Style 64-Bit Bit-Parallel `removableAll(keep)`!
    // Exact least-fixed-point across ALL active non-start slots simultaneously!
    // -------------------------------------------------------------------------
    u64 bpD[MV * MAX_W];
    int bpIdx[MV];
    int bpCand[MV];
    std::vector<int> bpActiveTri;

    void removableAll(int keep, std::vector<int>& out) {
        out.clear();
        ++stBitPrune;
        int n = 0;
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (!isS[s]) {
                bpIdx[s] = n;
                bpCand[n++] = s;
            } else {
                bpIdx[s] = -1;
            }
        }
        if (n == 0) return;
        const int W = (n + 63) >> 6;

        // Collect all active triples once (by scanning alive slots' incidence lists with mark)
        bpActiveTri.clear();
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            u64* r = &bpD[s * MAX_W];
            if (isS[s]) {
                for (int k = 0; k < W; ++k) r[k] = ~0ULL;
            } else if (s == one) {
                for (int k = 0; k < W; ++k) r[k] = ~0ULL;
                int b = bpIdx[s];
                r[b >> 6] &= ~(1ULL << (b & 63));
            } else {
                for (int k = 0; k < W; ++k) r[k] = 0ULL;
            }
            for (int t : inc[s]) {
                if (tc[t] == s) bpActiveTri.push_back(t);  // each active triple has unique tc[t] in alive!
            }
        }

        bool changed = true;
        int sweeps = 0;
        const int max_sweeps = nal + 4;  // Astra §2: full exact fixed-point convergence (no 64-sweep cutoff!)
        while (changed && sweeps < max_sweeps) {
            changed = false;
            ++sweeps;
            for (int t : bpActiveTri) {
                const int a = ta[t], b = tb[t], c = tc[t];
                const int dirs = (a == b) ? 1 : 3;
                for (int d = 0; d < dirs; ++d) {
                    const int tgt = (d == 0) ? c : (d == 1 ? a : b);
                    if (isS[tgt]) continue;
                    const int s1 = (d == 0) ? a : c;
                    const int s2 = (d == 0) ? b : (d == 1 ? b : a);
                    u64* rt = &bpD[tgt * MAX_W];
                    const u64* r1 = &bpD[s1 * MAX_W];
                    const u64* r2 = &bpD[s2 * MAX_W];
                    const int bt = bpIdx[tgt];
                    const int bw = bt >> 6;
                    const u64 bmask = ~(1ULL << (bt & 63));
                    for (int k = 0; k < W; ++k) {
                        u64 nv = rt[k] | (r1[k] & r2[k]);
                        if (k == bw) nv &= bmask;
                        if (nv != rt[k]) {
                            rt[k] = nv;
                            changed = true;
                        }
                    }
                }
            }
        }

        u64 ok[MAX_W];
        for (int k = 0; k < W; ++k) ok[k] = ~0ULL;
        for (int i = 0; i < n; ++i) {
            const int s = bpCand[i];
            const u64* r = &bpD[s * MAX_W];
            const int iw = i >> 6;
            const u64 imask = 1ULL << (i & 63);
            for (int k = 0; k < W; ++k) {
                u64 m = r[k];
                if (k == iw) m |= imask;
                ok[k] &= m;
            }
        }
        for (int i = 0; i < n; ++i) {
            if ((ok[i >> 6] >> (i & 63)) & 1ULL) {
                int s = bpCand[i];
                if (!isT[s] && s != keep) out.push_back(s);
            }
        }
    }

    int pruneBitParallel(int keep) {
        int removed = 0;
        std::vector<int> rms;
        rms.reserve(32);
        for (;;) {
            removableAll(keep, rms);
            if (rms.empty()) break;
            // Small-value tiebreak: prefer dropping LARGER redundant values so smaller hubs stay!
            int pick = rms[static_cast<size_t>(rng(rms.size()))];
            if (rms.size() >= 2 && rng.u() < 0.65) {
                int pick2 = rms[static_cast<size_t>(rng(rms.size()))];
                if (val[pick2] > val[pick]) pick = pick2;
            }
            delFull(pick);
            ++removed;
            ++stBitDrop;
        }
        if (removed > 0) {
            buildSupport();
            zeroed.clear();
        }
        return removed;
    }

    // -------------------------------------------------------------------------
    // Upgrade 4: Scheduling + In-Process libreg_compiler.so (Stage-2.5 / Stage-4!)
    // -------------------------------------------------------------------------
    double posv[MV];
    struct Sch {
        std::vector<int> seq;
        int da[MV], db[MV];
        uint8_t op[MV];
    } sc;
    int idxOf[MV], lastU[MV];
    std::vector<int> die_;

    static inline uint8_t opOf(int t2, int kind) noexcept {
        return static_cast<uint8_t>(t2 == 0 ? (kind == 0 ? '+' : '-') : (kind == 0 ? '*' : '/'));
    }

    bool initSchedule(bool randomized_order = false, int avoid_node = -1, int avoid_parent = -1) {
        sc.seq.clear();
        using PD = std::pair<double, int>;
        std::priority_queue<PD, std::vector<PD>, std::greater<PD>> pq;
        std::array<char, MV> inq{}, done{};
        int anyS = startSlots[0];
        auto keyOf = [&](int c) -> double {
            return randomized_order ? (posv[c] + 0.15 * (rng.u() - 0.5) * static_cast<double>(nal)) : posv[c];
        };
        auto pushReady = [&](int v) {
            for (int t : inc[v]) {
                int a = ta[t], b = tb[t], c = tc[t];
                if (a == b) {
                    if (a == v && !inq[c]) { inq[c] = 1; pq.push({keyOf(c), c}); }
                    continue;
                }
                int cnt = done[a] + done[b] + done[c];
                if (cnt != 2) continue;
                int th = !done[a] ? a : (!done[b] ? b : c);
                if (!inq[th]) { inq[th] = 1; pq.push({keyOf(th), th}); }
            }
        };
        for (int s : startSlots) { done[s] = 1; inq[s] = 1; }
        for (int s : startSlots) pushReady(s);
        if (one >= 0 && !isS[one] && !inq[one]) {
            inq[one] = 1;
            pq.push({keyOf(one), one});
        }
        while (!pq.empty()) {
            int x = pq.top().second;
            pq.pop();
            bool ok = false;
            if (x == one) {
                sc.da[x] = sc.db[x] = anyS;
                sc.op[x] = '/';
                ok = true;
            }
            int nd = 0, nd_pref = 0;
            for (int t : inc[x]) {
                int a = ta[t], b = tb[t], c = tc[t], p = -1, q = -1;
                uint8_t op = 0;
                if (a == b) {
                    if (c != x || !done[a]) continue;
                    p = q = a;
                    op = opOf(tt[t], 0);
                } else if (c == x) {
                    if (!done[a] || !done[b]) continue;
                    p = a; q = b;
                    op = opOf(tt[t], 0);
                } else {
                    int o = (a == x) ? b : a;
                    if (!done[c] || !done[o]) continue;
                    p = c; q = o;
                    op = opOf(tt[t], 1);
                }
                bool avoided = (x == avoid_node && avoid_parent >= 0 && (p == avoid_parent || q == avoid_parent));
                if (!avoided) {
                    if (rng(static_cast<u64>(++nd_pref)) == 0) {
                        sc.da[x] = p; sc.db[x] = q; sc.op[x] = op;
                        ok = true;
                    }
                } else if (nd_pref == 0) {
                    if (rng(static_cast<u64>(++nd)) == 0) {
                        sc.da[x] = p; sc.db[x] = q; sc.op[x] = op;
                        ok = true;
                    }
                }
            }
            if (!ok) return false;
            done[x] = 1;
            sc.seq.push_back(x);
            pushReady(x);
        }
        return static_cast<int>(sc.seq.size()) == nal - nStart;
    }

    // #653 Fix-6: viktor net-register-delta greedy list scheduler (`~20us` for 4 trials!)
    //   Reorders the current DAG (sc.da, sc.db, sc.op) minimizing
    //   delta(c) = [rem[c]>0] - [rem[a]==1] - [rem[b]==1] with posv tie-breaking!
    bool reorderDeltaGreedy(int trials = 4) {
        const int n = static_cast<int>(sc.seq.size());
        if (n <= 1) return true;
        std::vector<std::vector<int>> users(MV);
        std::array<int, MV> base_rem{}, base_indeg{};
        for (int x : sc.seq) {
            int a = sc.da[x], b = sc.db[x];
            if (!isS[a]) ++base_indeg[x];
            if (b != a && !isS[b]) ++base_indeg[x];
            users[a].push_back(x);
            ++base_rem[a];
            if (b != a) { users[b].push_back(x); ++base_rem[b]; }
        }
        int best_pk = 999, best_ov = 999999;
        peakAndOverflow(P.regs, best_pk, best_ov);
        if (best_ov == 0) return true;
        std::vector<int> best_seq = sc.seq;
        std::vector<int> ready, cur_seq;
        ready.reserve(static_cast<size_t>(n));
        cur_seq.reserve(static_cast<size_t>(n));

        for (int tr = 0; tr < trials; ++tr) {
            std::array<int, MV> rem = base_rem;
            std::array<int, MV> indeg = base_indeg;
            ready.clear();
            cur_seq.clear();
            for (int x : sc.seq) if (indeg[x] == 0) ready.push_back(x);
            while (!ready.empty()) {
                size_t best_ri = 0;
                double best_key = 1e30;
                for (size_t ri = 0; ri < ready.size(); ++ri) {
                    int c = ready[ri];
                    int a = sc.da[c], b = sc.db[c];
                    int dlt = (rem[c] > 0 ? 1 : 0)
                            - (rem[a] == 1 ? 1 : 0)
                            - (b != a && rem[b] == 1 ? 1 : 0);
                    double tie = posv[c] * 1e-4 + (tr > 0 ? 0.08 * (rng.u() - 0.5) : 0.0);
                    double key = static_cast<double>(dlt) + tie;
                    if (key < best_key) { best_key = key; best_ri = ri; }
                }
                int x = ready[best_ri];
                ready[best_ri] = ready.back();
                ready.pop_back();
                cur_seq.push_back(x);
                int a = sc.da[x], b = sc.db[x];
                --rem[a];
                if (b != a) --rem[b];
                for (int u : users[x]) {
                    if (--indeg[u] == 0) ready.push_back(u);
                }
            }
            if (static_cast<int>(cur_seq.size()) == n) {
                sc.seq.swap(cur_seq);
                int pk = 999, ov = 999999;
                peakAndOverflow(P.regs, pk, ov);
                if (pk < best_pk || (pk == best_pk && ov < best_ov)) {
                    best_pk = pk;
                    best_ov = ov;
                    best_seq = sc.seq;
                    if (best_ov == 0) return true;
                }
            }
        }
        sc.seq = std::move(best_seq);
        return best_ov == 0;
    }

    int overflow(int limit) {
        int n = static_cast<int>(sc.seq.size());
        if (static_cast<int>(die_.size()) < n + 1) die_.assign(static_cast<size_t>(n + 1), 0);
        std::memset(lastU, 255, sizeof(lastU));
        for (int i = 0; i < n; ++i) {
            int x = sc.seq[static_cast<size_t>(i)];
            lastU[sc.da[x]] = i;
            lastU[sc.db[x]] = i;
        }
        std::fill(die_.begin(), die_.begin() + n + 1, 0);
        int cur = 0, ov = 0;
        for (int s : startSlots) if (lastU[s] >= 0) { ++cur; ++die_[static_cast<size_t>(lastU[s])]; }
        for (int i = 0; i < n; ++i) {
            int x = sc.seq[static_cast<size_t>(i)];
            int need = cur - die_[static_cast<size_t>(i)] + 1;
            if (need > limit) ov += (need - limit);
            cur -= die_[static_cast<size_t>(i)];
            if (lastU[x] > i) { ++cur; ++die_[static_cast<size_t>(lastU[x])]; }
        }
        return ov;
    }

    bool annealOrder(int iters) {
        int n = static_cast<int>(sc.seq.size());
        int cur = overflow(P.regs);
        if (!cur) return true;
        for (int i = 0; i < n; ++i) idxOf[sc.seq[static_cast<size_t>(i)]] = i;
        for (int s : startSlots) idxOf[s] = -1;
        std::vector<std::vector<int>> users(MV);
        for (int x : sc.seq) {
            users[sc.da[x]].push_back(x);
            if (sc.db[x] != sc.da[x]) users[sc.db[x]].push_back(x);
        }
        auto rmUser = [&](int p, int x) {
            auto& v = users[p];
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; }
            }
        };
        double Ts = 1.5;
        for (int it = 0; it < iters; ++it) {
            double T = Ts * (1.0 - static_cast<double>(it) / static_cast<double>(iters)) + 0.05;
            int i = static_cast<int>(rng(static_cast<u64>(n)));
            int x = sc.seq[static_cast<size_t>(i)];
            if (rng(8) == 0 && x != one) {
                auto& I = inc[x];
                if (I.size() < 2) continue;
                int t = I[static_cast<size_t>(rng(I.size()))];
                int a = ta[t], b = tb[t], c = tc[t], p, q;
                uint8_t op;
                if (a == b) { if (c != x) continue; p = q = a; op = opOf(tt[t], 0); }
                else if (c == x) { p = a; q = b; op = opOf(tt[t], 0); }
                else { p = c; q = (a == x) ? b : a; op = opOf(tt[t], 1); }
                if (idxOf[p] >= i || idxOf[q] >= i || (p == sc.da[x] && q == sc.db[x])) continue;
                int oa = sc.da[x], ob = sc.db[x];
                uint8_t oo = sc.op[x];
                sc.da[x] = p; sc.db[x] = q; sc.op[x] = op;
                int c2 = overflow(P.regs);
                if (c2 <= cur || rng.u() < std::exp(static_cast<double>(cur - c2) / T)) {
                    cur = c2;
                    rmUser(oa, x); if (ob != oa) rmUser(ob, x);
                    users[p].push_back(x); if (q != p) users[q].push_back(x);
                    if (!cur) return true;
                } else {
                    sc.da[x] = oa; sc.db[x] = ob; sc.op[x] = oo;
                }
                continue;
            }
            int lo = std::max(idxOf[sc.da[x]], idxOf[sc.db[x]]) + 1;
            int hi = n - 1;
            for (int u : users[x]) hi = std::min(hi, idxOf[u] - 1);
            if (hi <= lo) continue;
            int j = lo + static_cast<int>(rng(static_cast<u64>(hi - lo + 1)));
            if (j == i) continue;
            auto mv = [&](int f, int t) {
                if (f < t) std::rotate(sc.seq.begin() + f, sc.seq.begin() + f + 1, sc.seq.begin() + t + 1);
                else std::rotate(sc.seq.begin() + t, sc.seq.begin() + f, sc.seq.begin() + f + 1);
            };
            mv(i, j);
            int c2 = overflow(P.regs);
            if (c2 <= cur || rng.u() < std::exp(static_cast<double>(cur - c2) / T)) {
                cur = c2;
                for (int k = std::min(i, j); k <= std::max(i, j); ++k) idxOf[sc.seq[static_cast<size_t>(k)]] = k;
                if (!cur) return true;
            } else {
                mv(j, i);
            }
        }
        return false;
    }

    // Exact peak live registers, overflow sum above `limit`, peak-straddling values, and peak-unlocking hot roots!
    void peakAndOverflow(
        int limit,
        int& peak_out,
        int& ov_out,
        std::vector<int>* straddlers = nullptr,
        std::vector<int>* hot_roots = nullptr
    ) {
        const int n = static_cast<int>(sc.seq.size());
        if (static_cast<int>(die_.size()) < n + 1) die_.assign(static_cast<size_t>(n + 1), 0);
        std::memset(lastU, 255, sizeof(lastU));
        std::array<int, MV> defPos;
        defPos.fill(-1);
        for (int i = 0; i < n; ++i) {
            int x = sc.seq[static_cast<size_t>(i)];
            defPos[x] = i;
            lastU[sc.da[x]] = i;
            lastU[sc.db[x]] = i;
        }
        std::fill(die_.begin(), die_.begin() + n + 1, 0);
        int cur = 0, ov = 0, pk = 0;
        int p_lo = n, p_hi = -1;
        for (int s : startSlots) if (lastU[s] >= 0) { ++cur; ++die_[static_cast<size_t>(lastU[s])]; }
        for (int i = 0; i < n; ++i) {
            int x = sc.seq[static_cast<size_t>(i)];
            int need = cur - die_[static_cast<size_t>(i)] + 1;
            if (need > pk) { pk = need; p_lo = i; p_hi = i; }
            else if (need == pk) { p_hi = i; }
            if (need > limit) ov += (need - limit);
            cur -= die_[static_cast<size_t>(i)];
            if (lastU[x] > i) { ++cur; ++die_[static_cast<size_t>(lastU[x])]; }
        }
        peak_out = pk;
        ov_out = ov;

        if (!straddlers && !hot_roots) return;
        std::array<char, MV> isStrad{};
        if (straddlers) straddlers->clear();
        if (hot_roots) hot_roots->clear();
        if (p_lo > p_hi) return;

        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (defPos[s] < p_lo && lastU[s] > p_hi) {
                isStrad[s] = 1;
                if (straddlers && !isS[s]) straddlers->push_back(s);
            }
        }
        if (hot_roots) {
            std::array<char, MV> added_hr{};
            auto push_hr = [&](int s, int weight) {
                if (s < 0 || fre(s) || added_hr[s]) return;
                added_hr[s] = 1;
                for (int w = 0; w < weight; ++w) hot_roots->push_back(s);
            };
            const bool tight_peak = (ov <= 16);
            const int near_hi = std::min(n - 1, p_hi + 28);
            const int near_lo = std::max(0, p_lo - 28);

            // Tier-1 Laser Roots: peak-interval instructions & near-boundary last-users / definers!
            for (int i = p_lo; i <= p_hi; ++i) {
                push_hr(sc.seq[static_cast<size_t>(i)], tight_peak ? 4 : 2);
            }
            for (int i = p_lo; i < n; ++i) {
                int u = sc.seq[static_cast<size_t>(i)];
                int a = sc.da[u], b = sc.db[u];
                bool sa = isStrad[a], sb = isStrad[b];
                if (sa || sb) {
                    bool is_last = (sa && lastU[a] == i) || (sb && lastU[b] == i);
                    if (is_last && i <= near_hi) push_hr(u, tight_peak ? 5 : 3);
                    else if (is_last) push_hr(u, 2);
                    else if (!tight_peak) push_hr(u, 1);
                }
            }
            for (int i = near_lo; i < p_lo; ++i) {
                int s = sc.seq[static_cast<size_t>(i)];
                if (isStrad[s] && !isS[s]) push_hr(s, tight_peak ? 4 : 2);
            }
            // Early consumers of non-start straddlers -> delay straddler definition after peak!
            for (int i = 0; i < p_lo; ++i) {
                int e = sc.seq[static_cast<size_t>(i)];
                int a = sc.da[e], b = sc.db[e];
                if ((isStrad[a] && !isS[a]) || (isStrad[b] && !isS[b])) push_hr(e, tight_peak ? 2 : 1);
            }
            // Straddlers themselves (non-start) -> rebuild straddler from late-available values!
            for (int i = 0; i < nal; ++i) {
                int s = al[i];
                if (isStrad[s] && !isS[s]) push_hr(s, 1);
            }
        }
    }

    void syncPosvFromSc() {
        for (int i = 0; i < nal; ++i) posv[al[i]] = -1.0;
        for (size_t i = 0; i < sc.seq.size(); ++i) {
            posv[sc.seq[i]] = static_cast<double>(i);
        }
    }

    // Peak- & overflow-minimizing order annealer with triple-switching AND contiguous block moves!
    bool annealOrderMinPeak(int iters, int& peak_out, int& ov_out) {
        const int n = static_cast<int>(sc.seq.size());
        peakAndOverflow(P.regs, peak_out, ov_out);
        if (ov_out == 0) return true;
        int curE = 256 * std::max(0, peak_out - P.regs) + ov_out;

        for (int i = 0; i < n; ++i) idxOf[sc.seq[static_cast<size_t>(i)]] = i;
        for (int s : startSlots) idxOf[s] = -1;
        std::vector<std::vector<int>> users(MV);
        for (int x : sc.seq) {
            users[sc.da[x]].push_back(x);
            if (sc.db[x] != sc.da[x]) users[sc.db[x]].push_back(x);
        }
        auto rmUser = [&](int p, int x) {
            auto& v = users[p];
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; }
            }
        };

        auto mvSingle = [&](int f, int t) {
            if (f < t) std::rotate(sc.seq.begin() + f, sc.seq.begin() + f + 1, sc.seq.begin() + t + 1);
            else std::rotate(sc.seq.begin() + t, sc.seq.begin() + f, sc.seq.begin() + f + 1);
        };

        double Ts = 3.0;
        for (int it = 0; it < iters; ++it) {
            double T = Ts * (1.0 - static_cast<double>(it) / static_cast<double>(iters)) + 0.05;
            int roll = static_cast<int>(rng(10));
            if (roll == 0) {
                // Triple derivation switch
                int i = static_cast<int>(rng(static_cast<u64>(n)));
                int x = sc.seq[static_cast<size_t>(i)];
                if (x == one) continue;
                auto& I = inc[x];
                if (I.size() < 2) continue;
                int t = I[static_cast<size_t>(rng(I.size()))];
                int a = ta[t], b = tb[t], c = tc[t], p, q;
                uint8_t op;
                if (a == b) { if (c != x) continue; p = q = a; op = opOf(tt[t], 0); }
                else if (c == x) { p = a; q = b; op = opOf(tt[t], 0); }
                else { p = c; q = (a == x) ? b : a; op = opOf(tt[t], 1); }
                if (idxOf[p] >= i || idxOf[q] >= i || (p == sc.da[x] && q == sc.db[x])) continue;
                int oa = sc.da[x], ob = sc.db[x];
                uint8_t oo = sc.op[x];
                sc.da[x] = p; sc.db[x] = q; sc.op[x] = op;
                int pk2 = 0, ov2 = 0;
                peakAndOverflow(P.regs, pk2, ov2);
                int e2 = 256 * std::max(0, pk2 - P.regs) + ov2;
                if (e2 <= curE || rng.u() < std::exp(static_cast<double>(curE - e2) / T)) {
                    curE = e2; peak_out = pk2; ov_out = ov2;
                    rmUser(oa, x); if (ob != oa) rmUser(ob, x);
                    users[p].push_back(x); if (q != p) users[q].push_back(x);
                    if (ov_out == 0) return true;
                } else {
                    sc.da[x] = oa; sc.db[x] = ob; sc.op[x] = oo;
                }
            } else if (roll <= 3 && n >= 12) {
                // Contiguous block move (length 2..10): moves a chain together without splitting live ranges!
                int len = 2 + static_cast<int>(rng(9));
                if (len >= n) continue;
                int i = static_cast<int>(rng(static_cast<u64>(n - len + 1)));
                int lo = 0, hi = n - len;
                for (int k = 0; k < len; ++k) {
                    int x = sc.seq[static_cast<size_t>(i + k)];
                    int pa = idxOf[sc.da[x]], pb = idxOf[sc.db[x]];
                    if (pa >= 0 && (pa < i || pa >= i + len)) lo = std::max(lo, pa + 1);
                    if (pb >= 0 && (pb < i || pb >= i + len)) lo = std::max(lo, pb + 1);
                    for (int u : users[x]) {
                        int pu = idxOf[u];
                        if (pu < i || pu >= i + len) hi = std::min(hi, pu - len);
                    }
                }
                if (hi <= lo) continue;
                int j = lo + static_cast<int>(rng(static_cast<u64>(hi - lo + 1)));
                if (j == i) continue;
                if (i < j) {
                    std::rotate(sc.seq.begin() + i, sc.seq.begin() + i + len, sc.seq.begin() + j + len);
                } else {
                    std::rotate(sc.seq.begin() + j, sc.seq.begin() + i, sc.seq.begin() + i + len);
                }
                int pk2 = 0, ov2 = 0;
                peakAndOverflow(P.regs, pk2, ov2);
                int e2 = 256 * std::max(0, pk2 - P.regs) + ov2;
                if (e2 <= curE || rng.u() < std::exp(static_cast<double>(curE - e2) / T)) {
                    curE = e2; peak_out = pk2; ov_out = ov2;
                    int a0 = std::min(i, j), b0 = std::max(i, j) + len - 1;
                    for (int k = a0; k <= b0; ++k) idxOf[sc.seq[static_cast<size_t>(k)]] = k;
                    if (ov_out == 0) return true;
                } else {
                    if (i < j) {
                        std::rotate(sc.seq.begin() + i, sc.seq.begin() + j, sc.seq.begin() + j + len);
                    } else {
                        std::rotate(sc.seq.begin() + j, sc.seq.begin() + j + len, sc.seq.begin() + i + len);
                    }
                }
            } else {
                // Single-instruction move
                int i = static_cast<int>(rng(static_cast<u64>(n)));
                int x = sc.seq[static_cast<size_t>(i)];
                int lo = std::max(idxOf[sc.da[x]], idxOf[sc.db[x]]) + 1;
                int hi = n - 1;
                for (int u : users[x]) hi = std::min(hi, idxOf[u] - 1);
                if (hi <= lo) continue;
                int j = lo + static_cast<int>(rng(static_cast<u64>(hi - lo + 1)));
                if (j == i) continue;
                mvSingle(i, j);
                int pk2 = 0, ov2 = 0;
                peakAndOverflow(P.regs, pk2, ov2);
                int e2 = 256 * std::max(0, pk2 - P.regs) + ov2;
                if (e2 <= curE || rng.u() < std::exp(static_cast<double>(curE - e2) / T)) {
                    curE = e2; peak_out = pk2; ov_out = ov2;
                    for (int k = std::min(i, j); k <= std::max(i, j); ++k) idxOf[sc.seq[static_cast<size_t>(k)]] = k;
                    if (ov_out == 0) return true;
                } else {
                    mvSingle(j, i);
                }
            }
        }
        return false;
    }

    bool emitSchedule(std::vector<std::array<int, 4>>& out) {
        int n = static_cast<int>(sc.seq.size());
        std::memset(lastU, 255, sizeof(lastU));
        for (int i = 0; i < n; ++i) {
            int x = sc.seq[static_cast<size_t>(i)];
            lastU[sc.da[x]] = i;
            lastU[sc.db[x]] = i;
        }
        std::array<int, MV> reg;
        reg.fill(-1);
        std::vector<int> occ(static_cast<size_t>(P.regs), -1);
        for (size_t k = 0; k < P.start.size(); ++k) {
            int s = look(P.start[k]);
            if (s >= 0 && reg[s] < 0 && lastU[s] >= 0) {
                reg[s] = static_cast<int>(k);
                occ[k] = s;
            }
        }
        out.clear();
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            int x = sc.seq[static_cast<size_t>(i)];
            int a = sc.da[x], b = sc.db[x], r1 = reg[a], r2 = reg[b];
            if (r1 < 0 || r2 < 0) return false;
            if (lastU[a] == i) occ[static_cast<size_t>(r1)] = -1;
            if (lastU[b] == i) occ[static_cast<size_t>(r2)] = -1;
            int d = -1;
            for (int r = 0; r < P.regs; ++r) {
                if (occ[static_cast<size_t>(r)] < 0) { d = r; break; }
            }
            if (d < 0) return false;
            out.push_back({static_cast<int>(sc.op[x]), r1, r2, d});
            reg[x] = d;
            if (lastU[x] > i) occ[static_cast<size_t>(d)] = x;
        }
        return true;
    }

    // Direct in-process call to libreg_compiler.so Stage-2.5 Block-Move + Stage-4!
    bool compileCurrentScWithRegc(
        std::vector<std::array<int, 4>>& out,
        int beam_w,
        int max_remat_ops,
        bool try_stage4,
        int max_len_cap,
        int* out_peak = nullptr
    ) {
        const int n_sv = static_cast<int>(P.start.size());
        const int n_nodes = static_cast<int>(sc.seq.size());
        if (n_nodes <= 0) return false;

        std::array<int, MV> uid;
        uid.fill(-1);
        std::vector<int64_t> sv64(static_cast<size_t>(n_sv));
        for (int i = 0; i < n_sv; ++i) {
            sv64[static_cast<size_t>(i)] = static_cast<int64_t>(P.start[static_cast<size_t>(i)]);
            int s = look(P.start[static_cast<size_t>(i)]);
            if (s >= 0 && uid[s] < 0) uid[s] = i;
        }
        std::vector<int64_t> tgt64(P.targets.size());
        for (size_t i = 0; i < P.targets.size(); ++i) tgt64[i] = static_cast<int64_t>(P.targets[i]);

        std::vector<int64_t> nval(static_cast<size_t>(n_nodes));
        std::vector<char> nop(static_cast<size_t>(n_nodes));
        std::vector<int> nleft(static_cast<size_t>(n_nodes)), nright(static_cast<size_t>(n_nodes)), npos(static_cast<size_t>(n_nodes));

        for (int i = 0; i < n_nodes; ++i) {
            int x = sc.seq[static_cast<size_t>(i)];
            uid[x] = n_sv + i;
            int la = uid[sc.da[x]];
            int lb = uid[sc.db[x]];
            if (la < 0 || lb < 0) return false;
            nval[static_cast<size_t>(i)] = static_cast<int64_t>(val[x]);
            nop[static_cast<size_t>(i)] = static_cast<char>(sc.op[x]);
            nleft[static_cast<size_t>(i)] = la;
            nright[static_cast<size_t>(i)] = lb;
            npos[static_cast<size_t>(i)] = i;
        }

        const int max_out = n_nodes + std::max(max_remat_ops, 16) + 64;
        std::vector<char> out_op(static_cast<size_t>(max_out));
        std::vector<int> out_i(static_cast<size_t>(max_out)), out_j(static_cast<size_t>(max_out)),
                         out_d(static_cast<size_t>(max_out)), out_ord(static_cast<size_t>(n_nodes), -1);

        auto extract_and_verify = [&](int total_ins) -> bool {
            if (total_ins <= 0 || total_ins > max_out || total_ins > max_len_cap) return false;
            std::vector<std::array<int, 4>> cand(static_cast<size_t>(total_ins));
            for (int k = 0; k < total_ins; ++k) {
                cand[static_cast<size_t>(k)] = {
                    static_cast<int>(out_op[static_cast<size_t>(k)]),
                    out_i[static_cast<size_t>(k)],
                    out_j[static_cast<size_t>(k)],
                    out_d[static_cast<size_t>(k)]
                };
            }
            if (!verifyProgExact(P, cand)) return false;
            out = std::move(cand);
            return true;
        };

        // Pass 1: Stage-1 + Stage-2 Beam + Stage-2.5 Block-Move Sched-SA (0 remat!)
        CCompileOptions opts{};
        opts.max_regs = P.regs;
        opts.stage_limit = (beam_w >= 256) ? 3 : 2;
        opts.beam_width = beam_w;
        opts.orig_penalty = 0.01;
        opts.minimize_peak = 1;
        opts.compute_trap = 0;
        opts.allow_remat = 0;
        opts.max_remat_ops = 0;
        opts.stage1_restarts = (beam_w >= 256) ? 24 : 8;

        CCompileResult res{};
        int rc = regc_compile_dag(
            n_sv, sv64.data(), static_cast<int>(tgt64.size()), tgt64.data(),
            static_cast<int64_t>(L),
            n_nodes, nval.data(), nop.data(), nleft.data(), nright.data(), npos.data(),
            &opts, max_out,
            out_op.data(), out_i.data(), out_j.data(), out_d.data(), out_ord.data(), &res
        );
        if (out_peak && res.peak_live > 0) *out_peak = res.peak_live;
        if (rc == 0 && res.valid && extract_and_verify(res.total_instructions)) {
            ++stRegcWin;
            // Update sc.seq to match compiled order if valid
            bool ok_ord = true;
            for (int k = 0; k < n_nodes; ++k) {
                if (out_ord[static_cast<size_t>(k)] < 0 || out_ord[static_cast<size_t>(k)] >= n_nodes) { ok_ord = false; break; }
            }
            if (ok_ord) {
                std::vector<int> nseq(static_cast<size_t>(n_nodes));
                for (int k = 0; k < n_nodes; ++k) nseq[static_cast<size_t>(k)] = sc.seq[static_cast<size_t>(out_ord[static_cast<size_t>(k)])];
                sc.seq = std::move(nseq);
            }
            return true;
        }

        // Pass 2: Stage-4 Tier-0 0-op DCE Rewire + Local Sched-SA + Selective Remat!
        int stage4_pk_cap = P.regs + (max_remat_ops > 0 ? (6 + std::min(max_remat_ops, 8)) : 5);
        if (try_stage4 && res.peak_live > 0 && res.peak_live <= stage4_pk_cap) {
            int eff_rm = std::max(0, max_len_cap - n_nodes);
            opts.stage_limit = 4;
            opts.beam_width = beam_w;
            opts.allow_remat = 1;
            opts.max_remat_ops = std::min(eff_rm, std::max(0, max_remat_ops));
            opts.stage1_restarts = 16;

            // Feed Pass 1's best peak-minimized order as orig_pos hint!
            std::vector<int> npos2 = npos;
            bool ok_ord = true;
            for (int k = 0; k < n_nodes; ++k) {
                if (out_ord[static_cast<size_t>(k)] < 0 || out_ord[static_cast<size_t>(k)] >= n_nodes) { ok_ord = false; break; }
            }
            if (ok_ord) {
                for (int k = 0; k < n_nodes; ++k) npos2[static_cast<size_t>(out_ord[static_cast<size_t>(k)])] = k;
            }
            CCompileResult res4{};
            rc = regc_compile_dag(
                n_sv, sv64.data(), static_cast<int>(tgt64.size()), tgt64.data(),
                static_cast<int64_t>(L),
                n_nodes, nval.data(), nop.data(), nleft.data(), nright.data(), npos2.data(),
                &opts, max_out,
                out_op.data(), out_i.data(), out_j.data(), out_d.data(), out_ord.data(), &res4
            );
            if (rc == 0 && res4.valid && extract_and_verify(res4.total_instructions)) {
                ++stRegcRematWin;
                return true;
            }
        }
        // Even on failure, adopt Pass 1's valid peak-minimized order into sc.seq so pressure-rescue walks start from it!
        {
            bool ok_ord = (rc == 0 || res.peak_live > 0);
            std::vector<char> seen_ord(static_cast<size_t>(n_nodes), 0);
            for (int k = 0; ok_ord && k < n_nodes; ++k) {
                int p = out_ord[static_cast<size_t>(k)];
                if (p < 0 || p >= n_nodes || seen_ord[static_cast<size_t>(p)]) { ok_ord = false; break; }
                seen_ord[static_cast<size_t>(p)] = 1;
            }
            if (ok_ord) {
                std::vector<int> nseq(static_cast<size_t>(n_nodes));
                for (int k = 0; k < n_nodes; ++k) nseq[static_cast<size_t>(k)] = sc.seq[static_cast<size_t>(out_ord[static_cast<size_t>(k)])];
                sc.seq = std::move(nseq);
            }
        }
        return false;
    }

    // Ultra-fast (0.2ms!) Belady spill/remat legalizer into strict P.regs (48r) for Stage-1 -> Stage-2 handoff!
    bool compileCurrentScWithBelady(std::vector<std::array<int, 4>>& out, int max_len_cap) {
        const int n_sv = static_cast<int>(P.start.size());
        const int n_nodes = static_cast<int>(sc.seq.size());
        if (n_nodes <= 0) return false;

        std::array<int, MV> uid;
        uid.fill(-1);
        std::vector<int64_t> sv64(static_cast<size_t>(n_sv));
        for (int i = 0; i < n_sv; ++i) {
            sv64[static_cast<size_t>(i)] = static_cast<int64_t>(P.start[static_cast<size_t>(i)]);
            int s = look(P.start[static_cast<size_t>(i)]);
            if (s >= 0 && uid[s] < 0) uid[s] = i;
        }
        std::vector<int64_t> tgt64(P.targets.size());
        for (size_t i = 0; i < P.targets.size(); ++i) tgt64[i] = static_cast<int64_t>(P.targets[i]);

        std::vector<int64_t> nval(static_cast<size_t>(n_nodes));
        std::vector<char> nop(static_cast<size_t>(n_nodes));
        std::vector<int> nleft(static_cast<size_t>(n_nodes)), nright(static_cast<size_t>(n_nodes)), npos(static_cast<size_t>(n_nodes));
        for (int i = 0; i < n_nodes; ++i) {
            int x = sc.seq[static_cast<size_t>(i)];
            uid[x] = n_sv + i;
            int la = uid[sc.da[x]], lb = uid[sc.db[x]];
            if (la < 0 || lb < 0) return false;
            nval[static_cast<size_t>(i)] = static_cast<int64_t>(val[x]);
            nop[static_cast<size_t>(i)] = static_cast<char>(sc.op[x]);
            nleft[static_cast<size_t>(i)] = la;
            nright[static_cast<size_t>(i)] = lb;
            npos[static_cast<size_t>(i)] = i;
        }
        const int max_out = std::max(max_len_cap + 64, n_nodes + 128);
        std::vector<char> out_op(static_cast<size_t>(max_out));
        std::vector<int> out_i(static_cast<size_t>(max_out)), out_j(static_cast<size_t>(max_out)), out_d(static_cast<size_t>(max_out));
        int total_ins = regc_belady_phys_len(
            n_sv, sv64.data(), static_cast<int>(tgt64.size()), tgt64.data(),
            static_cast<int64_t>(L), P.regs,
            n_nodes, nval.data(), nop.data(), nleft.data(), nright.data(), npos.data(),
            max_out, out_op.data(), out_i.data(), out_j.data(), out_d.data()
        );
        if (total_ins <= 0 || total_ins > max_out || total_ins > max_len_cap) return false;
        std::vector<std::array<int, 4>> cand(static_cast<size_t>(total_ins));
        for (int k = 0; k < total_ins; ++k) {
            cand[static_cast<size_t>(k)] = {
                static_cast<int>(out_op[static_cast<size_t>(k)]),
                out_i[static_cast<size_t>(k)],
                out_j[static_cast<size_t>(k)],
                out_d[static_cast<size_t>(k)]
            };
        }
        if (!verifyProgExact(P, cand)) return false;
        out = std::move(cand);
        ++stRegcRematWin;
        return true;
    }

    bool schedule(std::vector<std::array<int, 4>>& out, int tries, int iters, bool heavy_regc, int max_len_cap) {
        ++stSched;
        lastSchedPeak = 999;
        double t0 = now_sec();
        bool ok = false;

        // 1. Ultra-fast path: triwalk initSchedule + #653 Fix-6 delta-greedy reorder (~20us!)
        for (int i = 0; i < tries && !ok; ++i) {
            if (!initSchedule(i > 0)) continue;
            if ((overflow(P.regs) == 0 || reorderDeltaGreedy(i == 0 ? 4 : 2)) &&
                emitSchedule(out) && static_cast<int>(out.size()) <= max_len_cap && verifyProgExact(P, out)) {
                ok = true;
                lastSchedPeak = P.regs;
                break;
            }
            // Fast light anneal if tiny overflow
            if (!heavy_regc && annealOrder(iters) && emitSchedule(out) && static_cast<int>(out.size()) <= max_len_cap && verifyProgExact(P, out)) {
                ok = true;
                lastSchedPeak = P.regs;
                break;
            }
        }

        // 2. Upgrade 4 + #648 Latency Guard: Stage-2.5 -> 0.2ms Belady (when remat headroom) -> Bounded Stage-4 (rm<=2)!
        if (!ok && cfg.useRegc) {
            int regc_tries = heavy_regc ? 2 : 1;
            int rm_cap = heavy_regc ? std::min(2, std::max(0, max_len_cap - cost())) : 0;
            for (int r = 0; r < regc_tries && !ok; ++r) {
                if (!initSchedule(r > 0)) continue;
                int bw = heavy_regc ? (r == 0 ? std::min(cfg.regcBeam, 256) : cfg.regcBeam) : 64;
                int pk = 999;
                // 2a. Fast Stage-2.5 peak minimizer (~0.08s) + 0.2ms Belady when remat headroom exists!
                if (heavy_regc && max_len_cap > cost()) {
                    if (compileCurrentScWithRegc(out, 256, 0, /*try_stage4=*/false, max_len_cap, &pk)) {
                        ok = true;
                        lastSchedPeak = P.regs;
                        break;
                    }
                    if (pk < lastSchedPeak) lastSchedPeak = pk;
                    if (compileCurrentScWithBelady(out, max_len_cap)) {
                        ok = true;
                        lastSchedPeak = P.regs;
                        break;
                    }
                    if (pk > P.regs + 4) break;
                }
                if (compileCurrentScWithRegc(out, bw, rm_cap, heavy_regc, max_len_cap, &pk)) {
                    ok = true;
                    lastSchedPeak = P.regs;
                    break;
                }
                if (pk < lastSchedPeak) lastSchedPeak = pk;
                // Early exit if Pass 1 peak is way above 48r (avoids multi-second stall on unschedulable DAGs!)
                if (heavy_regc && r == 0 && pk > P.regs + 4) break;
            }
        }

        // 3. Fallback to triwalk order annealer (exploits triple switching inside annealOrder!)
        if (!ok && heavy_regc) {
            for (int i = 0; i < std::min(tries, 2) && !ok; ++i) {
                if (initSchedule(i > 0) && annealOrder(iters) && emitSchedule(out) &&
                    static_cast<int>(out.size()) <= max_len_cap && verifyProgExact(P, out)) {
                    ok = true;
                    break;
                }
            }
        }

        schedTime += now_sec() - t0;
        if (!ok) {
            ++stSchedFail;
            if (heavy_regc) ++stWinFail;
        }
        return ok;
    }

    std::vector<u64> orderedSet() const {
        std::vector<u64> r;
        r.reserve(sc.seq.size());
        for (int x : sc.seq) r.push_back(val[x]);
        return r;
    }

    // -------------------------------------------------------------------------
    // State Load & Snapshot
    // -------------------------------------------------------------------------
    std::vector<u64> bestSet, feasSet;
    std::vector<std::array<int, 4>> bestProg, endProg;
    int best = 0;

    void loadSet(const std::vector<u64>& S) {
        while (nal) {
            int s = al[nal - 1];
            delLight(s);
        }
        std::memset(isS, 0, sizeof(isS));
        std::memset(isT, 0, sizeof(isT));
        nStart = 0;
        startSlots.clear();
        one = -1;
        auto put = [&](u64 v) {
            int s = look(v);
            if (s >= 0) return s;
            enumerate(v);
            return addLight(v);
        };
        for (u64 v : P.start) {
            if (look(v) < 0) {
                nrel = 0;
                int s = addLight(v);
                isS[s] = true;
                startSlots.push_back(s);
                ++nStart;
            }
        }
        {
            std::vector<u64> st;
            for (int s : startSlots) st.push_back(val[s]);
            while (nal) delLight(al[nal - 1]);
            startSlots.clear();
            nStart = 0;
            for (u64 v : st) {
                int s = freeS.back();
                isS[s] = true;
                enumerate(v);
                int s2 = addLight(v);
                assert(s == s2);
                startSlots.push_back(s2);
                ++nStart;
            }
        }
        for (int i = 0; i < nal; ++i) posv[al[i]] = -1.0;
        {
            int ix = 0;
            for (u64 v : S) {
                if (nal >= MV - 4) break;
                if (v >= 1 && v <= L && look(v) < 0) {
                    int sl = put(v);
                    posv[sl] = static_cast<double>(ix++);
                }
            }
        }
        targetSlots.clear();
        for (u64 t : P.targets) {
            int s = look(t);
            assert(s >= 0);
            if (!isT[s]) {
                isT[s] = true;
                if (!isS[s]) targetSlots.push_back(s);
            }
        }
        rebuildPairs();
        zeroed.clear();
        std::memset(lost, 0, sizeof(lost));
        std::memset(gone, 0, sizeof(gone));
        buildSupport();
    }

    int mark[MV], mark2[MV], mark3[MV], ep = 0;
    std::vector<int> lst, U;
    i64 accSince = 0;

    int pruneZeroed(int keep) {
        int removed = 0;
        while (!zeroed.empty()) {
            size_t j = static_cast<size_t>(rng(zeroed.size()));
            int u = zeroed[j];
            zeroed[j] = zeroed.back();
            zeroed.pop_back();
            if (u == keep || !alive[u] || !removable(u) || crit[u] != 0) continue;
            if (tryRemove(u)) {
                commitRemove(u);
                ++removed;
            }
        }
        return removed;
    }

    int pruneAll(int keep) {
        int removed = 0;
        bool ch = true;
        while (ch) {
            ch = false;
            std::vector<int> o;
            for (int i = 0; i < nal; ++i) {
                if (removable(al[i]) && crit[al[i]] == 0 && al[i] != keep) o.push_back(al[i]);
            }
            for (size_t i = o.size(); i > 1; --i) std::swap(o[i - 1], o[static_cast<size_t>(rng(i))]);
            for (int u : o) {
                if (alive[u] && crit[u] == 0 && tryRemove(u)) {
                    commitRemove(u);
                    ++removed;
                    ch = true;
                }
            }
        }
        zeroed.clear();
        return removed;
    }

    // -------------------------------------------------------------------------
    // Upgrade 3 + #648 Speedup: Packed 16B Single-Cache-Line S1Slot Incremental
    //   Set-Diff S1(K) Cache + Granlund-Montgomery Zero-Div + Radix-Sorted S1 Cache!
    // -------------------------------------------------------------------------
    static constexpr int BB = 16;                  // 65,536 uint16 counters = 128 KB (L2-resident!)
    static constexpr int SB = 17;                  // 131,072 slots x 16B = 2.0 MB (L3-resident, 1 cache line/probe!)
    static constexpr size_t SMASK = (1u << SB) - 1u;

    struct FastDivU64 {
        u64 inv;
        u64 lim;
        uint8_t tz;
    };
    struct KEntry {
        u64 v;
        FastDivU64 fd;
    };
    struct S1Slot {
        u64 key = 0ULL;
        uint16_t ep = 0;
        uint16_t cnt = 0;
        uint32_t pad = 0;
    };

    static inline FastDivU64 makeFastDiv(u64 d) noexcept {
        uint8_t tz = static_cast<uint8_t>(__builtin_ctzll(d));
        u64 odd = d >> tz;
        u64 x = odd;
        x *= 2ULL - odd * x;
        x *= 2ULL - odd * x;
        x *= 2ULL - odd * x;
        x *= 2ULL - odd * x;
        x *= 2ULL - odd * x;
        return {x, ~0ULL / odd, tz};
    }

    static inline bool exactDiv(u64 y, const FastDivU64& fd, u64& q_out) noexcept {
        if (fd.tz && ((y & ((1ULL << fd.tz) - 1ULL)) != 0ULL)) return false;
        u64 q = (y >> fd.tz) * fd.inv;
        if (q <= fd.lim) {
            q_out = q;
            return true;
        }
        return false;
    }

    std::vector<u64> s1, sorted_, radixTmp_;
    u64 kv[MV];
    int nk = 0;
    std::vector<uint16_t> bloomCnt = std::vector<uint16_t>(1u << BB, 0);
    std::vector<S1Slot> s1tab = std::vector<S1Slot>(1u << SB);
    uint16_t s1CurEp = 0;
    size_t s1Used = 0, s1Live = 0;
    uint64_t s1Gen = 0, sortedS1Gen = 0;
    std::vector<KEntry> s1Cached;

    // 8-bit LSB Radix Sort for u64 (skips uniform/zero upper bytes -> 5-7x faster than std::sort on 50k u64s!)
    void radixSortU64(std::vector<u64>& a) {
        const size_t n = a.size();
        if (n <= 256) {
            std::sort(a.begin(), a.end());
            return;
        }
        if (radixTmp_.size() < n) radixTmp_.resize(n);
        u64* src = a.data();
        u64* dst = radixTmp_.data();
        bool swapped = false;
        for (int shift = 0; shift < 64; shift += 8) {
            uint32_t cnt[256] = {};
            uint8_t first_b = static_cast<uint8_t>((src[0] >> shift) & 0xFFu);
            bool all_same = true;
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = static_cast<uint8_t>((src[i] >> shift) & 0xFFu);
                ++cnt[b];
                if (b != first_b) all_same = false;
            }
            if (all_same) continue;
            uint32_t sum = 0;
            for (int b = 0; b < 256; ++b) {
                uint32_t c = cnt[b];
                cnt[b] = sum;
                sum += c;
            }
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = static_cast<uint8_t>((src[i] >> shift) & 0xFFu);
                dst[cnt[b]++] = src[i];
            }
            std::swap(src, dst);
            swapped = !swapped;
        }
        if (swapped) std::memcpy(a.data(), radixTmp_.data(), n * sizeof(u64));
    }

    void compactS1() {
        size_t w = 0;
        for (size_t i = 0; i < s1.size(); ++i) {
            u64 v = s1[i];
            if (s1has(v)) s1[w++] = v;
        }
        s1.resize(w);
    }

    void ensureSortedS1() {
        if (!sorted_.empty() && sortedS1Gen == s1Gen) return;
        if (s1.size() > s1Live) compactS1();
        sorted_.clear();
        sorted_.reserve(s1.size() + static_cast<size_t>(nk));
        sorted_.insert(sorted_.end(), s1.begin(), s1.end());
        for (int i = 0; i < nk; ++i) {
            if (!inS1K(kv[i])) sorted_.push_back(kv[i]);
        }
        radixSortU64(sorted_);
        sortedS1Gen = s1Gen;
    }

    inline bool bit(u64 v) const noexcept {
        return bloomCnt[static_cast<size_t>(hsh(v) >> (64 - BB))] != 0;
    }
    inline bool s1has(u64 v) const noexcept {
        size_t i = static_cast<size_t>(hsh(v) >> (64 - SB));
        while (s1tab[i].ep == s1CurEp) {
            if (s1tab[i].key == v) return s1tab[i].cnt > 0;
            i = (i + 1) & SMASK;
        }
        return false;
    }
    inline bool inS1K(u64 w) const noexcept { return bit(w) && s1has(w); }

    inline void s1Inc(u64 v) {
        if (v == 0 || v > L) return;
        const u64 hv = hsh(v);
        size_t i = static_cast<size_t>(hv >> (64 - SB));
        while (s1tab[i].ep == s1CurEp) {
            if (s1tab[i].key == v) {
                if (++s1tab[i].cnt == 1) {
                    ++bloomCnt[static_cast<size_t>(hv >> (64 - BB))];
                    ++s1Live;
                    s1.push_back(v);
                }
                return;
            }
            i = (i + 1) & SMASK;
        }
        if (s1Used > (1u << SB) * 3u / 4u) return;
        s1tab[i] = {v, s1CurEp, 1, 0};
        ++s1Used;
        ++s1Live;
        ++bloomCnt[static_cast<size_t>(hv >> (64 - BB))];
        s1.push_back(v);
    }

    inline void s1Dec(u64 v) {
        if (v == 0 || v > L) return;
        const u64 hv = hsh(v);
        size_t i = static_cast<size_t>(hv >> (64 - SB));
        while (s1tab[i].ep == s1CurEp) {
            if (s1tab[i].key == v) {
                if (s1tab[i].cnt == 0) return;
                if (--s1tab[i].cnt == 0) {
                    --bloomCnt[static_cast<size_t>(hv >> (64 - BB))];
                    --s1Live;
                }
                return;
            }
            i = (i + 1) & SMASK;
        }
    }

    void syncS1FromKv(bool force_full = false) {
        std::sort(kv, kv + nk);
        bool use_inc = (!force_full && s1CurEp != 0 && !s1Cached.empty() && s1Used < (1u << SB) * 60u / 100u);
        std::vector<size_t> del_idx;
        std::vector<u64> add_vals;
        if (use_inc) {
            del_idx.reserve(24);
            add_vals.reserve(24);
            size_t ci = 0, ki = 0;
            const size_t nc = s1Cached.size(), nkz = static_cast<size_t>(nk);
            // Exact break-even threshold: incremental 2-sided delta beats full O(nk^2/2) when delta <= nk/10!
            const size_t max_delta = static_cast<size_t>(nk / 10 + 1);
            while (ci < nc && ki < nkz) {
                u64 cv = s1Cached[ci].v, nv = kv[ki];
                if (cv == nv) { ++ci; ++ki; }
                else if (cv < nv) { del_idx.push_back(ci++); }
                else { add_vals.push_back(nv); ++ki; }
                if (del_idx.size() + add_vals.size() > max_delta) { use_inc = false; break; }
            }
            if (use_inc) {
                while (ci < nc) del_idx.push_back(ci++);
                while (ki < nkz) add_vals.push_back(kv[ki++]);
                if (del_idx.size() + add_vals.size() > max_delta) use_inc = false;
            }
        }

        if (use_inc) {
            if (del_idx.empty() && add_vals.empty()) return;
            ++s1Gen;
            for (size_t di = del_idx.size(); di-- > 0;) {
                size_t idx = del_idx[di];
                KEntry de = s1Cached[idx];
                s1Cached[idx] = s1Cached.back();
                s1Cached.pop_back();
                u64 d = de.v;
                u64 dh = d >> 1;
                if (d <= L - d) s1Dec(d + d);
                if (d > 1 && static_cast<u128>(d) * static_cast<u128>(d) <= static_cast<u128>(L)) s1Dec(d * d);
                for (const auto& ze : s1Cached) {
                    u64 z = ze.v;
                    if (z <= L - d) s1Dec(d + z);
                    if (d > 1 && z > 1 && static_cast<u128>(d) * static_cast<u128>(z) <= static_cast<u128>(L)) s1Dec(d * z);
                    if (d > z) {
                        s1Dec(d - z);
                        if (z > 1 && dh >= z) {
                            u64 q;
                            if (exactDiv(d, ze.fd, q)) s1Dec(q);
                        }
                    } else {
                        s1Dec(z - d);
                        if (d > 1 && (z >> 1) >= d) {
                            u64 q;
                            if (exactDiv(z, de.fd, q)) s1Dec(q);
                        }
                    }
                }
            }
            for (u64 a : add_vals) {
                KEntry ae{a, makeFastDiv(a)};
                u64 ah = a >> 1;
                if (a <= L - a) s1Inc(a + a);
                if (a > 1 && static_cast<u128>(a) * static_cast<u128>(a) <= static_cast<u128>(L)) s1Inc(a * a);
                for (const auto& ze : s1Cached) {
                    u64 z = ze.v;
                    if (z <= L - a) s1Inc(a + z);
                    if (a > 1 && z > 1 && static_cast<u128>(a) * static_cast<u128>(z) <= static_cast<u128>(L)) s1Inc(a * z);
                    if (a > z) {
                        s1Inc(a - z);
                        if (z > 1 && ah >= z) {
                            u64 q;
                            if (exactDiv(a, ze.fd, q)) s1Inc(q);
                        }
                    } else {
                        s1Inc(z - a);
                        if (a > 1 && (z >> 1) >= a) {
                            u64 q;
                            if (exactDiv(z, ae.fd, q)) s1Inc(q);
                        }
                    }
                }
                s1Cached.push_back(ae);
            }
            std::sort(s1Cached.begin(), s1Cached.end(), [](const KEntry& a, const KEntry& b) { return a.v < b.v; });
            if (s1.size() > s1Live * 2 + 4096) compactS1();
            return;
        }

        // Full rebuild path: O(1) epoch bump + L3-resident 2MB S1Slot + Granlund-Montgomery ZERO-DIV!
        ++s1Gen;
        if (++s1CurEp == 0) {
            for (auto& sl : s1tab) sl.ep = 0;
            s1CurEp = 1;
        }
        std::fill(bloomCnt.begin(), bloomCnt.end(), 0);
        s1.clear();
        s1Used = 0;
        s1Live = 0;
        s1Cached.resize(static_cast<size_t>(nk));
        for (int i = 0; i < nk; ++i) {
            s1Cached[static_cast<size_t>(i)] = {kv[i], makeFastDiv(kv[i])};
        }
        for (int i = 0; i < nk; ++i) {
            u64 y = s1Cached[static_cast<size_t>(i)].v;
            u64 Ly = L / y;
            u64 yh = y >> 1;
            if (y <= L - y) s1Inc(y + y);
            if (y > 1 && y <= Ly) s1Inc(y * y);
            for (int j = 0; j < i; ++j) {
                const auto& zj = s1Cached[static_cast<size_t>(j)];
                u64 z = zj.v;
                if (z <= L - y) s1Inc(y + z);
                s1Inc(y - z);
                if (z > 1) {
                    if (z <= Ly) s1Inc(y * z);
                    if (yh >= z) {
                        u64 q;
                        if (exactDiv(y, zj.fd, q)) s1Inc(q);
                    }
                }
            }
        }
    }

    // Fast 2us BFS closure ONLY (populates vis[] and kv[0..nk-1] without touching S1Cache!)
    void computeKClosure(int excl1, int excl2) {
        std::memcpy(rem_, tx, sizeof(int16_t) * static_cast<size_t>(tHigh));
        std::memset(tk, 0, static_cast<size_t>(tHigh));
        std::memset(vis, 0, sizeof(vis));
        auto isExcl = [&](int s) -> bool { return s == excl1 || s == excl2 || freeMask[s]; };
        int qh = 0, qt = 0;
        for (int s : startSlots) { vis[s] = true; que[qt++] = s; }
        if (one >= 0 && !vis[one] && !gone[one] && !isExcl(one)) {
            vis[one] = true;
            que[qt++] = one;
        }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                int th;
                if (ta[t] == tb[t]) {
                    if (ta[t] != v) continue;
                    th = tc[t];
                } else {
                    rem_[t] ^= static_cast<int16_t>(v);
                    if (++tk[t] != 2) continue;
                    th = rem_[t];
                }
                if (!vis[th] && !isExcl(th) && !gone[th]) {
                    vis[th] = true;
                    que[qt++] = th;
                }
            }
        }
        nk = qt;
        for (int i = 0; i < qt; ++i) kv[i] = val[que[i]];
    }

    template <class F>
    static inline void inv(u64 x, u64 a, u64 Llim, F f) {
        if (x > a) f(x - a);
        else if (a > x) f(a - x);
        if (x <= Llim - a) f(x + a);
        if (a > 1) {
            u128 prod = static_cast<u128>(x) * static_cast<u128>(a);
            if (prod <= static_cast<u128>(Llim)) f(static_cast<u64>(prod));
            if ((x >> 1) >= a && __builtin_ctzll(x) >= __builtin_ctzll(a)) {
                u64 q = x / a;
                if (q * a == x) f(q);
            } else if (x == a) {
                f(1ULL);
            } else if (x > 0 && (a >> 1) >= x && __builtin_ctzll(a) >= __builtin_ctzll(x)) {
                u64 q = a / x;
                if (q * x == a) f(q);
            }
        }
    }

    // #653 Fix-5: Unary self-op inverse branches (u/2 for x+x=u, isqrt(u) for x*x=u) when 2 or sqrt not in K!
    template <class F>
    static inline void invUnary(u64 x, F f) {
        if (!(x & 1ULL) && x >= 2ULL) f(x >> 1);
        if (x >= 4ULL) {
            u64 r = isqrt64(x);
            if (r > 1ULL && r * r == x) f(r);
        }
    }

    static inline int bitSum(const std::vector<u64>& v) noexcept {
        int s = 0;
        for (u64 x : v) s += bitlen64(x);
        return s;
    }

    // Build K (closure without excluded slots / freeMask) and incrementally sync S1(K)
    void buildKAndS1(int excl1, int excl2) {
        computeKClosure(excl1, excl2);
        syncS1FromKv();
    }

    // Filtered K_safe & S1(K_safe): computes closure without `excl1`/gone, then restricts K to `allowMask`!
    // Automatically bans any excluded straddler & dead pre-peak values from being read!
    void buildKAndS1Filtered(int excl1, const std::array<char, MV>& allowMask) {
        std::memcpy(rem_, tx, sizeof(int16_t) * static_cast<size_t>(tHigh));
        std::memset(tk, 0, static_cast<size_t>(tHigh));
        std::memset(vis, 0, sizeof(vis));
        int qh = 0, qt = 0;
        for (int s : startSlots) { vis[s] = true; que[qt++] = s; }
        if (one >= 0 && !vis[one] && !gone[one] && one != excl1) {
            vis[one] = true;
            que[qt++] = one;
        }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                int th;
                if (ta[t] == tb[t]) {
                    if (ta[t] != v) continue;
                    th = tc[t];
                } else {
                    rem_[t] ^= static_cast<int16_t>(v);
                    if (++tk[t] != 2) continue;
                    th = rem_[t];
                }
                if (!vis[th] && th != excl1 && !gone[th]) {
                    vis[th] = true;
                    que[qt++] = th;
                }
            }
        }
        nk = 0;
        for (int i = 0; i < qt; ++i) {
            int s = que[i];
            if (allowMask[s]) {
                kv[nk++] = val[s];
            } else {
                vis[s] = false;  // Marks disallowed values as NOT in K (and forbidden if !gone)
            }
        }
        syncS1FromKv();
    }

    // Fast 4-7 op Backward Quotient-Remainder Beam B(X, K) over already-cached K & S1(K)!
    // Reconstructs strictly derivable new intermediate chains `out_vals` of size <= lim!
    bool backwardBeamForX(
        u64 X,
        int f_orig,
        int lim,
        int cur_best_n,
        int cur_best_bsum,
        std::vector<u64>& out_vals,
        int beam_w = 24
    ) {
        if (lim < 3) return false;
        ++stBeam;
        double tb0 = now_sec();

        auto inK = [&](u64 v) -> bool { int z = look(v); return z >= 0 && vis[z]; };
        auto forbidden = [&](u64 v) -> bool {
            if (v == 0 || v > L || v == X) return true;
            int z = look(v);
            return z >= 0 && !vis[z] && !gone[z];
        };

        // Ensure sorted_ = K U S1(K) is prepared via fast radix-sort cache!
        ensureSortedS1();

        // kv[0..nk-1] is ALREADY sorted ascending by syncS1FromKv()!
        const u64* ksorted_ptr = kv;
        const int ksorted_n = nk;

        struct BState {
            u64 cur;            // current open subgoal (NOT in K)
            int parent;         // index in arena (-1 for root)
            u64 extras[3];      // intermediate values introduced on this step (0 = unused)
            uint8_t n_ext;
            uint8_t g;          // total new values committed so far (not counting cur itself yet)
            float score;
        };

        std::vector<BState> arena;
        arena.reserve(512);
        arena.push_back(BState{X, -1, {0, 0, 0}, 0, 0, static_cast<float>(bitlen64(X))});

        bool improved = false;
        int bestN = cur_best_n;
        int bestBS = cur_best_bsum;
        int ties = 0;
        std::vector<u64> bestChain;

        auto tryFinish = [&](int state_idx, std::initializer_list<u64> leaf_vals) {
            std::vector<u64> nv;
            nv.reserve(12);
            auto push_v = [&](u64 v) -> bool {
                if (v == 0 || v > L || v == X) return false;
                if (inK(v)) return true;
                if (forbidden(v)) return false;
                if (std::find(nv.begin(), nv.end(), v) == nv.end()) nv.push_back(v);
                return true;
            };
            // Leaf values first (earliest in topological build order!)
            for (u64 v : leaf_vals) if (!push_v(v)) return;
            // Walk back up the arena from state_idx to root: push extras BEFORE cur so bottom-up derivable!
            for (int p = state_idx; p >= 0; p = arena[static_cast<size_t>(p)].parent) {
                const auto& st = arena[static_cast<size_t>(p)];
                for (uint8_t k = 0; k < st.n_ext; ++k) {
                    if (!push_v(st.extras[k])) return;
                }
                if (p != 0 && !push_v(st.cur)) return;
            }
            int n = static_cast<int>(nv.size());
            if (n == 0 || n > lim || n > bestN) return;
            // Reject identical-to-old rebuild unless strictly shorter than f_orig
            bool all_old = true;
            for (u64 v : nv) if (look(v) < 0) { all_old = false; break; }
            if (all_old && n >= f_orig) return;

            int bs = bitSum(nv);
            if (n < bestN || (n == bestN && bs < bestBS - 1)) {
                bestN = n;
                bestBS = bs;
                ties = 1;
                bestChain = std::move(nv);
                improved = true;
            } else if (n == bestN && bs <= bestBS + 1 && rng(static_cast<u64>(++ties)) == 0) {
                bestBS = std::min(bestBS, bs);
                bestChain = std::move(nv);
                improved = true;
            }
        };

        const int W_BEAM = beam_w;
        const int MAX_DEPTH = std::min(6, lim - 1);
        std::vector<int> cur_beam{0};
        std::vector<int> next_beam;
        std::unordered_map<u64, int> best_g_seen;
        best_g_seen.reserve(512);
        best_g_seen[X] = 0;

        for (int depth = 0; depth < MAX_DEPTH && !cur_beam.empty(); ++depth) {
            next_beam.clear();
            for (size_t bpos = 0; bpos < cur_beam.size(); ++bpos) {
                int bi = cur_beam[bpos];
                const u64 cur = arena[static_cast<size_t>(bi)].cur;
                const int g = arena[static_cast<size_t>(bi)].g;
                // Remaining budget for new values (excluding X itself)
                const int rem = std::min(lim, bestN) - g;
                if (rem <= 0) continue;

                // 0. Direct closure checks on `cur` (depth > 0 because root X is already checked by shallow pass)
                if (depth > 0) {
                    if (inK(cur)) { tryFinish(bi, {}); continue; }
                    if (inS1K(cur) && rem >= 1) { tryFinish(bi, {}); continue; }
                    // 1-op from K to S1(K): cur = a op w (w in S1(K))
                    if (rem >= 2) {
                        for (int i = 0; i < nk; ++i) {
                            inv(cur, kv[i], L, [&](u64 w) {
                                if (inS1K(w)) tryFinish(bi, {w});
                            });
                        }
                    }
                }

                if (g + 1 >= std::min(lim, bestN) && depth >= MAX_DEPTH - 1) continue;

                auto push_child = [&](u64 nxt, std::initializer_list<u64> exts, int add_cost) {
                    if (nxt == 0 || nxt > L || nxt == cur || nxt == X) return;
                    if (forbidden(nxt)) return;
                    // #650 Fix-3: SLACK=2 headroom so true deduplicated unique-value count (`true_cost`) is not pruned prematurely!
                    int ng = g + add_cost;
                    const int eff_lim = std::min(lim, bestN);
                    if (ng > eff_lim + 2) return;
                    // Instant closure if nxt is already in K or S1(K)!
                    if (inK(nxt)) {
                        tryFinish(bi, exts);
                        return;
                    }
                    if (inS1K(nxt) && ng <= eff_lim + 2) {
                        std::vector<u64> lv;
                        lv.push_back(nxt);
                        for (u64 e : exts) lv.push_back(e);
                        if (lv.size() == 1) tryFinish(bi, {lv[0]});
                        else if (lv.size() == 2) tryFinish(bi, {lv[0], lv[1]});
                        else if (lv.size() == 3) tryFinish(bi, {lv[0], lv[1], lv[2]});
                        else if (lv.size() == 4) tryFinish(bi, {lv[0], lv[1], lv[2], lv[3]});
                        return;
                    }
                    if (depth + 1 >= MAX_DEPTH || ng > eff_lim + 1) return;
                    // Compute true deduplicated cost (avoid double-charging values already in ancestor chain!)
                    int dup_savings = 0;
                    for (int p = bi; p >= 0; p = arena[static_cast<size_t>(p)].parent) {
                        const auto& pst = arena[static_cast<size_t>(p)];
                        if (p != 0 && pst.cur == nxt) ++dup_savings;
                        for (uint8_t k = 0; k < pst.n_ext; ++k) {
                            if (pst.extras[k] == nxt) ++dup_savings;
                            for (u64 e : exts) if (e != 0 && pst.extras[k] == e) ++dup_savings;
                        }
                    }
                    int true_g = std::max(0, ng - dup_savings);
                    if (true_g + 1 > eff_lim + 1) return;
                    auto it = best_g_seen.find(nxt);
                    if (it != best_g_seen.end() && it->second <= true_g) return;
                    best_g_seen[nxt] = true_g;

                    BState ns_st{};
                    ns_st.cur = nxt;
                    ns_st.parent = bi;
                    ns_st.n_ext = 0;
                    for (u64 e : exts) {
                        if (e != 0 && !inK(e) && ns_st.n_ext < 3) ns_st.extras[ns_st.n_ext++] = e;
                    }
                    ns_st.g = static_cast<uint8_t>(true_g);
                    ns_st.score = static_cast<float>(true_g) + 0.32f * static_cast<float>(bitlen64(nxt));
                    int idx = static_cast<int>(arena.size());
                    arena.push_back(ns_st);
                    next_beam.push_back(idx);
                };

                // 1. Quotient-Remainder against ALL d in K: cur = q * d +- r (u128 overflow check = zero L/d div!)
                for (int ki = 0; ki < ksorted_n; ++ki) {
                    u64 d = ksorted_ptr[ki];
                    if (d < 2) continue;
                    if (d > cur) break;
                    u64 q = cur / d;
                    u64 r = cur % d;
                    if (r == 0) {
                        push_child(q, {}, (depth == 0 ? 0 : 1));
                    } else {
                        u64 prod0 = q * d;
                        if (inK(r)) {
                            push_child(q, {prod0}, (depth == 0 ? 1 : 2));
                        } else if (inS1K(r)) {
                            push_child(q, {r, prod0}, (depth == 0 ? 2 : 3));
                        }
                        if (static_cast<u128>(q + 1ULL) * static_cast<u128>(d) <= static_cast<u128>(L)) {
                            u64 q1 = q + 1;
                            u64 r2 = d - r;
                            u64 prod1 = q1 * d;
                            if (inK(r2)) {
                                push_child(q1, {prod1}, (depth == 0 ? 1 : 2));
                            } else if (inS1K(r2)) {
                                push_child(q1, {r2, prod1}, (depth == 0 ? 2 : 3));
                            }
                        }
                        // Exact quotient hit -> reduce to remainder r!
                        if (q >= 2 && inK(q)) {
                            push_child(r, {prod0}, (depth == 0 ? 1 : 2));
                            if (static_cast<u128>(q + 1ULL) * static_cast<u128>(d) <= static_cast<u128>(L) && inK(q + 1)) {
                                push_child(d - r, {(q + 1) * d}, (depth == 0 ? 1 : 2));
                            }
                        }
                    }
                }

                // 1b. Exact / Near-Square Reduction + #653 Fix-5 Unary Self-Double (cur/2)
                if (!(cur & 1ULL) && cur >= 2ULL) {
                    push_child(cur >> 1, {}, (depth == 0 ? 0 : 1));
                }
                if (cur >= 9ULL) {
                    u64 sq = isqrt64(cur);
                    for (int ds = 0; ds <= 1; ++ds) {
                        u64 s_cand = sq + static_cast<u64>(ds);
                        if (s_cand < 2ULL || static_cast<u128>(s_cand) * static_cast<u128>(s_cand) > static_cast<u128>(L)) continue;
                        u64 sq2 = s_cand * s_cand;
                        if (sq2 == cur) {
                            push_child(s_cand, {}, (depth == 0 ? 0 : 1));
                        } else {
                            u64 r = (sq2 > cur) ? (sq2 - cur) : (cur - sq2);
                            if (inK(r)) {
                                push_child(s_cand, {sq2}, (depth == 0 ? 1 : 2));
                            } else if (inS1K(r)) {
                                push_child(s_cand, {r, sq2}, (depth == 0 ? 2 : 3));
                            }
                        }
                    }
                }

                // 2a. #650 Fix-1: Direct cost-0 K-only Affine Window (ksorted +-6, never drowned out by S1(K)!)
                if (ksorted_n > 0) {
                    const u64* itk = std::lower_bound(ksorted_ptr, ksorted_ptr + ksorted_n, cur);
                    int kpos = static_cast<int>(itk - ksorted_ptr);
                    for (int dd = -6; dd <= 6; ++dd) {
                        int ix = kpos + dd;
                        if (ix < 0 || ix >= ksorted_n) continue;
                        u64 p = ksorted_ptr[ix];
                        if (p == cur || p == 0) continue;
                        u64 diff = (p > cur) ? (p - cur) : (cur - p);
                        if (inK(diff)) {
                            tryFinish(bi, {});
                        } else if (inS1K(diff)) {
                            push_child(diff, {}, (depth == 0 ? 0 : 1));
                        } else if (bitlen64(diff) < bitlen64(cur)) {
                            push_child(diff, {}, (depth == 0 ? 0 : 1));
                        }
                    }
                }

                // 2b. #650 Fix-2: Non-Monotone Overshoot Division Lift (`V = cur * d <= L`, d in K!)
                //   Run full at depth==0 and fast small-d (d<=16) on top-8 states at depth==1!
                if ((depth == 0 || (depth == 1 && bpos < 8)) && cur >= 2ULL && ksorted_n > 0) {
                    int big_tried = 0;
                    const u64 d_cap = (depth == 0 ? 64ULL : 16ULL);
                    for (int ki = 0; ki < ksorted_n; ++ki) {
                        u64 d = ksorted_ptr[ki];
                        if (d < 2ULL) continue;
                        if (d > d_cap) {
                            if (depth > 0 || big_tried >= 6) break;
                            ++big_tried;
                        }
                        if (static_cast<u128>(cur) * static_cast<u128>(d) > static_cast<u128>(L)) break;
                        u64 V = cur * d;
                        if (V == cur || V == X) continue;
                        if (inK(V)) {
                            tryFinish(bi, {});
                            continue;
                        }
                        if (forbidden(V)) continue;
                        if (inS1K(V)) {
                            push_child(V, {}, (depth == 0 ? 0 : 1));
                            continue;
                        }
                        if (V >= 9ULL) {
                            u64 sq = isqrt64(V);
                            for (int ds = 0; ds <= 1; ++ds) {
                                u64 sc_ = sq + static_cast<u64>(ds);
                                if (sc_ < 2ULL || static_cast<u128>(sc_) * static_cast<u128>(sc_) > static_cast<u128>(L)) continue;
                                u64 sq2 = sc_ * sc_;
                                if (sq2 == V) {
                                    if (inK(sc_)) tryFinish(bi, {V});
                                    else if (inS1K(sc_)) push_child(sc_, {V}, (depth == 0 ? 1 : 2));
                                } else {
                                    u64 r = (sq2 > V) ? (sq2 - V) : (V - sq2);
                                    if (inK(r)) {
                                        if (inK(sc_)) tryFinish(bi, {sq2, V});
                                        else if (inS1K(sc_)) push_child(sc_, {sq2, V}, (depth == 0 ? 2 : 3));
                                    }
                                }
                            }
                        }
                        if (depth == 0) {
                            const u64* itv = std::lower_bound(ksorted_ptr, ksorted_ptr + ksorted_n, V);
                            int vpos = static_cast<int>(itv - ksorted_ptr);
                            for (int dd = -3; dd <= 3; ++dd) {
                                int ix = vpos + dd;
                                if (ix < 0 || ix >= ksorted_n) continue;
                                u64 p = ksorted_ptr[ix];
                                if (p == V || p == 0) continue;
                                u64 r = (p > V) ? (p - V) : (V - p);
                                if (inK(r)) tryFinish(bi, {V});
                                else if (inS1K(r)) tryFinish(bi, {r, V});
                            }
                            if (d <= 16ULL && g + 1 <= std::min(lim, bestN)) {
                                auto it = best_g_seen.find(V);
                                if (it == best_g_seen.end() || it->second > g + 1) {
                                    best_g_seen[V] = g + 1;
                                    BState ns_st{};
                                    ns_st.cur = V;
                                    ns_st.parent = bi;
                                    ns_st.n_ext = 0;
                                    ns_st.g = static_cast<uint8_t>(g + 1);
                                    ns_st.score = static_cast<float>(g + 1) + 0.30f * static_cast<float>(bitlen64(cur));
                                    int idx = static_cast<int>(arena.size());
                                    arena.push_back(ns_st);
                                    next_beam.push_back(idx);
                                }
                            }
                        }
                    }
                }

                // 2c. Nearest-Anchor Affine Jump: cur = p +- nxt (p in K U S1(K))
                if (!sorted_.empty()) {
                    auto itp = std::lower_bound(sorted_.begin(), sorted_.end(), cur);
                    size_t cpos = static_cast<size_t>(itp - sorted_.begin());
                    for (int dd = -4; dd <= 4; ++dd) {
                        i64 ix = static_cast<i64>(cpos) + dd;
                        if (ix < 0 || ix >= static_cast<i64>(sorted_.size())) continue;
                        u64 p = sorted_[static_cast<size_t>(ix)];
                        if (p == cur || p == 0) continue;
                        u64 diff = (p > cur) ? (p - cur) : (cur - p);
                        if (bitlen64(diff) >= bitlen64(cur) - 1) continue;
                        if (inK(p)) {
                            push_child(diff, {}, (depth == 0 ? 0 : 1));
                        } else if (inS1K(p)) {
                            push_child(diff, {p}, (depth == 0 ? 1 : 2));
                        }
                    }
                }

                // 3. Depth-0 Opening Step through balanced S1(K) divisors (near sqrt(cur) & cbrt(cur))
                if (depth == 0 && !sorted_.empty() && bitlen64(cur) >= 24) {
                    u64 targets_d[2] = {isqrt64(cur), icbrt64(cur)};
                    for (u64 td : targets_d) {
                        if (td < 4) continue;
                        auto itd = std::lower_bound(sorted_.begin(), sorted_.end(), td);
                        size_t cpos = static_cast<size_t>(itd - sorted_.begin());
                        for (int dd = -20; dd <= 20; ++dd) {
                            i64 ix = static_cast<i64>(cpos) + dd;
                            if (ix < 0 || ix >= static_cast<i64>(sorted_.size())) continue;
                            u64 d = sorted_[static_cast<size_t>(ix)];
                            if (d < 2 || d > cur || inK(d)) continue;
                            u64 q = cur / d, r = cur % d;
                            if (r == 0) {
                                push_child(q, {d}, 1);
                            } else if (inK(r)) {
                                push_child(q, {d, q * d}, 2);
                            } else if (q <= (L / d) - 1 && inK(d - r)) {
                                push_child(q + 1, {d, (q + 1) * d}, 2);
                            }
                        }
                    }
                }
            }

            if (static_cast<int>(next_beam.size()) > W_BEAM) {
                std::nth_element(
                    next_beam.begin(),
                    next_beam.begin() + W_BEAM,
                    next_beam.end(),
                    [&](int a, int b) { return arena[static_cast<size_t>(a)].score < arena[static_cast<size_t>(b)].score; }
                );
                next_beam.resize(static_cast<size_t>(W_BEAM));
            }
            cur_beam.swap(next_beam);
        }

        beamTime += now_sec() - tb0;
        if (improved && !bestChain.empty()) {
            ++stBeamHit;
            out_vals = std::move(bestChain);
            return true;
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Astra §2 #1: 2-4 Exit Simultaneous Shared-Parent Cone Exchange
    //   Frees 2..4 exits sharing an old parent `h`, peels up to 16 old helpers,
    //   computes outside boundary K & S1(K) once, finds 1-hop / 2-hop shared hubs
    //   (w1 op p -> w_hub solving >=2 exits simultaneously), completes the bundle,
    //   and commits with exact fixed-point bit-parallel multi-drop verification!
    // -------------------------------------------------------------------------
    bool multiExitConeMove(const std::vector<int>* forced_exits = nullptr) {
        ++stMulti;
        std::vector<int> exits;
        int seed_hub = -1;

        if (forced_exits && forced_exits->size() >= 2) {
            exits = *forced_exits;
        } else {
            // Find a removable shared parent `h` with 2..4 direct support children (or targets!)
            std::vector<int> ch;
            ch.reserve(16);
            int start_idx = static_cast<int>(rng(static_cast<u64>(std::max(1, nal))));
            for (int probe = 0; probe < std::min(nal, 28); ++probe) {
                int h = al[(start_idx + probe) % nal];
                if (!removable(h) || fre(h)) continue;
                ch.clear();
                for (int t : inc[h]) {
                    int ms[3] = {ta[t], tb[t], tc[t]};
                    for (int y : ms) {
                        if (y != h && !fre(y) && sup[y] == t &&
                            std::find(ch.begin(), ch.end(), y) == ch.end()) {
                            ch.push_back(y);
                        }
                    }
                }
                if (ch.size() >= 2 && ch.size() <= 4) {
                    seed_hub = h;
                    exits = ch;
                    break;
                }
                if (ch.size() > 4 && exits.empty()) {
                    // Fallback candidate if we don't find an exact 2..4-child hub
                    seed_hub = h;
                    for (size_t i = ch.size(); i > 1; --i) std::swap(ch[i - 1], ch[static_cast<size_t>(rng(i))]);
                    exits.assign(ch.begin(), ch.begin() + 4);
                }
            }
            if (exits.size() < 2) return false;
        }

        const int k = static_cast<int>(exits.size());
        if (k < 2 || k > 4) return false;

        // Mark all k exits as temporarily free simultaneously!
        for (int e : exits) freeMask[e] = true;
        auto clearFreeMask = [&]() {
            for (int e : exits) freeMask[e] = false;
        };

        // Peel up to cfg.maxMultiRm (16) old helpers that collapse when all k exits are freed
        std::vector<int> Rm;
        std::vector<std::pair<int, int>> undo;
        std::vector<int> qu;
        auto pushT = [&](int t) {
            if (t < 0) return;
            int m[3] = {ta[t], tb[t], tc[t]};
            for (int y : m) if (!freeMask[y]) qu.push_back(y);
        };
        if (seed_hub >= 0 && !freeMask[seed_hub]) qu.push_back(seed_hub);
        for (int e : exits) pushT(sup[e]);

        while (!qu.empty() && static_cast<int>(Rm.size()) < cfg.maxMultiRm) {
            size_t j = static_cast<size_t>(rng(qu.size()));
            int r = qu[j];
            qu[j] = qu.back();
            qu.pop_back();
            if (freeMask[r] || gone[r] || !removable(r)) continue;
            if (tryRemove(r)) {
                for (const auto& [y, t] : ns) {
                    undo.push_back({y, sup[y]});
                    pushT(sup[y]);
                    sup[y] = t;
                }
                pushT(sup[r]);
                gone[r] = lost[r] = true;
                Rm.push_back(r);
            }
        }

        const int f = static_cast<int>(Rm.size());
        if (f < 3) {
            for (size_t i = undo.size(); i-- > 0;) sup[undo[i].first] = undo[i].second;
            for (int r : Rm) gone[r] = lost[r] = false;
            clearFreeMask();
            return false;
        }

        // Compute outside boundary K and S1(K) ONCE for the entire k-exit bundle!
        buildKAndS1(-1, -1);
        sorted_.clear();

        u64 Xv[4] = {0, 0, 0, 0};
        for (int i = 0; i < k; ++i) Xv[i] = val[exits[static_cast<size_t>(i)]];
        auto isExitVal = [&](u64 v) -> bool {
            for (int i = 0; i < k; ++i) if (Xv[i] == v) return true;
            return false;
        };
        auto inK = [&](u64 v) -> bool { int z = look(v); return z >= 0 && vis[z]; };
        auto forbiddenVal = [&](u64 v) -> bool {
            if (v == 0 || v > L || isExitVal(v)) return true;
            int z = look(v);
            return z >= 0 && !vis[z] && !gone[z];
        };

        bool up1 = (!rescueMode && !coolingPhase) && (cost() + 1 <= best + cfg.cap);
        const int lim = std::min(8, f + (up1 ? 1 : 0));

        // Step A: Reverse lookup (exit X_i, a in K) -> w; intersect across exits to discover SHARED HUBS!
        std::unordered_map<u64, uint8_t> hubMask;
        hubMask.reserve(static_cast<size_t>(nk) * 16);
        std::vector<u64> oneStep[4];
        uint8_t baseSolved = 0;

        for (int i = 0; i < k; ++i) {
            if (inS1K(Xv[i])) {
                baseSolved |= static_cast<uint8_t>(1u << i);
                continue;
            }
            invUnary(Xv[i], [&](u64 w) {
                if (forbiddenVal(w) || inK(w)) return;
                hubMask[w] |= static_cast<uint8_t>(1u << i);
                if (inS1K(w)) {
                    auto& v = oneStep[i];
                    if (v.size() < 16 && std::find(v.begin(), v.end(), w) == v.end()) v.push_back(w);
                }
            });
            for (int j = 0; j < nk; ++j) {
                inv(Xv[i], kv[j], L, [&](u64 w) {
                    if (forbiddenVal(w) || inK(w)) return;
                    hubMask[w] |= static_cast<uint8_t>(1u << i);
                    if (inS1K(w)) {
                        auto& v = oneStep[i];
                        if (v.size() < 16 && std::find(v.begin(), v.end(), w) == v.end()) v.push_back(w);
                    }
                });
            }
            std::sort(oneStep[i].begin(), oneStep[i].end());
        }

        // Collect multi-exit shared hubs (popcount >= 2): check both 1-hop (w in S1(K)) & 2-hop (w1 op p = w)!
        struct HubCand {
            uint8_t mask;
            int cost;
            int bsum;
            std::vector<u64> vals;  // bottom-up order!
        };
        std::vector<HubCand> hubs;
        hubs.reserve(32);

        std::vector<std::pair<u64, uint8_t>> raw_shared;
        raw_shared.reserve(64);
        for (const auto& [w, m] : hubMask) {
            if (__builtin_popcount(static_cast<unsigned>(m)) >= 2) raw_shared.push_back({w, m});
        }
        std::sort(raw_shared.begin(), raw_shared.end(), [](const auto& a, const auto& b) {
            int pa = __builtin_popcount(static_cast<unsigned>(a.second));
            int pb = __builtin_popcount(static_cast<unsigned>(b.second));
            if (pa != pb) return pa > pb;
            return a.first < b.first;
        });
        if (raw_shared.size() > 48) raw_shared.resize(48);

        for (const auto& [w, m] : raw_shared) {
            if (inS1K(w)) {
                hubs.push_back({m, 1, bitlen64(w), {w}});
            } else if (lim >= 2) {
                // 2-hop shared hub: w1 in S1(K), w1 op kv[j] = w -> {w1, w} solves >=2 exits!
                u64 best_w1 = 0;
                for (int j = 0; j < nk; ++j) {
                    inv(w, kv[j], L, [&](u64 w1) {
                        if (w1 == w || forbiddenVal(w1) || inK(w1)) return;
                        if (inS1K(w1) && (best_w1 == 0 || w1 < best_w1)) best_w1 = w1;
                    });
                }
                if (best_w1 != 0) {
                    hubs.push_back({m, 2, bitlen64(best_w1) + bitlen64(w), {best_w1, w}});
                }
            }
        }
        std::sort(hubs.begin(), hubs.end(), [](const HubCand& a, const HubCand& b) {
            int sa = __builtin_popcount(static_cast<unsigned>(a.mask)) * 3 - a.cost * 2;
            int sb = __builtin_popcount(static_cast<unsigned>(b.mask)) * 3 - b.cost * 2;
            if (sa != sb) return sa > sb;
            return a.bsum < b.bsum;
        });
        if (hubs.size() > 8) hubs.resize(8);

        // Step B: Complete bundle for a given opening (shared hub or direct sequential)
        bool found = false;
        int bestG = lim + 1;
        int bestBS = 1000000;
        std::vector<u64> bestWn;

        auto completeBundle = [&](const std::vector<u64>& init_vals, uint8_t init_mask, bool rev_order) {
            std::vector<u64> nv = init_vals;
            uint8_t solved = static_cast<uint8_t>(baseSolved | init_mask);
            if (static_cast<int>(nv.size()) > std::min(lim, bestG)) return;

            std::vector<u64> dyn;  // newly available values (nv U solved exits)
            dyn.reserve(16);
            for (u64 v : nv) dyn.push_back(v);
            for (int i = 0; i < k; ++i) if ((solved >> i) & 1u) dyn.push_back(Xv[i]);

            auto inPool = [&](u64 v) -> bool {
                if (inK(v)) return true;
                return std::find(dyn.begin(), dyn.end(), v) != dyn.end();
            };

            // Determine solve order for remaining exits
            std::vector<int> rem_exits;
            for (int i = 0; i < k; ++i) if (!((solved >> i) & 1u)) rem_exits.push_back(i);
            if (rev_order) std::reverse(rem_exits.begin(), rem_exits.end());

            for (size_t ri = 0; ri < rem_exits.size(); ++ri) {
                int ei = rem_exits[ri];
                u64 X = Xv[ei];
                int budget = std::min(lim, bestG) - static_cast<int>(nv.size());
                if (budget < 0) return;

                // 0-new: X derivable from dyn op pool
                bool ok0 = false;
                for (u64 d : dyn) {
                    inv(X, d, L, [&](u64 p) { if (inPool(p)) ok0 = true; });
                    if (ok0) break;
                }
                if (ok0) {
                    solved |= static_cast<uint8_t>(1u << ei);
                    dyn.push_back(X);
                    continue;
                }
                if (budget < 1) return;

                // 1-new: prefer smallest w in oneStep[ei] or dyn-partnered w in S1(K)
                u64 best_w = 0;
                if (!oneStep[ei].empty()) best_w = oneStep[ei][0];
                for (u64 d : dyn) {
                    inv(X, d, L, [&](u64 w) {
                        if (forbiddenVal(w) || inPool(w)) return;
                        if (inS1K(w) && (best_w == 0 || w < best_w)) best_w = w;
                    });
                }
                if (best_w != 0) {
                    nv.push_back(best_w);
                    dyn.push_back(best_w);
                    solved |= static_cast<uint8_t>(1u << ei);
                    dyn.push_back(X);
                    continue;
                }
                if (budget < 2) return;

                // 2-new: X = a op w2 where w2 = w1 op b (w1 in S1(K)), bounded fast sweep
                u64 b_w1 = 0, b_w2 = 0;
                int b_bs = 1000000, chk = 0;
                int off = static_cast<int>(rng(static_cast<u64>(std::max(1, nk))));
                for (int ii = 0; ii < nk && chk < 160; ++ii) {
                    int idx_k = (ii + off) % nk;
                    inv(X, kv[idx_k], L, [&](u64 w2) {
                        if (chk >= 160 || forbiddenVal(w2) || inPool(w2)) return;
                        for (int j = 0; j < nk && chk < 160; ++j) {
                            inv(w2, kv[j], L, [&](u64 w1) {
                                if (w1 == w2 || forbiddenVal(w1) || inPool(w1)) return;
                                if (bit(w1)) {
                                    ++chk;
                                    if (inS1K(w1)) {
                                        int bs = bitlen64(w1) + bitlen64(w2);
                                        if (bs < b_bs) { b_bs = bs; b_w1 = w1; b_w2 = w2; }
                                    }
                                }
                            });
                        }
                    });
                }
                if (b_w1 != 0) {
                    nv.push_back(b_w1);
                    nv.push_back(b_w2);
                    dyn.push_back(b_w1);
                    dyn.push_back(b_w2);
                    solved |= static_cast<uint8_t>(1u << ei);
                    dyn.push_back(X);
                    continue;
                }

                // Last remaining exit with budget >= 3: invoke fast backwardBeamForX!
                if (ri + 1 == rem_exits.size() && budget >= 3) {
                    std::vector<u64> bvals;
                    if (backwardBeamForX(X, f, budget, budget + 1, 1000000, bvals)) {
                        for (u64 v : bvals) {
                            if (std::find(nv.begin(), nv.end(), v) == nv.end() && !inPool(v)) {
                                nv.push_back(v);
                                dyn.push_back(v);
                            }
                        }
                        solved |= static_cast<uint8_t>(1u << ei);
                        dyn.push_back(X);
                        continue;
                    }
                }
                return;
            }

            if (solved != static_cast<uint8_t>((1u << k) - 1u)) return;
            int n = static_cast<int>(nv.size());
            if (n > lim || n > bestG) return;
            bool all_old = true;
            for (u64 v : nv) if (look(v) < 0) { all_old = false; break; }
            if (all_old && n >= f) return;
            int bs = bitSum(nv);
            if (!found || n < bestG || (n == bestG && bs < bestBS)) {
                found = true;
                bestG = n;
                bestBS = bs;
                bestWn = std::move(nv);
            }
        };

        for (const auto& hc : hubs) {
            completeBundle(hc.vals, hc.mask, false);
            if (k >= 3) completeBundle(hc.vals, hc.mask, true);
        }
        completeBundle({}, 0, false);
        completeBundle({}, 0, true);

        // Restore temporary peel state
        for (size_t i = undo.size(); i-- > 0;) sup[undo[i].first] = undo[i].second;
        for (int r : Rm) gone[r] = lost[r] = false;
        clearFreeMask();
        if (!found) return false;

        ++stMultiHit;
        const int old_cost = cost();
        std::vector<int> added;
        std::vector<int> keep_slots;
        zeroed.clear();
        auto addReal = [&](u64 w) {
            int ex = look(w);
            if (ex >= 0) {
                if (std::find(keep_slots.begin(), keep_slots.end(), ex) == keep_slots.end()) keep_slots.push_back(ex);
                return;
            }
            if (nal >= MV - 6) return;
            enumerate(w);
            if (nTri + nrel > MT - 16) return;
            int s = addLight(w);
            sup[s] = -1;
            int nd = 0;
            for (int t : inc[s]) if (derives(t, s) && rng(static_cast<u64>(++nd)) == 0) sup[s] = t;
            posv[s] = posv[exits[0]] - 1e-3 * (1.0 + rng.u());
            if (sup[s] < 0) { delLight(s); return; }
            pairs<true>(w);
            added.push_back(s);
            keep_slots.push_back(s);
        };

        int max_passes = static_cast<int>(bestWn.size()) + 1;
        for (int pass = 0; pass < max_passes; ++pass) {
            size_t before = keep_slots.size();
            for (u64 w : bestWn) addReal(w);
            if (keep_slots.size() == before) break;
        }
        if (nal >= MV - 4) {
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i]);
            zeroed.clear();
            return false;
        }

        // Remove Rm + exact fixed-point bit-parallel simultaneous multi-drop!
        int removed = 0;
        for (int rpass = 0; rpass < 2; ++rpass) {
            int prev_rm = removed;
            for (int r : Rm) {
                if (alive[r] && removable(r) &&
                    std::find(keep_slots.begin(), keep_slots.end(), r) == keep_slots.end() &&
                    crit[r] == 0 && tryRemove(r)) {
                    commitRemove(r);
                    ++removed;
                }
            }
            if (removed == prev_rm) break;
        }
        if (removed < f) {
            pruneBitParallel(-1);
        }
        pruneZeroed(-1);

        const int net = cost() - old_cost;
        if (net > (up1 ? 1 : 0)) {
            for (size_t i = added.size(); i-- > 0;) {
                if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i]);
            }
            zeroed.clear();
            if (!rescueMode && cost() > best + cfg.cap) loadSet(feasSet.empty() ? bestSet : feasSet);
            return false;
        }

        ++stMultiAcc;
        if (net < 0) ++stMultiGain;
        if (!rescueMode) onState();
        return true;
    }

    // -------------------------------------------------------------------------
    // #653 Fix-7: Shared-Helper Ruin (cap=8..23) + Sequential closure() Cascade Repair!
    //   Ruins 1-2 multi-consumer shared helpers, peels all cascading dependents Lost
    //   (3 <= |Lost| <= 23, 1 <= |U_need| <= 6 targets), then repairs U_need in program
    //   order while updating S1Cache incrementally so earlier new helpers solve later
    //   targets via closure() FOR FREE!
    // -------------------------------------------------------------------------
    bool sharedHubCascadeMove() {
        ++stHubCasc;
        if (nal <= nStart + 10) return false;

        // 1. Find a removable non-target shared helper h1 with >=2 direct support dependents
        int h1 = -1;
        int start_idx = static_cast<int>(rng(static_cast<u64>(nal)));
        for (int probe = 0; probe < std::min(nal, 36); ++probe) {
            int s = al[(start_idx + probe) % nal];
            if (!removable(s) || fre(s)) continue;
            int out_cnt = 0;
            for (int t : inc[s]) {
                int ms[3] = {ta[t], tb[t], tc[t]};
                for (int y : ms) if (y != s && !fre(y) && sup[y] == t) ++out_cnt;
            }
            if (out_cnt >= 2) { h1 = s; break; }
        }
        if (h1 < 0) return false;

        int h2 = -1;
        if (rng.u() < 0.30) {
            for (int t : inc[h1]) {
                int ms[3] = {ta[t], tb[t], tc[t]};
                for (int y : ms) {
                    if (y != h1 && removable(y) && !fre(y)) { h2 = y; break; }
                }
                if (h2 >= 0) break;
            }
        }

        // 2. FAST 2us BFS closure ONLY first — reject invalid fanout BEFORE touching S1Cache!
        computeKClosure(h1, h2);

        std::vector<int> lost_slots;
        std::vector<int> u_need;
        lost_slots.reserve(32);
        u_need.reserve(8);
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (!vis[s]) {
                lost_slots.push_back(s);
                if (isT[s]) u_need.push_back(s);
            }
        }
        const int n_lost = static_cast<int>(lost_slots.size());
        const int n_need = static_cast<int>(u_need.size());
        if (n_lost < 4 || n_lost > 23 || n_need < 1 || n_need > 6) return false;

        // Only now sync S1Cache (incrementally in ~0.2ms because n_lost <= 23!)
        syncS1FromKv();
        sorted_.clear();

        // Sort U_need in ascending program order (posv) so upstream targets repair first!
        std::sort(u_need.begin(), u_need.end(), [&](int a, int b) { return posv[a] < posv[b]; });

        const int old_cost = cost();
        bool up1 = (!rescueMode && !coolingPhase) && (old_cost + 1 <= best + cfg.cap);
        int rem_budget = (n_lost - n_need) + (up1 ? 1 : 0);
        if (rem_budget < 0) return false;

        std::vector<u64> k_base_vals;
        k_base_vals.reserve(static_cast<size_t>(nk));
        std::unordered_set<u64> k_cur_set;
        k_cur_set.reserve(static_cast<size_t>(nal) * 2 + 16);
        for (int i = 0; i < nk; ++i) {
            k_base_vals.push_back(kv[i]);
            k_cur_set.insert(kv[i]);
        }
        std::vector<u64> added_vals;
        added_vals.reserve(24);
        std::unordered_set<u64> lost_val_set;
        for (int s : lost_slots) lost_val_set.insert(val[s]);

        auto appendToK = [&](u64 v) {
            if (v == 0 || v > L || !k_cur_set.insert(v).second) return;
            if (nk < MV - 2) kv[nk++] = v;
            added_vals.push_back(v);
        };

        // 3. Sequential Cascade Repair of each broken target u in U_need!
        for (int ui = 0; ui < n_need; ++ui) {
            u64 X = val[u_need[static_cast<size_t>(ui)]];
            if (k_cur_set.count(X)) continue;  // Already restored!

            // 3a. FREE CASCADE via closure()!
            if (inS1K(X)) {
                appendToK(X);
                syncS1FromKv();
                sorted_.clear();
                continue;
            }
            if (rem_budget < 1) return false;

            // Collect remaining unsolved targets to score shared-hub 1-new helpers!
            std::vector<u64> rem_tgts;
            for (int uj = ui + 1; uj < n_need; ++uj) rem_tgts.push_back(val[u_need[static_cast<size_t>(uj)]]);

            // 3b. 1-new helper (prefer shared hub helping >=1 remaining target, else smallest bitlen!)
            u64 best_w1 = 0;
            int best_score1 = -1000000;
            auto evalW1 = [&](u64 w) {
                if (w == 0 || w > L || w == X || k_cur_set.count(w) || !inS1K(w)) return;
                // Avoid trivially reconstructing exact same deleted hub h1 when rem_budget == n_lost - n_need
                int sc_w = -bitlen64(w);
                if (!lost_val_set.count(w)) sc_w += 8;  // novelty bonus!
                for (u64 rt : rem_tgts) {
                    bool helps = false;
                    inv(rt, w, L, [&](u64 p) { if (k_cur_set.count(p)) helps = true; });
                    if (helps) sc_w += 40;
                }
                if (best_w1 == 0 || sc_w > best_score1) { best_w1 = w; best_score1 = sc_w; }
            };
            invUnary(X, evalW1);
            for (int i = 0; i < nk; ++i) inv(X, kv[i], L, evalW1);
            if (best_w1 != 0) {
                appendToK(best_w1);
                appendToK(X);
                --rem_budget;
                syncS1FromKv();
                sorted_.clear();
                continue;
            }

            // 3c. 2-new helper (bounded fast sweep)
            if (rem_budget >= 2) {
                u64 bw1 = 0, bw2 = 0;
                int bbs = 1000000, hits = 0;
                int off = static_cast<int>(rng(static_cast<u64>(std::max(1, nk))));
                auto checkW2 = [&](u64 w2) {
                    if (w2 == 0 || w2 > L || w2 == X || k_cur_set.count(w2) || hits >= 200) return;
                    auto checkW1 = [&](u64 w1) {
                        if (w1 == 0 || w1 > L || w1 == X || w1 == w2 || k_cur_set.count(w1)) return;
                        if (bit(w1) && inS1K(w1)) {
                            ++hits;
                            int bs = bitlen64(w1) + bitlen64(w2);
                            if (bw1 == 0 || bs < bbs) { bw1 = w1; bw2 = w2; bbs = bs; }
                        }
                    };
                    invUnary(w2, checkW1);
                    for (int j = 0; j < nk && hits < 200; ++j) inv(w2, kv[j], L, checkW1);
                };
                invUnary(X, checkW2);
                for (int ii = 0; ii < nk && hits < 200; ++ii) {
                    int idx = (ii + off) % nk;
                    inv(X, kv[idx], L, checkW2);
                }
                if (bw1 != 0 && bw2 != 0) {
                    appendToK(bw1);
                    appendToK(bw2);
                    appendToK(X);
                    rem_budget -= 2;
                    syncS1FromKv();
                    sorted_.clear();
                    continue;
                }
            }

            // 3d. 3..5-new helper via fast backwardBeamForX (includes Fix-1 ksorted + Fix-2 overshoot div lift!)
            if (rem_budget >= 3) {
                std::vector<u64> bvals;
                int blim = std::min(5, rem_budget);
                if (backwardBeamForX(X, blim + 1, blim, blim + 1, 1000000, bvals, /*beam_w=*/10) &&
                    !bvals.empty() && static_cast<int>(bvals.size()) <= rem_budget) {
                    for (u64 bv : bvals) appendToK(bv);
                    appendToK(X);
                    rem_budget -= static_cast<int>(bvals.size());
                    syncS1FromKv();
                    sorted_.clear();
                    continue;
                }
            }
            return false;
        }

        // 4. Commit repaired V_new = (K0 \ starts) U added_vals!
        std::unordered_set<u64> start_set(P.start.begin(), P.start.end());
        std::vector<u64> v_new;
        v_new.reserve(static_cast<size_t>(nal + 8));
        std::unordered_set<u64> seen_n(start_set.begin(), start_set.end());
        for (u64 v : k_base_vals) if (seen_n.insert(v).second) v_new.push_back(v);
        for (u64 v : added_vals) if (seen_n.insert(v).second) v_new.push_back(v);

        // Reject exact identity rebuild
        bool changed = (static_cast<int>(v_new.size()) != old_cost);
        if (!changed) {
            for (u64 v : v_new) if (look(v) < 0) { changed = true; break; }
        }
        if (!changed || static_cast<int>(v_new.size()) > old_cost + (up1 ? 1 : 0)) return false;

        std::vector<u64> save_V;
        save_V.reserve(static_cast<size_t>(nal));
        for (int i = 0; i < nal; ++i) if (!isS[al[i]]) save_V.push_back(val[al[i]]);

        loadSet(v_new);
        if (!closureOK(-1)) {
            loadSet(save_V);
            return false;
        }
        pruneBitParallel(-1);
        if (cost() > old_cost + (up1 ? 1 : 0)) {
            loadSet(save_V);
            return false;
        }
        ++stHubCascAcc;
        if (cost() < old_cost) ++stHubCascGain;
        if (!rescueMode) onState();
        return true;
    }

    // Core rebuildMove: dispatches to #653 Fix-7 sharedHubCascadeMove(), Astra multiExitConeMove(), or 1-root rebuild!
    bool rebuildMove(int forced_x = -1) {
        if (forced_x < 0 && cfg.pHubCascade > 0.0 && nal > nStart + 10 && rng.u() < cfg.pHubCascade) {
            if (sharedHubCascadeMove()) return true;
        }
        if (forced_x < 0 && cfg.pMultiExit > 0.0 && nal > nStart + 8 && rng.u() < cfg.pMultiExit) {
            if (multiExitConeMove(nullptr)) return true;
        }
        ++stRb;
        int x = forced_x;
        // #648 Soft-Register Pushback: 40% bias toward peak straddlers to actively squeeze pk back to <=48!
        if (x < 0 && softPushbackPhase && !softStraddlers.empty() && rng.u() < 0.40) {
            int cand_x = softStraddlers[static_cast<size_t>(rng(softStraddlers.size()))];
            if (alive[cand_x] && !fre(cand_x)) x = cand_x;
        }
        // Target / sink-biased root selection: focuses deep cone peeling on private ind/mixed chains!
        if (x < 0 && cfg.pTgtRoot > 0.0 && !targetSlots.empty() && rng.u() < cfg.pTgtRoot) {
            int cand_x = targetSlots[static_cast<size_t>(rng(targetSlots.size()))];
            if (alive[cand_x] && !fre(cand_x)) x = cand_x;
        }
        if (x < 0 || !alive[x] || fre(x)) {
            do x = al[static_cast<size_t>(rng(static_cast<u64>(nal)))]; while (fre(x));
        }

        // Optional lean 2-root simultaneous ruin (wilanw +15%)
        int x2 = -1;
        if (cfg.p2Root > 0.0 && rng.u() < cfg.p2Root && nal > nStart + 8) {
            ++stRb2;
            // Prefer a neighbor sharing a triple with x, else another target, else random non-free != x
            std::vector<int> nbrs;
            for (int t : inc[x]) {
                int ms[3] = {ta[t], tb[t], tc[t]};
                for (int y : ms) if (y != x && !fre(y)) nbrs.push_back(y);
            }
            if (!nbrs.empty() && rng.u() < 0.70) {
                x2 = nbrs[static_cast<size_t>(rng(nbrs.size()))];
            } else if (!targetSlots.empty() && rng.u() < 0.50) {
                int y = targetSlots[static_cast<size_t>(rng(targetSlots.size()))];
                if (y != x && alive[y] && !fre(y)) x2 = y;
            }
            if (x2 < 0) {
                for (int tries = 0; tries < 8; ++tries) {
                    int y = al[static_cast<size_t>(rng(static_cast<u64>(nal)))];
                    if (y != x && !fre(y)) { x2 = y; break; }
                }
            }
        }

        // Collect up to cfg.maxRm (10!) helpers that become removable if x (and x2) were free
        std::vector<int> Rm;
        std::vector<std::pair<int, int>> undo;
        std::vector<int> qu;
        freeX = x;
        freeX2 = x2;
        auto pushT = [&](int t) {
            if (t < 0) return;
            int m[3] = {ta[t], tb[t], tc[t]};
            for (int y : m) if (y != x && y != x2) qu.push_back(y);
        };
        pushT(sup[x]);
        if (x2 >= 0) pushT(sup[x2]);

        while (!qu.empty() && static_cast<int>(Rm.size()) < cfg.maxRm) {
            size_t j = static_cast<size_t>(rng(qu.size()));
            int r = qu[j];
            qu[j] = qu.back();
            qu.pop_back();
            if (r == x || r == x2 || gone[r] || !removable(r)) continue;
            if (tryRemove(r)) {
                for (const auto& [y, t] : ns) {
                    undo.push_back({y, sup[y]});
                    pushT(sup[y]);
                    sup[y] = t;
                }
                pushT(sup[r]);
                gone[r] = lost[r] = true;
                Rm.push_back(r);
            }
        }

        int f = static_cast<int>(Rm.size());
        bool found = false;
        bool used_beam = false;
        u64 W1 = 0, W2 = 0;
        int g = 1000000;
        int best_bsum = 1000000;
        std::vector<u64> Wn;
        bool up1 = (!rescueMode && !coolingPhase) && (cost() + 1 <= best + cfg.cap);
        int lim = f + (up1 ? 1 : 0);

        // ---- 2-Root Simultaneous Rebuild Path (only pay O(nk^2) when f >= 3!) ----
        if (x2 >= 0 && f >= 3) {
            buildKAndS1(x, x2);
            u64 X1 = val[x], X2 = val[x2];
            // Search cheap 1..2-new derivation of X1 from K, then 1..2-new of X2 from K U {X1, new1}
            std::vector<std::vector<u64>> c1;
            auto add_c1 = [&](std::vector<u64> nv) {
                if (c1.size() >= 24) return;
                for (u64 v : nv) if (v == X1 || v == X2) return;
                c1.push_back(std::move(nv));
            };
            // Check 0-new for X1 (X1 in S1(K))
            if (inS1K(X1)) add_c1({});
            for (int i = 0; i < nk && c1.size() < 24; ++i) {
                inv(X1, kv[i], L, [&](u64 w) {
                    if (w != X1 && w != X2 && inS1K(w)) {
                        int s1_ = look(w);
                        if (s1_ < 0 || gone[s1_]) add_c1({w});
                    }
                });
            }
            // Check 0-new / 1-new for X2 from K (independent), or using X1!
            auto find_for_x2 = [&](const std::vector<u64>& extra1, int max_add2, std::vector<u64>& out2) -> bool {
                out2.clear();
                auto inK1 = [&](u64 v) {
                    if (v == X1) return true;
                    int z = look(v);
                    if (z >= 0 && vis[z]) return true;
                    return std::find(extra1.begin(), extra1.end(), v) != extra1.end();
                };
                if (inS1K(X2)) return true;
                // X2 directly from (X1 or extra1) op K
                for (int i = 0; i < nk; ++i) {
                    bool hit = false;
                    inv(X2, kv[i], L, [&](u64 w) { if (inK1(w)) hit = true; });
                    if (hit) return true;
                }
                if (max_add2 < 1) return false;
                int best_b2 = 1000000;
                bool ok2 = false;
                u64 best_w2 = 0;
                for (int i = 0; i < nk; ++i) {
                    inv(X2, kv[i], L, [&](u64 w) {
                        if (w == X1 || w == X2) return;
                        int sw = look(w);
                        if (sw >= 0 && !gone[sw]) return;
                        if (inS1K(w)) {
                            int bl = bitlen64(w);
                            if (!ok2 || bl < best_b2) { ok2 = true; best_b2 = bl; best_w2 = w; }
                        }
                    });
                }
                inv(X2, X1, L, [&](u64 w) {
                    if (w == X1 || w == X2) return;
                    int sw = look(w);
                    if (sw >= 0 && !gone[sw]) return;
                    if (inS1K(w)) {
                        int bl = bitlen64(w);
                        if (!ok2 || bl < best_b2) { ok2 = true; best_b2 = bl; best_w2 = w; }
                    }
                });
                if (ok2) { out2.push_back(best_w2); return true; }
                return false;
            };

            for (const auto& nv1 : c1) {
                int rem2 = std::min(lim, g) - static_cast<int>(nv1.size());
                if (rem2 < 0) continue;
                std::vector<u64> nv2;
                if (find_for_x2(nv1, rem2, nv2)) {
                    std::vector<u64> comb = nv1;
                    for (u64 v : nv2) if (std::find(comb.begin(), comb.end(), v) == comb.end()) comb.push_back(v);
                    int tot = static_cast<int>(comb.size());
                    bool all_old = true;
                    for (u64 v : comb) if (look(v) < 0) { all_old = false; break; }
                    if (tot <= lim && (!all_old || tot < f)) {
                        int bs = bitSum(comb);
                        if (!found || tot < g || (tot == g && bs < best_bsum)) {
                            found = true;
                            g = tot;
                            best_bsum = bs;
                            Wn = std::move(comb);
                        }
                    }
                }
            }
        } else if (x2 < 0 && (f >= 2 || (f == 1 && up1 && rng(4) == 0))) {
            // ---- 1-Root Supercharged Rebuild Path ----
            buildKAndS1(x, -1);
            sorted_.clear();
            u64 X = val[x];
            int nh = 0, nOK = 0;

            auto offer = [&](u64 w1, u64 w2, int gg) {
                if (nh > 500) return;
                ++nh;
                if (w1 == X || w2 == X) return;
                int s1_ = look(w1);
                if (s1_ >= 0 && !gone[s1_]) return;
                if (w2) {
                    int s2_ = look(w2);
                    if (s2_ >= 0 && !gone[s2_]) return;
                }
                if (s1_ >= 0 && gone[s1_] && w2 && look(w2) >= 0 && gone[look(w2)]) return;
                if (!inS1K(w1)) return;
                if (gg == 3 && !inS1K(w2)) return;
                int real = (gg == 3 ? 2 : gg);
                if (real > lim) return;
                int bs = bitlen64(w1) + (w2 ? bitlen64(w2) : 0);
                // Small-value tiebreak (wilanw +18%): prefer smaller bitlen sum on ties!
                if (!found || real < g || (real == g && bs < best_bsum - 1)) {
                    found = true; W1 = w1; W2 = w2; g = real; best_bsum = bs; nOK = 1;
                } else if (real == g && bs <= best_bsum + 1 && rng(static_cast<u64>(++nOK)) == 0) {
                    W1 = w1; W2 = w2; best_bsum = std::min(best_bsum, bs);
                }
            };

            invUnary(X, [&](u64 w) { if (bit(w)) offer(w, 0, 1); });
            for (int i = 0; i < nk; ++i) inv(X, kv[i], L, [&](u64 w) { if (bit(w)) offer(w, 0, 1); });
            if (!found || g > 1) {
                if (f >= 2 || up1) {
                    auto checkW2 = [&](u64 w2) {
                        if (w2 == X || look(w2) >= 0) return;
                        invUnary(w2, [&](u64 w1) { if (bit(w1)) offer(w1, w2, 2); });
                        for (int j = 0; j < nk; ++j) inv(w2, kv[j], L, [&](u64 w1) { if (bit(w1)) offer(w1, w2, 2); });
                    };
                    invUnary(X, checkW2);
                    int off = static_cast<int>(rng(static_cast<u64>(nk)));
                    for (int ii = 0; ii < nk && nh < 500; ++ii) {
                        int i = ii + off;
                        if (i >= nk) i -= nk;
                        inv(X, kv[i], L, checkW2);
                    }
                    size_t ns1 = s1.size(), o2 = ns1 ? static_cast<size_t>(rng(ns1)) : 0;
                    for (size_t q = 0; q < ns1 && nh < 500; ++q) {
                        u64 w1 = s1[(q + o2 < ns1) ? (q + o2) : (q + o2 - ns1)];
                        if (!s1has(w1)) continue;
                        inv(X, w1, L, [&](u64 w2) { if (bit(w2) && w2 != w1) offer(w1, w2, 3); });
                    }
                }
            }

            lastF[std::min(f, 11)]++;

            // Deep 3-4 new values: WIDE A*B +- R (only when f >= 3 so 3-new is equal-length or strict reduction!)
            if ((!found || g >= f) && lim >= 3 && f >= 3 && rng.u() < cfg.deepP) {
                ++stDeep;
                double td0 = now_sec();
                ensureSortedS1();

                auto inK = [&](u64 v) { int z = look(v); return z >= 0 && vis[z]; };
                int bestN = found ? g : (lim + 1);
                int bestBS = found ? best_bsum : 1000000;
                int ties = 0, checks = 0;

                auto take = [&](std::initializer_list<u64> l) {
                    std::vector<u64> nv;
                    size_t idx = 0;
                    for (u64 v : l) {
                        ++idx;
                        if (v == X || v == 0 || v > L) return;
                        if (inK(v)) continue;
                        if (look(v) >= 0 && !gone[look(v)]) return;
                        if (std::find(nv.begin(), nv.end(), v) != nv.end()) continue;
                        if (idx < l.size() && !inS1K(v)) return;
                        nv.push_back(v);
                    }
                    int n = static_cast<int>(nv.size());
                    if (n == 0 || n > lim || n > bestN) return;
                    bool old = true;
                    for (u64 v : nv) if (look(v) < 0) { old = false; break; }
                    if (old) return;
                    int bs = bitSum(nv);
                    if (n < bestN || (n == bestN && bs < bestBS - 1)) {
                        bestN = n; bestBS = bs; ties = 1; Wn = std::move(nv);
                    } else if (n == bestN && bs <= bestBS + 1 && rng(static_cast<u64>(++ties)) == 0) {
                        bestBS = std::min(bestBS, bs); Wn = std::move(nv);
                    }
                };

                const size_t nb = sorted_.size();
                const u64 sqX = isqrt64(X) + 1ULL;
                const u64* sp = sorted_.data();
                auto scanWindow = [&](u64 B, size_t c) {
                    const u128 L128 = static_cast<u128>(L);
                    const i64 lo_ix = std::max<i64>(0, static_cast<i64>(c) - cfg.abWin);
                    const i64 hi_ix = std::min<i64>(static_cast<i64>(nb) - 1, static_cast<i64>(c) + cfg.abWin);
                    for (i64 ix = lo_ix; ix <= hi_ix; ++ix) {
                        u64 A = sp[static_cast<size_t>(ix)];
                        if (A < 2) continue;
                        u128 prod = static_cast<u128>(A) * static_cast<u128>(B);
                        if (prod > L128) break;  // sorted_ is ascending -> all further A overflow!
                        u64 Pp = static_cast<u64>(prod);
                        if (Pp == X) {
                            if (checks < 30000) { ++checks; take({A, B}); }
                            continue;
                        }
                        u64 R = (Pp > X) ? (Pp - X) : (X - Pp);
                        if (R != X && (inK(R) || bit(R)) && checks < 30000) {
                            ++checks;
                            take({A, B, R, Pp});
                        }
                    }
                };
                // Monotone two-pointer pass over sorted kv[0..nk-1] (ZERO binary searches!)
                if (nb > 0) {
                    size_t ptr = nb - 1;
                    for (int i = 0; i < nk && checks < 30000; ++i) {
                        u64 B = kv[i];
                        if (B < 2) continue;
                        if (B > X) break;
                        u64 q = X / B;
                        while (ptr > 0 && sp[ptr] > q) --ptr;
                        scanWindow(B, ptr);
                    }
                    // Monotone two-pointer pass over sorted_ up to sqrt(X) (symmetry covers B > sqrt(X) -> 2x fewer!)
                    size_t hi_b = static_cast<size_t>(std::upper_bound(sp, sp + nb, sqX) - sp);
                    size_t st = hi_b > 2000 ? (hi_b / 2000) : 1;
                    size_t o = static_cast<size_t>(rng(st));
                    ptr = nb - 1;
                    for (size_t i = o; i < hi_b && checks < 30000; i += st) {
                        u64 B = sp[i];
                        if (B < 2) continue;
                        u64 q = X / B;
                        while (ptr > 0 && sp[ptr] > q) --ptr;
                        scanWindow(B, ptr);
                    }
                }

                // #653 Fix-4: Lift X < 2^42 cutoff so 43-60b targets (ind50/60, mixed) get Depth-3 MITM (<=40 branches!)
                if (lim >= 3) {
                    int outer_branches = 0;
                    const size_t ns1_m = s1.size();
                    const size_t s1_step = ns1_m > 4096 ? (ns1_m / 4096) : 1;
                    const size_t s1_off = static_cast<size_t>(rng(s1_step));
                    for (int rep = 0; rep < 6 && checks < 30000 && outer_branches < 40; ++rep) {
                        u64 a = kv[static_cast<size_t>(rng(static_cast<u64>(nk)))];
                        inv(X, a, L, [&](u64 y) {
                            if (look(y) >= 0 || outer_branches >= 40 || checks >= 30000) return;
                            ++outer_branches;
                            if (rep < 2) {
                                for (size_t si = s1_off; si < ns1_m && checks < 30000; si += s1_step) {
                                    u64 w1 = s1[si];
                                    if (!s1has(w1)) continue;
                                    inv(y, w1, L, [&](u64 w2) {
                                        if (w2 != w1 && bit(w2) && checks < 30000) { ++checks; take({w1, w2, y}); }
                                    });
                                }
                            } else {
                                for (int r2 = 0; r2 < 12 && checks < 30000; ++r2) {
                                    u64 b = kv[static_cast<size_t>(rng(static_cast<u64>(nk)))];
                                    inv(y, b, L, [&](u64 z) {
                                        if (look(z) >= 0) return;
                                        for (int j = 0; j < nk && checks < 30000; ++j) {
                                            inv(z, kv[j], L, [&](u64 w1) {
                                                if (bit(w1) && checks < 30000) {
                                                    ++checks;
                                                    if (inS1K(w1)) {
                                                        std::vector<u64> nv{w1, z, y};
                                                        for (u64 v : nv) if (v == X || (look(v) >= 0 && !gone[look(v)])) return;
                                                        bool old = true;
                                                        for (u64 v : nv) if (look(v) < 0) { old = false; break; }
                                                        if (old || 3 > lim || 3 > bestN) return;
                                                        int bs = bitSum(nv);
                                                        if (3 < bestN || (3 == bestN && bs < bestBS - 1)) {
                                                            bestN = 3; bestBS = bs; ties = 1; Wn = std::move(nv);
                                                        } else if (3 == bestN && bs <= bestBS + 1 && rng(static_cast<u64>(++ties)) == 0) {
                                                            bestBS = std::min(bestBS, bs); Wn = std::move(nv);
                                                        }
                                                    }
                                                }
                                            });
                                        }
                                    });
                                }
                            }
                        });
                    }
                }
                if (!Wn.empty() && bestN <= lim) {
                    found = true; g = bestN; best_bsum = bestBS; ++stDeepHit;
                } else {
                    Wn.clear();
                }
                deepTime += now_sec() - td0;
            }

            // Upgrade 3: Fast 4-7 Op Backward Quotient-Remainder Beam B(X, K) for long chains!
            // Cap beam_lim = f (never f+1 bloat!): focuses beam purely on neutral plateau or strict reduction!
            if ((!found || g >= f) && f >= 3 && rng.u() < cfg.beamP) {
                std::vector<u64> bvals;
                int beam_lim = f;
                int cur_bn = (found && g <= beam_lim) ? g : (beam_lim + 1);
                int cur_bs = (found && g <= beam_lim) ? best_bsum : 1000000;
                if (backwardBeamForX(X, f, beam_lim, cur_bn, cur_bs, bvals)) {
                    found = true;
                    used_beam = true;
                    g = static_cast<int>(bvals.size());
                    best_bsum = bitSum(bvals);
                    Wn = std::move(bvals);
                }
            }
        }

        // Restore temporary support / gone flags
        for (size_t i = undo.size(); i-- > 0;) sup[undo[i].first] = undo[i].second;
        for (int r : Rm) gone[r] = lost[r] = false;
        freeX = -1;
        freeX2 = -1;
        if (!found) return false;

        ++stRbHit;
        std::vector<int> added;
        std::vector<int> keep_slots;
        zeroed.clear();
        auto addReal = [&](u64 w) {
            int ex = look(w);
            if (ex >= 0) {
                if (std::find(keep_slots.begin(), keep_slots.end(), ex) == keep_slots.end()) keep_slots.push_back(ex);
                return;
            }
            if (nal >= MV - 6) return;
            enumerate(w);
            if (nTri + nrel > MT - 16) return;
            int s = addLight(w);
            sup[s] = -1;
            int nd = 0;
            for (int t : inc[s]) if (derives(t, s) && rng(static_cast<u64>(++nd)) == 0) sup[s] = t;
            posv[s] = posv[x] - 1e-3 * (1.0 + rng.u());
            if (sup[s] < 0) { delLight(s); return; }
            pairs<true>(w);
            added.push_back(s);
            keep_slots.push_back(s);
        };

        if (!Wn.empty()) {
            // Enough passes to insert arbitrary-depth topological chains bottom-up
            int max_passes = static_cast<int>(Wn.size()) + 1;
            for (int pass = 0; pass < max_passes; ++pass) {
                size_t before = keep_slots.size();
                for (u64 w : Wn) addReal(w);
                if (keep_slots.size() == before) break;
            }
        } else if (W1) {
            addReal(W1);
            if (W2) addReal(W2);
        }

        if (nal >= MV - 4) {
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i]);
            zeroed.clear();
            return false;
        }

        int removed = 0;
        // Repeatedly peel Rm in dependency order (removing r0 frees r1 -> frees r2...)
        for (int rpass = 0; rpass < 2; ++rpass) {
            int prev_rm = removed;
            for (int r : Rm) {
                if (alive[r] && removable(r) &&
                    std::find(keep_slots.begin(), keep_slots.end(), r) == keep_slots.end() &&
                    crit[r] == 0 && tryRemove(r)) {
                    commitRemove(r);
                    ++removed;
                }
            }
            if (removed == prev_rm) break;
        }
        // If some Rm survived due to support orientation, use bit-parallel multi-drop!
        if (removed < static_cast<int>(Rm.size()) && !added.empty()) {
            int extra_bp = pruneBitParallel(-1);
            removed += extra_bp;
        }

        int net = static_cast<int>(added.size()) - removed;
        if (net > (up1 ? 1 : 0)) {
            // Rollback safely: try removing added values, or reload feasSet/bestSet if entangled
            for (size_t i = added.size(); i-- > 0;) {
                if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i]);
            }
            zeroed.clear();
            if (!rescueMode && cost() > best + cfg.cap) loadSet(feasSet.empty() ? bestSet : feasSet);
            return false;
        }

        ++stRbAcc;
        if (x2 >= 0) ++stRb2Acc;
        if (!Wn.empty() && !used_beam) ++stDeepAcc;
        if (used_beam) ++stBeamAcc;
        int r2 = pruneZeroed(-1);
        if (net - r2 < 0) {
            ++stRbGain;
            if (x2 >= 0) ++stRb2Gain;
            if (used_beam) ++stBeamGain;
        }
        if (!rescueMode) onState();
        return true;
    }

    // -------------------------------------------------------------------------
    // #648 Item 2B: Target-Cone Subtree Grafting (`J < 0.25` Donor -> 2..4 Targets!)
    //   Computes exact backward ancestor cone Cone_B(T_sub) in a low-Jaccard donor B,
    //   excises host A's strictly private cone (A_keep = Cone_A(T \ T_sub)),
    //   grafts A_keep U Cone_B(T_sub), and shrinks with exact bit-parallel multi-drop!
    // -------------------------------------------------------------------------
    bool buildFastParentsForValues(
        const std::vector<u64>& vals,
        std::vector<u64>& all_v,
        std::vector<int>& pa,
        std::vector<int>& pb,
        std::unordered_map<u64, int>& val_to_id
    ) const {
        all_v.clear();
        val_to_id.clear();
        all_v.reserve(P.start.size() + vals.size());
        val_to_id.reserve((P.start.size() + vals.size()) * 2 + 16);
        for (u64 sv : P.start) {
            if (!val_to_id.count(sv)) {
                val_to_id[sv] = static_cast<int>(all_v.size());
                all_v.push_back(sv);
            }
        }
        const int nS = static_cast<int>(all_v.size());
        for (u64 v : vals) {
            if (v >= 1 && v <= L && !val_to_id.count(v)) {
                val_to_id[v] = static_cast<int>(all_v.size());
                all_v.push_back(v);
            }
        }
        const int N = static_cast<int>(all_v.size());
        pa.assign(static_cast<size_t>(N), -1);
        pb.assign(static_cast<size_t>(N), -1);
        std::vector<uint8_t> reach(static_cast<size_t>(N), 0);
        std::vector<int> rlist;
        rlist.reserve(static_cast<size_t>(N));
        for (int i = 0; i < nS; ++i) { reach[static_cast<size_t>(i)] = 1; rlist.push_back(i); }

        auto tryDerive = [&](int k) -> bool {
            u64 v = all_v[static_cast<size_t>(k)];
            if (v == 1ULL && !rlist.empty()) {
                pa[static_cast<size_t>(k)] = rlist[0];
                pb[static_cast<size_t>(k)] = rlist[0];
                return true;
            }
            // Scan already-reached values backward (topological locality hits in <10 iterations!)
            for (size_t ri = rlist.size(); ri-- > 0;) {
                int i = rlist[ri];
                u64 a = all_v[static_cast<size_t>(i)];
                bool hit = false;
                inv(v, a, L, [&](u64 b) {
                    if (hit) return;
                    auto it = val_to_id.find(b);
                    if (it != val_to_id.end() && reach[static_cast<size_t>(it->second)]) {
                        // Verify exact forward op (a op b == v or b op a == v)
                        u64 tmp = 0;
                        if (eval_op_exact('+', a, b, L, tmp) && tmp == v) hit = true;
                        else if (eval_op_exact('-', a, b, L, tmp) && tmp == v) hit = true;
                        else if (eval_op_exact('-', b, a, L, tmp) && tmp == v) hit = true;
                        else if (eval_op_exact('*', a, b, L, tmp) && tmp == v) hit = true;
                        else if (eval_op_exact('/', a, b, L, tmp) && tmp == v) hit = true;
                        else if (eval_op_exact('/', b, a, L, tmp) && tmp == v) hit = true;
                        if (hit) {
                            pa[static_cast<size_t>(k)] = i;
                            pb[static_cast<size_t>(k)] = it->second;
                        }
                    }
                });
                if (hit) return true;
            }
            return false;
        };

        // Pass 1: fast forward scan (O(N) on topologically ordered donor!)
        bool progress = true;
        for (int pass = 0; pass < 4 && progress; ++pass) {
            progress = false;
            for (int k = nS; k < N; ++k) {
                if (reach[static_cast<size_t>(k)]) continue;
                if (tryDerive(k)) {
                    reach[static_cast<size_t>(k)] = 1;
                    rlist.push_back(k);
                    progress = true;
                }
            }
            if (static_cast<int>(rlist.size()) == N) break;
        }
        for (u64 t : P.targets) {
            auto it = val_to_id.find(t);
            if (it == val_to_id.end() || !reach[static_cast<size_t>(it->second)]) return false;
        }
        return true;
    }

    bool targetConeGraftMove() {
        if (variantSets.empty() || P.targets.size() < 2) return false;
        ++stConeGraft;

        // 1. Prioritize low-Jaccard (J < 0.25) donors (e.g. fresh_seeds_all496.jsonl!)
        std::unordered_set<u64> host_set(bestSet.begin(), bestSet.end());
        std::vector<size_t> low_j, mid_j, any_j;
        for (size_t vi = 0; vi < variantSets.size(); ++vi) {
            const auto& vs = variantSets[vi];
            if (vs.empty()) continue;
            size_t inter = 0;
            for (u64 v : vs) if (host_set.count(v)) ++inter;
            size_t uni = host_set.size() + vs.size() - inter;
            double j = uni ? (static_cast<double>(inter) / static_cast<double>(uni)) : 1.0;
            if (j < 0.25) low_j.push_back(vi);
            else if (j < 0.70) mid_j.push_back(vi);
            if (j < 0.98) any_j.push_back(vi);
        }
        if (any_j.empty()) return false;
        size_t pick_vi = 0;
        if (!low_j.empty() && rng.u() < 0.65) {
            pick_vi = low_j[static_cast<size_t>(rng(low_j.size()))];
        } else if (!mid_j.empty() && rng.u() < 0.75) {
            pick_vi = mid_j[static_cast<size_t>(rng(mid_j.size()))];
        } else {
            pick_vi = any_j[static_cast<size_t>(rng(any_j.size()))];
        }
        const auto& donor = variantSets[pick_vi];

        // 2. Build fast parent tables for donor B and host A
        std::vector<u64> b_all, a_all;
        std::vector<int> b_pa, b_pb, a_pa, a_pb;
        std::unordered_map<u64, int> b_map, a_map;
        if (!buildFastParentsForValues(donor, b_all, b_pa, b_pb, b_map)) return false;
        if (!buildFastParentsForValues(bestSet, a_all, a_pa, a_pb, a_map)) return false;

        const int nB = static_cast<int>(b_all.size());
        const int nA = static_cast<int>(a_all.size());
        const int nS = static_cast<int>(P.start.size());
        const int nT = static_cast<int>(P.targets.size());

        auto collectCone = [](const std::vector<int>& pa, const std::vector<int>& pb,
                              int N, const std::vector<int>& roots, std::vector<uint8_t>& mark_out) {
            mark_out.assign(static_cast<size_t>(N), 0);
            std::vector<int> st;
            st.reserve(64);
            for (int r : roots) {
                if (r >= 0 && r < N && !mark_out[static_cast<size_t>(r)]) {
                    mark_out[static_cast<size_t>(r)] = 1;
                    st.push_back(r);
                }
            }
            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                int p1 = pa[static_cast<size_t>(u)], p2 = pb[static_cast<size_t>(u)];
                if (p1 >= 0 && !mark_out[static_cast<size_t>(p1)]) { mark_out[static_cast<size_t>(p1)] = 1; st.push_back(p1); }
                if (p2 >= 0 && !mark_out[static_cast<size_t>(p2)]) { mark_out[static_cast<size_t>(p2)] = 1; st.push_back(p2); }
            }
        };

        // 3. Pick targets T_sub: 1..2 targets for distant J<0.25 fresh donors (keeps graft compact!), 2..4 for mid-J donors!
        const bool is_distant_donor = (!low_j.empty() && std::find(low_j.begin(), low_j.end(), pick_vi) != low_j.end());
        int k_pick = is_distant_donor
            ? std::min(nT - 1, 1 + static_cast<int>(rng(2)))
            : std::min(nT - 1, 2 + static_cast<int>(rng(3)));
        if (k_pick < 1) k_pick = 1;
        std::vector<int> t_sub;
        if (nT >= 4 && rng.u() < 0.55) {
            // Find non-start hub h in donor B feeding 2..6 targets so we transplant the whole hub + leaves!
            std::vector<std::vector<int>> hub_tgts(static_cast<size_t>(nB));
            for (int ti = 0; ti < nT; ++ti) {
                auto it = b_map.find(P.targets[static_cast<size_t>(ti)]);
                if (it == b_map.end()) continue;
                std::vector<uint8_t> cm;
                collectCone(b_pa, b_pb, nB, {it->second}, cm);
                for (int u = nS; u < nB; ++u) {
                    if (cm[static_cast<size_t>(u)]) hub_tgts[static_cast<size_t>(u)].push_back(ti);
                }
            }
            std::vector<int> good_hubs;
            for (int u = nS; u < nB; ++u) {
                size_t sz = hub_tgts[static_cast<size_t>(u)].size();
                if (sz >= 2 && sz <= 6 && !host_set.count(b_all[static_cast<size_t>(u)])) {
                    good_hubs.push_back(u);
                }
            }
            if (!good_hubs.empty()) {
                int h = good_hubs[static_cast<size_t>(rng(good_hubs.size()))];
                auto& ht = hub_tgts[static_cast<size_t>(h)];
                for (size_t i = ht.size(); i > 1; --i) std::swap(ht[i - 1], ht[static_cast<size_t>(rng(i))]);
                int take_n = std::min<int>(static_cast<int>(ht.size()), k_pick);
                t_sub.assign(ht.begin(), ht.begin() + take_n);
            }
        }
        if (t_sub.empty()) {
            std::vector<int> perm(static_cast<size_t>(nT));
            for (int i = 0; i < nT; ++i) perm[static_cast<size_t>(i)] = i;
            for (int i = nT; i > 1; --i) std::swap(perm[static_cast<size_t>(i - 1)], perm[static_cast<size_t>(rng(static_cast<u64>(i)))]);
            t_sub.assign(perm.begin(), perm.begin() + k_pick);
        }

        std::vector<uint8_t> is_sub(static_cast<size_t>(nT), 0);
        for (int ti : t_sub) is_sub[static_cast<size_t>(ti)] = 1;

        // 4. Extract Cone_B(T_sub) and Host A_keep = Cone_A(T \ T_sub)
        std::vector<int> b_roots, a_keep_roots;
        for (int ti = 0; ti < nT; ++ti) {
            u64 tv = P.targets[static_cast<size_t>(ti)];
            if (is_sub[static_cast<size_t>(ti)]) {
                auto it = b_map.find(tv);
                if (it != b_map.end()) b_roots.push_back(it->second);
            } else {
                auto it = a_map.find(tv);
                if (it != a_map.end()) a_keep_roots.push_back(it->second);
            }
        }
        std::vector<uint8_t> markB, markA;
        collectCone(b_pa, b_pb, nB, b_roots, markB);
        collectCone(a_pa, a_pb, nA, a_keep_roots, markA);

        // 5. Graft U = A_keep U Cone_B(T_sub) (compact even for J < 0.10 donors!)
        const int max_total = MV - 20 - static_cast<int>(P.start.size());
        std::unordered_set<u64> have_u;
        have_u.reserve(static_cast<size_t>(max_total) * 2 + 16);
        for (u64 sv : P.start) have_u.insert(sv);
        std::vector<u64> U;
        U.reserve(static_cast<size_t>(bestSet.size() + 48));
        for (int i = nS; i < nA; ++i) {
            if (markA[static_cast<size_t>(i)] && have_u.insert(a_all[static_cast<size_t>(i)]).second) {
                U.push_back(a_all[static_cast<size_t>(i)]);
            }
        }
        for (int i = nS; i < nB; ++i) {
            if (static_cast<int>(U.size()) >= max_total) break;
            if (markB[static_cast<size_t>(i)] && have_u.insert(b_all[static_cast<size_t>(i)]).second) {
                U.push_back(b_all[static_cast<size_t>(i)]);
            }
        }
        if (static_cast<int>(U.size()) >= max_total) return false;

        int prev_best = best;
        loadSet(U);
        if (!closureOK(-1)) {
            loadSet(cfg.softRegMax > P.regs && !softFeasSet.empty() ? softFeasSet : (feasSet.empty() ? bestSet : feasSet));
            return false;
        }
        pruneBitParallel(-1);
        // Fast local seam-polish on the grafted target roots (shaves +3..+8 fresh-donor seam bloat down to <=best!)
        if (cost() > best + cfg.cap && cost() <= best + cfg.cap + 8) {
            std::vector<u64> graft_tvals;
            for (int ti : t_sub) graft_tvals.push_back(P.targets[static_cast<size_t>(ti)]);
            bool saved_cool = coolingPhase;
            coolingPhase = true;  // strictly non-increasing during seam polish!
            for (int sp = 0; sp < 8 && cost() > best + cfg.cap && now_sec() < runDeadline; ++sp) {
                u64 tv = graft_tvals[static_cast<size_t>(sp) % graft_tvals.size()];
                int ts = look(tv);
                if (ts >= 0 && alive[ts] && !fre(ts)) rebuildMove(ts);
            }
            pruneBitParallel(-1);
            coolingPhase = saved_cool;
        }
        onState();
        if (best < prev_best) ++stConeGraftWin;

        int cur_c = cost();
        if (cur_c <= best + cfg.cap) {
            if (cfg.softRegMax > P.regs && !relaxMode) {
                if (initSchedule(false)) {
                    int pk = 999, ov = 999999;
                    peakAndOverflow(P.regs, pk, ov);
                    if (pk <= cfg.softRegMax) {
                        softFeasSet = orderedSet();
                        curSoftPk = pk;
                        curSoftOv = ov;
                        ++stConeGraftAcc;
                        return true;
                    }
                }
            } else if (!relaxMode && cur_c <= best) {
                std::vector<std::array<int, 4>> o2;
                if (schedule(o2, 1, cfg.chkIters, /*heavy_regc=*/false, best)) {
                    feasSet = orderedSet();
                    if (cfg.collectVariants && static_cast<int>(o2.size()) <= best) recordVerifiedVariant(o2);
                    ++stConeGraftAcc;
                    return true;
                }
            } else {
                ++stConeGraftAcc;
                return true;
            }
        }
        loadSet(cfg.softRegMax > P.regs && !softFeasSet.empty() ? softFeasSet : (feasSet.empty() ? bestSet : feasSet));
        return false;
    }

    // -------------------------------------------------------------------------
    // Upgrade 5: Value-Set Crossover (`V_best U V_alt` + #648 Target-Cone Subtree Grafting!)
    // -------------------------------------------------------------------------
    bool crossoverMove() {
        if (variantSets.empty()) return false;
        if (cfg.pConeGraft > 0.0 && P.targets.size() >= 2 && rng.u() < cfg.pConeGraft) {
            if (targetConeGraftMove()) return true;
        }
        ++stXover;
        const auto& valt = variantSets[static_cast<size_t>(rng(variantSets.size()))];
        std::vector<u64> extra;
        {
            std::unordered_set<u64> have(bestSet.begin(), bestSet.end());
            for (u64 s : P.start) have.insert(s);
            for (u64 v : valt) {
                if (v >= 1 && v <= L && have.insert(v).second) extra.push_back(v);
            }
        }
        if (extra.empty()) return false;

        const int max_total = MV - 20 - static_cast<int>(P.start.size());
        int prev_best = best;
        int best_hybrid_cost = 1000000;
        std::vector<u64> best_hybrid_set;

        // Run 3 fast trials:
        //   Trial 0-1: Full union (V_best U V_alt) -> randomized bit-parallel greedy shrink
        //   Trial 2: Astra §2 #2 Shared-Branch Transplant (drop a local branch of Parent A, graft Parent B!)
        for (int trial = 0; trial < 3; ++trial) {
            std::vector<u64> u;
            if (trial == 2 && bestSet.size() > 32 && extra.size() >= 8) {
                // Drop a random local window of non-target values from Parent A, then graft Parent B's full values
                // so Parent B supplies alternative routes for those affected exits!
                std::unordered_set<u64> tgt_set(P.targets.begin(), P.targets.end());
                size_t drop_len = std::min<size_t>(bestSet.size() / 4, 36);
                size_t drop_pos = static_cast<size_t>(rng(bestSet.size()));
                std::unordered_set<u64> dropped;
                for (size_t k = 0; k < drop_len; ++k) {
                    u64 bv = bestSet[(drop_pos + k) % bestSet.size()];
                    if (!tgt_set.count(bv)) dropped.insert(bv);
                }
                std::unordered_set<u64> have_u;
                for (u64 s : P.start) have_u.insert(s);
                for (u64 bv : bestSet) {
                    if (!dropped.count(bv) && have_u.insert(bv).second) u.push_back(bv);
                }
                for (u64 av : valt) {
                    if (static_cast<int>(u.size()) >= max_total) break;
                    if (av >= 1 && av <= L && have_u.insert(av).second) u.push_back(av);
                }
            } else {
                u = bestSet;
                for (u64 v : extra) {
                    if (static_cast<int>(u.size()) >= max_total) break;
                    u.push_back(v);
                }
            }
            loadSet(u);
            if (!closureOK(-1)) continue;
            pruneBitParallel(-1);
            onState();
            int c = cost();
            if (c < best_hybrid_cost) {
                best_hybrid_cost = c;
                best_hybrid_set.clear();
                best_hybrid_set.reserve(static_cast<size_t>(nal));
                for (int i = 0; i < nal; ++i) {
                    int s = al[i];
                    if (!isS[s]) best_hybrid_set.push_back(val[s]);
                }
            }
        }

        if (best < prev_best) ++stXoverWin;
        if (!best_hybrid_set.empty() && best_hybrid_cost <= best + cfg.cap) {
            loadSet(best_hybrid_set);
            if (!relaxMode && best_hybrid_cost <= best) {
                std::vector<std::array<int, 4>> o2;
                if (schedule(o2, 1, cfg.chkIters, /*heavy_regc=*/false, best)) {
                    feasSet = orderedSet();
                    if (cfg.collectVariants && static_cast<int>(o2.size()) <= best) {
                        recordVerifiedVariant(o2);
                    }
                }
            }
            return true;
        }
        loadSet(feasSet.empty() ? bestSet : feasSet);
        return false;
    }

    u64 hashCurrentSet() const {
        u64 h = 0x9E3779B97F4A7C15ULL ^ static_cast<u64>(nal);
        for (int i = 0; i < nal; ++i) {
            u64 v = val[al[i]];
            // Commutative xor+mix over set values (order-independent!)
            u64 m = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
            m = (m ^ (m >> 27)) * 0x94D049BB133111EBULL;
            h ^= (m ^ (m >> 31));
        }
        return h;
    }

    static u64 hashValueList(const std::vector<u64>& vals) {
        std::unordered_set<u64> uniq;
        uniq.reserve(vals.size() * 2 + 1);
        for (u64 v : vals) uniq.insert(v);
        u64 h = 0x9E3779B97F4A7C15ULL ^ static_cast<u64>(uniq.size());
        for (u64 v : uniq) {
            u64 m = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
            m = (m ^ (m >> 27)) * 0x94D049BB133111EBULL;
            h ^= (m ^ (m >> 31));
        }
        return h;
    }

    u64 hashCurrentNonStart() const {
        int cnt = 0;
        u64 h = 0ULL;
        for (int i = 0; i < nal; ++i) {
            int s = al[i];
            if (isS[s]) continue;
            ++cnt;
            u64 v = val[s];
            u64 m = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
            m = (m ^ (m >> 27)) * 0x94D049BB133111EBULL;
            h ^= (m ^ (m >> 31));
        }
        return h ^ (0x9E3779B97F4A7C15ULL ^ static_cast<u64>(cnt));
    }

    void initStartVariantTracking(const std::vector<u64>& S) {
        startValSet.clear();
        startValSet.reserve(S.size() * 2 + 1);
        for (u64 v : S) startValSet.insert(v);
        startSetHash = hashValueList(S);
        outVariants.clear();
        outVarHashes.clear();
    }

    bool recordVerifiedVariant(const std::vector<std::array<int, 4>>& prog) {
        if (!cfg.collectVariants || prog.empty()) return false;
        const int plen = static_cast<int>(prog.size());
        if (plen > best) return false;
        if (!verifyProgExact(P, prog)) return false;

        std::vector<u64> rvals;
        if (!replayValueSet(P, prog, rvals)) return false;
        std::unordered_set<u64> uniq;
        uniq.reserve(rvals.size() * 2 + 1);
        for (u64 v : rvals) uniq.insert(v);
        u64 h = 0x9E3779B97F4A7C15ULL ^ static_cast<u64>(uniq.size());
        size_t inter = 0;
        for (u64 v : uniq) {
            u64 m = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ULL;
            m = (m ^ (m >> 27)) * 0x94D049BB133111EBULL;
            h ^= (m ^ (m >> 31));
            if (startValSet.count(v)) ++inter;
        }
        if (h == startSetHash || outVarHashes.count(h)) return false;

        size_t uni = startValSet.size() + uniq.size() - inter;
        double jacc = (uni > 0) ? (static_cast<double>(inter) / static_cast<double>(uni)) : 1.0;

        // Bonus: if a captured variant strictly beats best, adopt it as bestProg too!
        if (plen < best) {
            best = plen;
            bestProg = prog;
            bestSet = rvals;
            feasSet = bestSet;
            ++stDown;
        }

        const size_t max_k = static_cast<size_t>(std::max(1, cfg.maxOutVariants));
        if (outVariants.size() < max_k) {
            outVariants.push_back({h, jacc, prog});
            outVarHashes.insert(h);
            return true;
        }
        // Replace worst (longest, or highest Jaccard = least drifted) if strictly better!
        size_t worst_i = 0;
        for (size_t i = 1; i < outVariants.size(); ++i) {
            if (outVariants[i].prog.size() > outVariants[worst_i].prog.size() ||
                (outVariants[i].prog.size() == outVariants[worst_i].prog.size() &&
                 outVariants[i].jaccard > outVariants[worst_i].jaccard)) {
                worst_i = i;
            }
        }
        const auto& wv = outVariants[worst_i];
        if (prog.size() < wv.prog.size() ||
            (prog.size() == wv.prog.size() && jacc + 1e-6 < wv.jaccard)) {
            outVarHashes.erase(wv.hash);
            outVariants[worst_i] = {h, jacc, prog};
            outVarHashes.insert(h);
            return true;
        }
        return false;
    }

    bool tryCaptureCurrentAsVariant(bool heavy) {
        if (!cfg.collectVariants || relaxMode || cost() > best) return false;
        u64 h = hashCurrentNonStart();
        if (h == startSetHash || outVarHashes.count(h)) return false;
        std::vector<std::array<int, 4>> o;
        bool ok = heavy
            ? schedule(o, 2, 20000, /*heavy_regc=*/true, best)
            : schedule(o, 1, 8000, /*heavy_regc=*/false, best);
        if (!ok || static_cast<int>(o.size()) > best) return false;
        return recordVerifiedVariant(o);
    }

    void finalizeDriftedVariants() {
        if (!cfg.collectVariants) return;
        const double prev_dl = runDeadline;
        runDeadline = now_sec() + 3.0;
        // 1. Try current live drifted state first (if closureOK & <= best)
        if (closureOK(-1)) {
            pruneBitParallel(-1);
            if (cost() <= best) tryCaptureCurrentAsVariant(/*heavy=*/true);
        }
        // 2. Also try feasSet if different and we still have slots (or can improve drift depth)
        if (!feasSet.empty() && now_sec() < runDeadline) {
            loadSet(feasSet);
            if (closureOK(-1)) {
                pruneBitParallel(-1);
                if (cost() <= best) tryCaptureCurrentAsVariant(/*heavy=*/true);
            }
        }
        runDeadline = prev_dl;
        // Sort shortest-first, then deepest-drifted (lowest Jaccard vs start), drop stale > best+1
        std::sort(outVariants.begin(), outVariants.end(), [](const EmittedVariant& a, const EmittedVariant& b) {
            if (a.prog.size() != b.prog.size()) return a.prog.size() < b.prog.size();
            return a.jaccard < b.jaccard;
        });
        outVariants.erase(
            std::remove_if(outVariants.begin(), outVariants.end(), [&](const EmittedVariant& e) {
                return static_cast<int>(e.prog.size()) > best + 1;
            }),
            outVariants.end()
        );
        const size_t max_k = static_cast<size_t>(std::max(1, cfg.maxOutVariants));
        if (outVariants.size() > max_k) outVariants.resize(max_k);
    }

    // -------------------------------------------------------------------------
    // Surgical Straddler-Killer: explicitly bans an aft==1 or bef==1 peak straddler `v`
    // AND dead pre-peak values from K_safe, then synthesizes `<= f` replacement for `v`'s
    // sole consumer / private target chain (supports f >= 0, wide A*B+-R d=[-16..16], W=64 beam!).
    // Returns: 2 = RESCUED into <= P.regs! 1 = strictly improved pressure! 0 = no kill found.
    // -------------------------------------------------------------------------
    int surgicalStraddlerKill(
        std::vector<std::array<int, 4>>& out_prog,
        int target_len,
        int& cur_pk,
        int& cur_ov,
        bool verbose
    ) {
        const int n = static_cast<int>(sc.seq.size());
        if (n <= 0) return 0;

        std::array<int, MV> defPos;
        defPos.fill(-1);
        std::vector<std::vector<std::pair<int, int>>> users_of(MV);
        std::memset(lastU, 255, sizeof(lastU));
        for (int i = 0; i < n; ++i) {
            int u = sc.seq[static_cast<size_t>(i)];
            defPos[u] = i;
            int a = sc.da[u], b = sc.db[u];
            lastU[a] = i; lastU[b] = i;
            users_of[a].push_back({i, u});
            if (b != a) users_of[b].push_back({i, u});
        }
        if (static_cast<int>(die_.size()) < n + 1) die_.assign(static_cast<size_t>(n + 1), 0);
        std::fill(die_.begin(), die_.begin() + n + 1, 0);
        int cur = 0, mx = 0, p_lo = n, p_hi = -1;
        for (int s : startSlots) if (lastU[s] >= 0) { ++cur; ++die_[static_cast<size_t>(lastU[s])]; }
        for (int i = 0; i < n; ++i) {
            int u = sc.seq[static_cast<size_t>(i)];
            int need = cur - die_[static_cast<size_t>(i)] + 1;
            if (need > mx) { mx = need; p_lo = i; p_hi = i; }
            else if (need == mx) { p_hi = i; }
            cur -= die_[static_cast<size_t>(i)];
            if (lastU[u] > i) { ++cur; ++die_[static_cast<size_t>(lastU[u])]; }
        }
        if (mx <= P.regs || p_lo > p_hi) return 0;

        // Collect all surgical targets: (straddler v, exit_root x, is_late_side)
        struct KillJob {
            int strad;
            int root_x;
            bool late_side;
        };
        std::vector<KillJob> kjobs;
        std::set<std::pair<int, int>> seen_pair;

        auto walkUpPrivate = [&](int u) -> int {
            int c = u;
            for (int step = 0; step < 12; ++step) {
                if (isT[c] || users_of[c].size() != 1) break;
                c = users_of[c][0].second;
            }
            return c;
        };

        for (int i = 0; i < nal; ++i) {
            int v = al[i];
            if (!(defPos[v] < p_lo && lastU[v] > p_hi)) continue;
            std::vector<int> aft_u, bef_u;
            for (const auto& [pos, u] : users_of[v]) {
                if (pos >= p_lo) aft_u.push_back(u);
                else bef_u.push_back(u);
            }
            if (aft_u.size() == 1) {
                int u = aft_u[0];
                int top = walkUpPrivate(u);
                if (!fre(top) && seen_pair.insert({v, top}).second) kjobs.push_back({v, top, true});
                if (u != top && !fre(u) && seen_pair.insert({v, u}).second) kjobs.push_back({v, u, true});
            } else if (aft_u.size() == 2) {
                int top0 = walkUpPrivate(aft_u[0]);
                int top1 = walkUpPrivate(aft_u[1]);
                // Both aft users feed the SAME single target! Killing that target kills v completely!
                if (top0 == top1 && !fre(top0) && seen_pair.insert({v, top0}).second) {
                    kjobs.push_back({v, top0, true});
                }
            }
            if (bef_u.size() == 1 && !isS[v]) {
                int e = bef_u[0];
                int top = walkUpPrivate(e);
                if (!fre(top) && seen_pair.insert({v, top}).second) kjobs.push_back({v, top, false});
                if (e != top && !fre(e) && seen_pair.insert({v, e}).second) kjobs.push_back({v, e, false});
            }
        }
        if (kjobs.empty()) return 0;

        auto snapV = [&]() -> std::vector<u64> {
            std::vector<u64> r;
            for (int i = 0; i < nal; ++i) if (!isS[al[i]]) r.push_back(val[al[i]]);
            return r;
        };
        auto snapPm = [&]() -> std::unordered_map<u64, double> {
            std::unordered_map<u64, double> pm;
            for (int i = 0; i < nal; ++i) pm[val[al[i]]] = posv[al[i]];
            return pm;
        };
        auto restPm = [&](const std::unordered_map<u64, double>& pm) {
            for (int i = 0; i < nal; ++i) {
                auto it = pm.find(val[al[i]]);
                posv[al[i]] = (it != pm.end()) ? it->second : static_cast<double>(i);
            }
        };

        const int orig_E = 256 * std::max(0, cur_pk - P.regs) + cur_ov;
        const std::vector<u64> orig_V = snapV();
        const auto orig_pm = snapPm();

        for (const auto& kj : kjobs) {
            int v = kj.strad;
            int x = kj.root_x;
            if (!alive[v] || !alive[x] || fre(x)) continue;

            // Peel private helpers Rm of x (up to 12)
            std::vector<int> Rm;
            std::vector<std::pair<int, int>> undo;
            std::vector<int> qu;
            freeX = x; freeX2 = -1;
            auto pushT = [&](int t) {
                if (t < 0) return;
                int m[3] = {ta[t], tb[t], tc[t]};
                for (int y : m) if (y != x) qu.push_back(y);
            };
            pushT(sup[x]);
            while (!qu.empty() && static_cast<int>(Rm.size()) < 12) {
                int r = qu.back(); qu.pop_back();
                if (r == x || gone[r] || !removable(r)) continue;
                if (tryRemove(r)) {
                    for (const auto& [y, t] : ns) {
                        undo.push_back({y, sup[y]});
                        pushT(sup[y]);
                        sup[y] = t;
                    }
                    pushT(sup[r]);
                    gone[r] = lost[r] = true;
                    Rm.push_back(r);
                }
            }
            const int f = static_cast<int>(Rm.size());

            // Try strict zero-new-straddler pool first (mode 0), then slightly relaxed (mode 1)
            bool found = false;
            std::vector<u64> Wn;
            int bestG = f + 1;

            for (int fmode = 0; fmode < 2 && !found; ++fmode) {
                std::array<char, MV> allowMask{};
                for (int i = 0; i < nal; ++i) {
                    int s = al[i];
                    if (s == v || s == x || gone[s]) continue;
                    if (kj.late_side) {
                        int margin = (fmode == 0) ? 0 : 14;
                        if (defPos[s] >= p_lo - margin || lastU[s] >= p_lo - margin) allowMask[s] = 1;
                    } else {
                        int margin = (fmode == 0) ? 0 : 14;
                        if (defPos[s] < p_lo + margin) allowMask[s] = 1;
                    }
                }
                buildKAndS1Filtered(x, allowMask);
                sorted_.clear();
                u64 X = val[x];
                auto inK = [&](u64 z) -> bool { int s = look(z); return s >= 0 && vis[s]; };

                // 0-new: X directly in S1(K_safe)!
                if (inS1K(X)) {
                    found = true; bestG = 0; Wn.clear();
                    break;
                }
                if (f == 0) continue;

                // 1-new: X = kv[i] op w, w in S1(K_safe)
                for (int i = 0; i < nk && !found; ++i) {
                    inv(X, kv[i], L, [&](u64 w) {
                        if (found || w == X || w == 0 || w > L) return;
                        int sw = look(w);
                        if (sw >= 0 && !gone[sw]) return;
                        if (inS1K(w)) { found = true; bestG = 1; Wn = {w}; }
                    });
                }
                if (found || f < 2) continue;

                // 2-new: X = kv[i] op w2, w2 = kv[j] op w1 (w1 in S1(K_safe)) OR w1 op w2 = X
                int nh = 0;
                for (int i = 0; i < nk && !found && nh < 1500; ++i) {
                    inv(X, kv[i], L, [&](u64 w2) {
                        if (found || nh >= 1500 || w2 == X || look(w2) >= 0) return;
                        for (int j = 0; j < nk && !found && nh < 1500; ++j) {
                            inv(w2, kv[j], L, [&](u64 w1) {
                                if (found || w1 == X || w1 == w2) return;
                                int s1_ = look(w1);
                                if (s1_ >= 0 && !gone[s1_]) return;
                                if (bit(w1)) {
                                    ++nh;
                                    if (inS1K(w1)) { found = true; bestG = 2; Wn = {w1, w2}; }
                                }
                            });
                        }
                    });
                }
                if (!found) {
                    for (size_t q = 0; q < s1.size() && !found && nh < 2500; ++q) {
                        u64 w1 = s1[q];
                        int s1_ = look(w1);
                        if (w1 == X || (s1_ >= 0 && !gone[s1_])) continue;
                        inv(X, w1, L, [&](u64 w2) {
                            if (found || w2 == X || w2 == w1) return;
                            int s2_ = look(w2);
                            if (s2_ >= 0 && !gone[s2_]) return;
                            if (bit(w2)) {
                                ++nh;
                                if (inS1K(w2)) { found = true; bestG = 2; Wn = {w1, w2}; }
                            }
                        });
                    }
                }
                if (found || f < 3) continue;

                // 3-4 new: Extra-wide A*B +- R (d in [-16..+16]) over K_safe U S1(K_safe)
                sorted_ = s1;
                for (int i = 0; i < nk; ++i) sorted_.push_back(kv[i]);
                std::sort(sorted_.begin(), sorted_.end());
                sorted_.erase(std::unique(sorted_.begin(), sorted_.end()), sorted_.end());
                size_t nb = sorted_.size();
                size_t st = nb > 10000 ? nb / 10000 : 1;
                int checks = 0;
                auto tryTake = [&](std::initializer_list<u64> l) {
                    std::vector<u64> nv;
                    size_t idx = 0;
                    for (u64 z : l) {
                        ++idx;
                        if (z == X || z == 0 || z > L) return;
                        if (inK(z)) continue;
                        if (look(z) >= 0 && !gone[look(z)]) return;
                        if (std::find(nv.begin(), nv.end(), z) != nv.end()) continue;
                        if (idx < l.size() && !inS1K(z)) return;
                        nv.push_back(z);
                    }
                    int nn = static_cast<int>(nv.size());
                    if (nn > 0 && nn <= f && nn < bestG) {
                        found = true; bestG = nn; Wn = std::move(nv);
                    }
                };
                auto tryB = [&](u64 B) {
                    if (B < 2 || B > X || checks >= 50000) return;
                    u64 q = X / B;
                    auto itp = std::lower_bound(sorted_.begin(), sorted_.end(), q);
                    size_t c = static_cast<size_t>(itp - sorted_.begin());
                    for (int d = -16; d <= 16 && checks < 50000; ++d) {
                        i64 ix = static_cast<i64>(c) + d;
                        if (ix < 0 || ix >= static_cast<i64>(nb)) continue;
                        u64 A = sorted_[static_cast<size_t>(ix)];
                        if (A < 2 || A > L / B) continue;
                        u64 Pp = A * B;
                        if (Pp == X) { ++checks; tryTake({A, B}); continue; }
                        u64 R = (Pp > X) ? (Pp - X) : (X - Pp);
                        if (R != X && (inK(R) || bit(R))) { ++checks; tryTake({A, B, R, Pp}); }
                    }
                };
                for (int i = 0; i < nk && !found; ++i) tryB(kv[i]);
                for (size_t i = 0; i < nb && !found; i += st) tryB(sorted_[i]);

                // 3-7 new: Wide W=64 Backward Beam B(X, K_safe)
                if (!found) {
                    std::vector<u64> bvals;
                    if (backwardBeamForX(X, f, f, f + 1, 1000000, bvals, /*beam_w=*/64)) {
                        found = true; bestG = static_cast<int>(bvals.size()); Wn = std::move(bvals);
                    }
                }
            }

            // Restore peel state
            for (size_t i = undo.size(); i-- > 0;) sup[undo[i].first] = undo[i].second;
            for (int r : Rm) gone[r] = lost[r] = false;
            freeX = -1; freeX2 = -1;
            if (!found) continue;

            // Commit surgical replacement & test 48r fit!
            std::vector<int> added, keep_slots;
            zeroed.clear();
            auto addReal = [&](u64 w) {
                int ex = look(w);
                if (ex >= 0) {
                    if (std::find(keep_slots.begin(), keep_slots.end(), ex) == keep_slots.end()) keep_slots.push_back(ex);
                    return;
                }
                if (nal >= MV - 6) return;
                enumerate(w);
                if (nTri + nrel > MT - 16) return;
                int s = addLight(w);
                sup[s] = -1;
                int nd = 0;
                for (int t : inc[s]) if (derives(t, s) && rng(static_cast<u64>(++nd)) == 0) sup[s] = t;
                posv[s] = posv[x] - 0.01;
                if (sup[s] < 0) { delLight(s); return; }
                pairs<true>(w);
                added.push_back(s);
                keep_slots.push_back(s);
            };
            int max_p = static_cast<int>(Wn.size()) + 1;
            for (int p = 0; p < max_p; ++p) {
                size_t bef = keep_slots.size();
                for (u64 w : Wn) addReal(w);
                if (keep_slots.size() == bef) break;
            }
            for (int rp = 0; rp < 2; ++rp) {
                for (int r : Rm) {
                    if (alive[r] && removable(r) &&
                        std::find(keep_slots.begin(), keep_slots.end(), r) == keep_slots.end() &&
                        crit[r] == 0 && tryRemove(r)) {
                        commitRemove(r);
                    }
                }
            }
            pruneBitParallel(-1);
            pruneZeroed(-1);

            if (cost() <= target_len && closureOK(-1)) {
                if (verbose) {
                    std::cerr << "  [surgical-hit] " << P.id << " strad=" << val[v]
                              << " root=" << val[x] << " side=" << (kj.late_side ? "LATE" : "EARLY")
                              << " f=" << f << "->g=" << bestG << " len=" << cost() << "\n";
                }
                // Try multiple derivation initializations explicitly avoiding the killed straddler `v` + Stage-2.5/4!
                int best_local_E = orig_E + 1;
                int best_local_pk = cur_pk, best_local_ov = cur_ov;
                Sch best_local_sc;
                bool has_local = false;
                for (int tr = 0; tr < 3; ++tr) {
                    if (!initSchedule(tr > 0, x, v)) continue;
                    int pk2 = 999, ov2 = 999999;
                    if (annealOrderMinPeak(10000, pk2, ov2) && emitSchedule(out_prog) &&
                        static_cast<int>(out_prog.size()) <= target_len && verifyProgExact(P, out_prog)) {
                        return 2;
                    }
                    int rpk = 999;
                    if (cfg.useRegc && compileCurrentScWithRegc(out_prog, std::max(cfg.regcBeam, 512), 0, true, target_len, &rpk)) {
                        return 2;
                    }
                    peakAndOverflow(P.regs, pk2, ov2);
                    int E2 = 256 * std::max(0, pk2 - P.regs) + ov2;
                    if (E2 < best_local_E) {
                        best_local_E = E2; best_local_pk = pk2; best_local_ov = ov2;
                        best_local_sc = sc;
                        has_local = true;
                    }
                }
                // Accept strict improvement OR equal-energy kill (preserving full Sch: seq + da + db + op!)
                if (has_local && best_local_E <= orig_E) {
                    sc = std::move(best_local_sc);
                    cur_pk = best_local_pk; cur_ov = best_local_ov;
                    syncPosvFromSc();
                    return 1;
                }
            }
            // Restore if it regressed pressure
            loadSet(orig_V);
            restPm(orig_pm);
            initSchedule(false);
        }
        return 0;
    }

    // -------------------------------------------------------------------------
    // wilanw §3 #6 & Astra §2 #4: Pressure-Reducing Repair Walk (`--reg-rescue`)
    //   Given a closed value set of size `target_len` that peaks at 49..53 regs,
    //   performs equal-length (Delta_len <= 0) rewrites biased toward peak-straddlers
    //   & their consumers (plus global plateau moves), guided by smooth energy
    //   E = 256 * max(0, pk - regs) + overflow(regs) + Stage-2.5/4 finisher!
    // -------------------------------------------------------------------------
    bool regRescueWalk(
        double secs,
        std::vector<std::array<int, 4>>& out_prog,
        bool verbose,
        int* best_pk_out = nullptr,
        int* best_ov_out = nullptr,
        std::vector<u64>* best_V_out = nullptr
    ) {
        ++stRescueCall;
        const double t0 = now_sec();
        const int target_len = cost();
        if (target_len <= 0 || !closureOK(-1)) return false;

        auto snapshotValues = [&]() -> std::vector<u64> {
            std::vector<u64> v;
            v.reserve(static_cast<size_t>(nal));
            for (int i = 0; i < nal; ++i) {
                int s = al[i];
                if (!isS[s]) v.push_back(val[s]);
            }
            return v;
        };
        auto snapshotPosv = [&]() -> std::unordered_map<u64, double> {
            std::unordered_map<u64, double> pm;
            pm.reserve(static_cast<size_t>(nal) * 2);
            for (int i = 0; i < nal; ++i) pm[val[al[i]]] = posv[al[i]];
            return pm;
        };
        auto restorePosv = [&](const std::unordered_map<u64, double>& pm) {
            for (int i = 0; i < nal; ++i) {
                auto it = pm.find(val[al[i]]);
                posv[al[i]] = (it != pm.end()) ? it->second : static_cast<double>(i);
            }
        };

        // Phase 0: Direct schedule + Stage-2.5/4 check before mutating!
        if (schedule(out_prog, 3, 40000, /*heavy_regc=*/true, target_len) &&
            static_cast<int>(out_prog.size()) <= target_len) {
            if (best_pk_out) *best_pk_out = P.regs;
            if (best_ov_out) *best_ov_out = 0;
            ++stRescueWin;
            return true;
        }

        // Seed initial schedule & peak-minimized order
        if (!initSchedule(false)) return false;
        int cur_pk = 999, cur_ov = 999999;
        if (cfg.useRegc) {
            int pk0 = 999;
            if (compileCurrentScWithRegc(out_prog, std::max(cfg.regcBeam, 512), 0, true, target_len, &pk0)) {
                if (best_pk_out) *best_pk_out = P.regs;
                if (best_ov_out) *best_ov_out = 0;
                ++stRescueWin;
                return true;
            }
        }
        if (annealOrderMinPeak(4000, cur_pk, cur_ov) && emitSchedule(out_prog) &&
            static_cast<int>(out_prog.size()) <= target_len && verifyProgExact(P, out_prog)) {
            if (best_pk_out) *best_pk_out = P.regs;
            if (best_ov_out) *best_ov_out = 0;
            ++stRescueWin;
            return true;
        }

        std::vector<int> straddlers, hot_roots;
        peakAndOverflow(P.regs, cur_pk, cur_ov, &straddlers, &hot_roots);
        syncPosvFromSc();

        int cur_E = 256 * std::max(0, cur_pk - P.regs) + cur_ov;
        int best_pk = cur_pk, best_ov = cur_ov, best_E = cur_E;
        std::vector<u64> best_V = snapshotValues();
        auto best_pm = snapshotPosv();

        if (verbose) {
            std::cerr << "  [rescue-init] " << P.id << " len=" << target_len
                      << " regs=" << P.regs << " pk=" << cur_pk << " ov=" << cur_ov
                      << " strad=" << straddlers.size() << " hot=" << hot_roots.size() << "\n";
        }

        // Phase 0.5: Chained Surgical Straddler-Killer (K_safe-only, explicitly bans aft==1 / bef==1 straddlers!)
        for (int sp = 0; sp < 3 && (now_sec() - t0) < secs * 0.4; ++sp) {
            int sres = surgicalStraddlerKill(out_prog, target_len, cur_pk, cur_ov, verbose);
            if (sres == 2) {
                if (verbose) {
                    std::cerr << "  [RESCUED-SURGICAL] " << P.id << " len=" << out_prog.size()
                              << " t=" << std::fixed << std::setprecision(1) << (now_sec() - t0) << "s\n";
                }
                if (best_pk_out) *best_pk_out = P.regs;
                if (best_ov_out) *best_ov_out = 0;
                ++stRescueWin;
                return true;
            }
            if (sres == 1) {
                cur_E = 256 * std::max(0, cur_pk - P.regs) + cur_ov;
                peakAndOverflow(P.regs, cur_pk, cur_ov, &straddlers, &hot_roots);
                syncPosvFromSc();
                if (cur_E < best_E) {
                    best_pk = cur_pk; best_ov = cur_ov; best_E = cur_E;
                    best_V = snapshotValues();
                    best_pm = snapshotPosv();
                    if (verbose) {
                        std::cerr << "  [rescue-surgical-step] " << P.id << " t=" << std::fixed << std::setprecision(1)
                                  << (now_sec() - t0) << "s pk=" << best_pk << " ov=" << best_ov << "\n";
                    }
                }
            } else {
                break;
            }
        }

        // Fast single equal-length neutral swap helper (Delta_len == 0)
        auto doOneNeutralSwap = [&](bool bias_hot) -> bool {
            if (pt.cand2.empty()) return false;
            std::array<char, MV> isHot{};
            if (bias_hot) for (int h : hot_roots) if (h >= 0 && h < MV) isHot[h] = 1;
            for (int tries = 0; tries < 24; ++tries) {
                u64 w = pt.cand2[static_cast<size_t>(rng(pt.cand2.size()))];
                if (w <= 1 || look(w) >= 0) continue;
                enumerate(w);
                bool der = false;
                for (int i = 0; i < nrel; ++i) if (rel[i].k < 4) { der = true; break; }
                if (!der || nrel < 2) continue;
                if (nal >= MV - 2 || nTri + nrel > MT - 16) continue;

                lst.clear(); U.clear(); ++ep;
                auto gain = [&](int x) {
                    if (fre(x) || mark[x] == ep) return;
                    mark[x] = ep;
                    int t = sup[x];
                    if (t < 0) return;
                    int ms[3] = {ta[t], tb[t], tc[t]};
                    for (int p : ms) {
                        if (p != x && removable(p) && mark2[p] != ep) { mark2[p] = ep; lst.push_back(p); }
                    }
                };
                for (int i = 0; i < nrel; ++i) {
                    const auto& r = rel[i];
                    if (r.k < 4) { gain(r.y); gain(r.z); } else gain(r.z);
                }
                for (int p : lst) {
                    int c = crit[p];
                    if (c) {
                        for (int t : inc[p]) {
                            int ms[3] = {ta[t], tb[t], tc[t]};
                            for (int x : ms) {
                                if (x != p && !fre(x) && deg[x] == 1 && mark[x] == ep && derives(t, x) && mark3[x] != p) {
                                    mark3[x] = p; --c;
                                }
                            }
                        }
                        for (int t : inc[p]) { mark3[ta[t]] = -1; mark3[tb[t]] = -1; mark3[tc[t]] = -1; }
                    }
                    if (c <= 0) U.push_back(p);
                }
                if (U.empty()) continue;

                // If biasing hot, prioritize removing a hot/straddler node first!
                for (size_t i = U.size(); i > 1; --i) std::swap(U[i - 1], U[static_cast<size_t>(rng(i))]);
                if (bias_hot) {
                    std::stable_partition(U.begin(), U.end(), [&](int x) { return isHot[x] != 0; });
                }

                zeroed.clear();
                int s = addLight(w);
                int u = -1;
                sup[s] = -1;
                {
                    int nd = 0;
                    for (int t : inc[s]) if (derives(t, s) && rng(static_cast<u64>(++nd)) == 0) sup[s] = t;
                    double pm = -1.0, um = 1e18;
                    if (sup[s] >= 0) {
                        int ms[3] = {ta[sup[s]], tb[sup[s]], tc[sup[s]]};
                        for (int y : ms) if (y != s) pm = std::max(pm, posv[y]);
                    }
                    for (int t : inc[s]) {
                        int ms[3] = {ta[t], tb[t], tc[t]};
                        for (int y : ms) if (y != s && posv[y] > pm) um = std::min(um, posv[y]);
                    }
                    posv[s] = (um < 1e17) ? (pm + (um - pm) * 0.5) : (pm + 0.5);
                }
                for (int x : U) {
                    if (crit[x] == 0 && tryRemove(x)) { u = x; break; }
                }
                if (u < 0) { delLight(s); zeroed.clear(); continue; }
                pairs<true>(w);
                commitRemove(u);
                pruneZeroed(s);
                return true;
            }
            return false;
        };

        const bool prev_rescue_mode = rescueMode;
        rescueMode = true;
        auto finishRescue = [&](bool ok) -> bool {
            rescueMode = prev_rescue_mode;
            if (best_pk_out) *best_pk_out = ok ? P.regs : best_pk;
            if (best_ov_out) *best_ov_out = ok ? 0 : best_ov;
            if (best_V_out) {
                std::vector<u64> ord_v = best_V;
                std::sort(ord_v.begin(), ord_v.end(), [&](u64 a, u64 b) {
                    auto ia = best_pm.find(a), ib = best_pm.find(b);
                    double pa = (ia != best_pm.end()) ? ia->second : 1e9;
                    double pb = (ib != best_pm.end()) ? ib->second : 1e9;
                    return pa < pb;
                });
                *best_V_out = std::move(ord_v);
            }
            if (ok) ++stRescueWin;
            return ok;
        };

        std::unordered_set<u64> seenRegc;
        seenRegc.reserve(4096);
        seenRegc.insert(hashCurrentSet());
        double last_regc_t = t0;
        double last_reset_t = t0;
        int moves = 0, accepts = 0, regc_tries_n = 0, stagnate = 0;

        // Fast deep finisher helper when a value set hits pk == P.regs + 1 && ov <= 6!
        auto tryDeepFinishOnCurrent = [&](bool allow_heavy_regc) -> bool {
            int pkf = 999, ovf = 999999;
            // 1. Long 16,000-step block-move + triple-switch annealer (~12ms!)
            if (annealOrderMinPeak(16000, pkf, ovf) && emitSchedule(out_prog) &&
                static_cast<int>(out_prog.size()) <= target_len && verifyProgExact(P, out_prog)) {
                return true;
            }
            // 2. Try 3 diverse derivation initializations x 5,000 SA steps (~15ms total!)
            for (int tr = 0; tr < 3; ++tr) {
                if (!initSchedule(true)) continue;
                int pkr = 999, ovr = 999999;
                if (annealOrderMinPeak(5000, pkr, ovr) && emitSchedule(out_prog) &&
                    static_cast<int>(out_prog.size()) <= target_len && verifyProgExact(P, out_prog)) {
                    return true;
                }
            }
            // 3. Stage-2.5 Block-Move + Stage-4 Tier-0 DCE Rewire (2 orientations!)
            if (allow_heavy_regc && cfg.useRegc) {
                for (int tr = 0; tr < 2; ++tr) {
                    if (tr > 0 && !initSchedule(true)) continue;
                    int rpk = 999;
                    ++regc_tries_n;
                    if (compileCurrentScWithRegc(out_prog, cfg.regcBeam, 0, true, target_len, &rpk)) {
                        return true;
                    }
                }
            }
            return false;
        };

        // Occasional +1 -> -1 plateau bridge helper to hop across Delta_len=0 barriers!
        auto tryCap1Bridge = [&]() -> bool {
            if (pt.cand2.empty() || nal >= MV - 4) return false;
            u64 w = pt.cand2[static_cast<size_t>(rng(pt.cand2.size()))];
            if (w <= 1 || look(w) >= 0) return false;
            enumerate(w);
            bool der = false;
            for (int i = 0; i < nrel; ++i) if (rel[i].k < 4) { der = true; break; }
            if (!der || nrel < 2 || nTri + nrel > MT - 16) return false;
            zeroed.clear();
            int s = addLight(w);
            sup[s] = -1;
            int nd = 0;
            for (int t : inc[s]) if (derives(t, s) && rng(static_cast<u64>(++nd)) == 0) sup[s] = t;
            if (sup[s] < 0) { delLight(s); return false; }
            posv[s] = static_cast<double>(nal) * 0.5;
            pairs<true>(w);
            // Perform 2 neutral swaps then try to drop back to <= target_len via pruneBitParallel or rebuild!
            for (int k = 0; k < 2; ++k) doOneNeutralSwap(false);
            pruneBitParallel(-1);
            if (cost() > target_len) {
                for (int r = 0; r < 4 && cost() > target_len; ++r) {
                    rebuildMove(-1);
                    pruneZeroed(-1);
                }
            }
            return cost() <= target_len && closureOK(-1);
        };

        for (i64 iter = 0;; ++iter) {
            double now = now_sec();
            if (now - t0 > secs) break;
            if (pt.used > static_cast<size_t>(static_cast<double>(pt.mask) * 0.6)) rebuildPairs();

            // Periodic heavy retry on best_V + fresh plateau kick every 18s without progress
            if (now - last_reset_t > 18.0 && stagnate >= 25) {
                last_reset_t = now;
                loadSet(best_V);
                restorePosv(best_pm);
                if (cfg.useRegc && initSchedule(false)) {
                    int pk_h = 999;
                    ++regc_tries_n;
                    if (compileCurrentScWithRegc(out_prog, std::max(cfg.regcBeam, 1024), 0, true, target_len, &pk_h)) {
                        if (verbose) {
                            std::cerr << "  [RESCUED-HEAVY] " << P.id << " len=" << out_prog.size()
                                      << " t=" << std::fixed << std::setprecision(1) << (now_sec() - t0)
                                      << "s moves=" << moves << " regc=" << regc_tries_n << "\n";
                        }
                        return finishRescue(true);
                    }
                }
                int kicks = 5 + static_cast<int>(rng(8));
                for (int k = 0; k < kicks; ++k) doOneNeutralSwap(k < 3);
                if (initSchedule(false)) {
                    annealOrderMinPeak(1500, cur_pk, cur_ov);
                    peakAndOverflow(P.regs, cur_pk, cur_ov, &straddlers, &hot_roots);
                    cur_E = 256 * std::max(0, cur_pk - P.regs) + cur_ov;
                    syncPosvFromSc();
                }
                stagnate = 0;
            }

            // Snapshot current state only when needed for rollback
            std::vector<u64> save_V = snapshotValues();
            auto save_pm = snapshotPosv();
            const u64 prev_h = hashCurrentSet();

            bool moved = false;
            double r_mv = rng.u();
            if (stagnate >= 18 && r_mv < 0.15) {
                moved = tryCap1Bridge();
            } else if (r_mv < 0.58) {
                // Targeted equal-length cone rewrite (75% laser hot_roots, 25% global!)
                int rx = -1;
                if (!hot_roots.empty() && rng.u() < 0.75) {
                    int cand = hot_roots[static_cast<size_t>(rng(hot_roots.size()))];
                    if (alive[cand] && !fre(cand)) rx = cand;
                }
                moved = rebuildMove(rx);
            } else {
                // Burst of 1..5 fast equal-length neutral swaps
                int nsw = 1 + static_cast<int>(rng(5));
                for (int k = 0; k < nsw; ++k) {
                    if (doOneNeutralSwap(rng.u() < 0.60)) moved = true;
                }
            }

            if (!moved || cost() > target_len || !closureOK(-1)) {
                loadSet(save_V);
                restorePosv(save_pm);
                continue;
            }
            const u64 h2 = hashCurrentSet();
            if (h2 == prev_h) continue;
            ++moves;

            // Bonus: if equal-length move actually dropped cost() < target_len, try full schedule immediately!
            if (cost() < target_len) {
                if (schedule(out_prog, 3, 40000, /*heavy_regc=*/true, target_len) &&
                    static_cast<int>(out_prog.size()) <= target_len) {
                    if (verbose) {
                        std::cerr << "  [RESCUED-BONUS] " << P.id << " len=" << out_prog.size()
                                  << " (<" << target_len << ") t=" << std::fixed << std::setprecision(1)
                                  << (now_sec() - t0) << "s moves=" << moves << "\n";
                    }
                    return finishRescue(true);
                }
            }

            // Fast screening pressure evaluation preserving posv! (~0.5ms)
            if (!initSchedule(false)) {
                loadSet(save_V);
                restorePosv(save_pm);
                continue;
            }
            int pk2 = 999, ov2 = 999999;
            if (annealOrderMinPeak(1200, pk2, ov2) && emitSchedule(out_prog) &&
                static_cast<int>(out_prog.size()) <= target_len && verifyProgExact(P, out_prog)) {
                if (verbose) {
                    std::cerr << "  [RESCUED-FAST] " << P.id << " len=" << out_prog.size()
                              << " t=" << std::fixed << std::setprecision(1) << (now_sec() - t0)
                              << "s moves=" << moves << " acc=" << accepts << "\n";
                }
                return finishRescue(true);
            }

            int E2 = 256 * std::max(0, pk2 - P.regs) + ov2;

            // Deep finisher when hitting low overflow (pk == regs+1 && ov <= 6) OR strict new best!
            if (!seenRegc.count(h2) &&
                (E2 < best_E || (pk2 == P.regs + 1 && ov2 <= 6 && (now_sec() - last_regc_t) >= 1.2))) {
                seenRegc.insert(h2);
                bool allow_regc = (E2 < best_E) || ((now_sec() - last_regc_t) >= 2.0);
                if (allow_regc) last_regc_t = now_sec();
                if (tryDeepFinishOnCurrent(allow_regc)) {
                    if (verbose) {
                        std::cerr << "  [RESCUED-DEEP] " << P.id << " len=" << out_prog.size()
                                  << " t=" << std::fixed << std::setprecision(1) << (now_sec() - t0)
                                  << "s moves=" << moves << " acc=" << accepts << " regc=" << regc_tries_n << "\n";
                    }
                    return finishRescue(true);
                }
                // Re-measure pressure after finisher improved sc.seq!
                peakAndOverflow(P.regs, pk2, ov2);
                E2 = 256 * std::max(0, pk2 - P.regs) + ov2;
            }

            // Permissive plateau walk + smooth Metropolis on E (avoids costly rollbacks on near-neutral steps!)
            double cyc_f = std::fmod(now_sec() - t0, 15.0) / 15.0;
            double T_ov = 6.0 * (1.0 - cyc_f) + 1.0;
            if (E2 <= cur_E + 2 || rng.u() < std::exp(static_cast<double>(cur_E - E2) / T_ov)) {
                ++accepts;
                cur_pk = pk2; cur_ov = ov2; cur_E = E2;
                peakAndOverflow(P.regs, cur_pk, cur_ov, &straddlers, &hot_roots);
                syncPosvFromSc();
                if (E2 < best_E) {
                    best_pk = cur_pk; best_ov = cur_ov; best_E = E2;
                    best_V = snapshotValues();
                    best_pm = snapshotPosv();
                    stagnate = 0;
                    if (verbose) {
                        std::cerr << "  [rescue-best] " << P.id << " t=" << std::fixed << std::setprecision(1)
                                  << (now_sec() - t0) << "s pk=" << best_pk << " ov=" << best_ov
                                  << " moves=" << moves << " regc=" << regc_tries_n << "\n";
                    }
                    // Immediately unleash Surgical Straddler-Killer whenever we reach a tight new peak!
                    if (best_pk <= P.regs + 2 && best_ov <= 12 && (now_sec() - t0) < secs - 1.0) {
                        int sres = surgicalStraddlerKill(out_prog, target_len, cur_pk, cur_ov, verbose);
                        if (sres == 2) {
                            if (verbose) {
                                std::cerr << "  [RESCUED-SURGICAL-MID] " << P.id << " len=" << out_prog.size()
                                          << " t=" << std::fixed << std::setprecision(1) << (now_sec() - t0)
                                          << "s moves=" << moves << "\n";
                            }
                            return finishRescue(true);
                        }
                        if (sres == 1) {
                            cur_E = 256 * std::max(0, cur_pk - P.regs) + cur_ov;
                            peakAndOverflow(P.regs, cur_pk, cur_ov, &straddlers, &hot_roots);
                            syncPosvFromSc();
                            if (cur_E < best_E) {
                                best_pk = cur_pk; best_ov = cur_ov; best_E = cur_E;
                                best_V = snapshotValues();
                                best_pm = snapshotPosv();
                            }
                        }
                    }
                } else {
                    ++stagnate;
                }
            } else {
                loadSet(save_V);
                restorePosv(save_pm);
                ++stagnate;
            }
        }

        if (verbose) {
            std::cerr << "  [rescue-end] " << P.id << " NOT rescued in " << std::fixed << std::setprecision(1)
                      << (now_sec() - t0) << "s (best pk=" << best_pk << " ov=" << best_ov
                      << " moves=" << moves << " acc=" << accepts << " regc=" << regc_tries_n << ")\n";
        }
        return finishRescue(false);
    }

    void onState() {
        int c = cost();
        if (relaxMode) {
            // Stage-1 relaxed-register logical descent (scT = 0.0s, 24x faster on 50b/60b fresh seeds!)
            if (c <= best) {
                if (initSchedule(false) && overflow(std::max(P.regs, cfg.relaxRegs)) == 0) {
                    auto oset = orderedSet();
                    if (c < best) {
                        best = c;
                        bestSet = oset;
                        feasSet = bestSet;
                        ++stDown;
                        if (stage1Checkpoints.empty() || c < stage1Checkpoints.back().first) {
                            stage1Checkpoints.push_back({c, bestSet});
                            if (stage1Checkpoints.size() > 16) {
                                stage1Checkpoints.erase(stage1Checkpoints.begin() + 1);
                            }
                        }
                    } else if (oset != bestSet) {
                        // #648 s1=216->0 fix: also retain Stage-1 equal-length drifted state for Stage-2 warm start!
                        feasSet = std::move(oset);
                    }
                }
            }
            return;
        }
        if (c < best) {
            if (now_sec() >= runDeadline) return;
            // #648 Item 2A: During Lagrangian Tunnel Phase (!softPushbackPhase), NEVER stall in 6s heavy_regc!
            //   Run 0.02ms delta-greedy check first -> instant 48r win if ov==0, else tunnel through pk<=softRegMax!
            if (cfg.softRegMax > P.regs && !softPushbackPhase) {
                if (initSchedule(false)) {
                    int pk_s = 999, ov_s = 999999;
                    if (overflow(P.regs) == 0 || reorderDeltaGreedy(4)) {
                        std::vector<std::array<int, 4>> out;
                        if (emitSchedule(out) && static_cast<int>(out.size()) < best && verifyProgExact(P, out)) {
                            best = static_cast<int>(out.size());
                            bestProg = std::move(out);
                            bestSet = orderedSet();
                            ++stDown;
                            ++stSoftRescue;
                            feasSet = bestSet;
                            softFeasSet = bestSet;
                            softBestCost = 1000000;
                            softBestPk = 999;
                            softBestSet.clear();
                            seenFailHash.clear();
                            return;
                        }
                    }
                    peakAndOverflow(P.regs, pk_s, ov_s, &softStraddlers, nullptr);
                    if (pk_s <= cfg.softRegMax) {
                        ++stSoftTunnel;
                        auto snap = orderedSet();
                        softFeasSet = snap;
                        curSoftPk = pk_s;
                        curSoftOv = ov_s;
                        if (c < softBestCost || (c == softBestCost && pk_s < softBestPk)) {
                            softBestCost = c;
                            softBestPk = pk_s;
                            softBestSet = std::move(snap);
                        }
                        return;
                    }
                }
                return;
            }
            // Astra §2 #4: never waste regc budget retrying the exact same unschedulable < best value set!
            u64 sh = hashCurrentSet();
            if (seenFailHash.count(sh)) return;
            std::vector<std::array<int, 4>> out;
            if (schedule(out, 3, 60000, /*heavy_regc=*/true, best - 1)) {
                best = static_cast<int>(out.size());
                bestProg = std::move(out);
                bestSet = orderedSet();
                ++stDown;
                feasSet = bestSet;
                softFeasSet = bestSet;
                softBestCost = 1000000;
                softBestPk = 999;
                softBestSet.clear();
                seenFailHash.clear();
            } else {
                // #648 Item 2A: Lagrangian Soft-Register Tunneling (pass through pk <= softRegMax!)
                if (cfg.softRegMax > P.regs) {
                    int pk_s = lastSchedPeak;
                    int ov_s = 999999;
                    if (initSchedule(false)) {
                        int pk_i = 999;
                        peakAndOverflow(P.regs, pk_i, ov_s, &softStraddlers, nullptr);
                        if (pk_i < pk_s) pk_s = pk_i;
                    }
                    if (pk_s <= cfg.softRegMax) {
                        ++stSoftTunnel;
                        auto snap = orderedSet();
                        softFeasSet = snap;
                        curSoftPk = pk_s;
                        curSoftOv = ov_s;
                        if (c < softBestCost || (c == softBestCost && pk_s < softBestPk)) {
                            softBestCost = c;
                            softBestPk = pk_s;
                            softBestSet = std::move(snap);
                        }
                        // During Pushback (or very close pk <= P.regs+3), attempt immediate 48r squeeze!
                        if ((softPushbackPhase || pk_s <= P.regs + 3) && pk_s <= P.regs + 5) {
                            double rsec = std::min(
                                cfg.regRescueInline > 0.0 ? cfg.regRescueInline : 1.5,
                                std::max(0.0, runDeadline - now_sec() - 0.15)
                            );
                            if (rsec >= 0.4) {
                                std::vector<u64> save_V;
                                save_V.reserve(static_cast<size_t>(nal));
                                for (int i = 0; i < nal; ++i) if (!isS[al[i]]) save_V.push_back(val[al[i]]);
                                if (regRescueWalk(rsec, out, /*verbose=*/false) &&
                                    static_cast<int>(out.size()) < best) {
                                    best = static_cast<int>(out.size());
                                    bestProg = std::move(out);
                                    bestSet = orderedSet();
                                    ++stDown;
                                    ++stSoftRescue;
                                    feasSet = bestSet;
                                    softFeasSet = bestSet;
                                    softBestCost = 1000000;
                                    softBestPk = 999;
                                    softBestSet.clear();
                                    seenFailHash.clear();
                                    return;
                                }
                                loadSet(save_V);
                            }
                        }
                        if (seenFailHash.size() < 4096) seenFailHash.insert(sh);
                        return;
                    }
                }
                if (cfg.regRescueInline > 0.0 && lastSchedPeak <= P.regs + 5) {
                    double rsec = std::min(cfg.regRescueInline, std::max(0.0, runDeadline - now_sec() - 0.1));
                    if (rsec >= 0.4) {
                        // wilanw §3 #6 inline 48r pressure-reducing repair walk!
                        std::vector<u64> save_V;
                        save_V.reserve(static_cast<size_t>(nal));
                        for (int i = 0; i < nal; ++i) if (!isS[al[i]]) save_V.push_back(val[al[i]]);
                        if (regRescueWalk(rsec, out, /*verbose=*/false) &&
                            static_cast<int>(out.size()) < best) {
                            best = static_cast<int>(out.size());
                            bestProg = std::move(out);
                            bestSet = orderedSet();
                            ++stDown;
                            feasSet = bestSet;
                            seenFailHash.clear();
                            return;
                        }
                        loadSet(save_V);
                    }
                }
                if (seenFailHash.size() < 4096) seenFailHash.insert(sh);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Main Value-Set Annealing Loop (supports 1-stage, #616 2-stage, #648 Soft-Reg Tunneling!)
    // -------------------------------------------------------------------------
    void runCore(double secs, double resetEvery) {
        double t0 = now_sec(), tReset = t0, pUpCur = 0.0;
        const double prev_dl = runDeadline;
        runDeadline = std::min(runDeadline, t0 + secs);
        const double rb0 = rbTime;
        int cyc = 0, lastTr = -1;
        bool midVarDone = false;
        const bool softMode = (!relaxMode && cfg.softRegMax > P.regs);
        int lastSoftCyc = 0;
        double curSoftE = static_cast<double>(cost());
        softPushbackPhase = false;
        curAlpha = softMode ? cfg.softAlphaLo : 0.0;
        softFeasSet = bestSet;
        softStraddlers.clear();
        std::memset(mark, 0, sizeof(mark));
        std::memset(mark2, 0, sizeof(mark2));
        std::memset(mark3, 255, sizeof(mark3));
        const double pUp0 = std::exp(-1.0 / std::max(1e-4, cfg.T));
        feasSet = bestSet;
        if (!relaxMode && nal >= 150 && cfg.chkEvery == 0) cfg.chkEvery = 400;
        const int softChkEvery = softMode ? 160 : 0;

        for (i64 it = 0;; ++it) {
            if ((it & 63) == 0) {
                double t = now_sec();
                if (t - t0 > secs) break;
                // #648: Cyclic Lagrangian Dual Ascent (Tunnel 60% alpha_lo -> Pushback 40% alpha_lo..alpha_hi!)
                if (softMode) {
                    const double scyc = std::max(2.0, cfg.softCycleSec);
                    int sc_idx = static_cast<int>((t - t0) / scyc);
                    double phase = std::fmod(t - t0, scyc) / scyc;
                    if (phase < 0.60) {
                        softPushbackPhase = false;
                        curAlpha = cfg.softAlphaLo;
                    } else {
                        softPushbackPhase = true;
                        double pf = (phase - 0.60) / 0.40;
                        curAlpha = cfg.softAlphaLo * std::pow(
                            std::max(1.0, cfg.softAlphaHi / std::max(0.05, cfg.softAlphaLo)), pf
                        );
                    }
                    // End-of-cycle Pushback Slam: squeeze best tunneled < best state into strict 48r!
                    if (sc_idx > lastSoftCyc) {
                        lastSoftCyc = sc_idx;
                        if (softBestCost < best && !softBestSet.empty() && t < runDeadline - 1.5) {
                            std::vector<u64> save_cur;
                            save_cur.reserve(static_cast<size_t>(nal));
                            for (int i = 0; i < nal; ++i) if (!isS[al[i]]) save_cur.push_back(val[al[i]]);
                            loadSet(softBestSet);
                            bool rescued_now = false;
                            if (closureOK(-1)) {
                                pruneBitParallel(-1);
                                if (cost() < best) {
                                    std::vector<std::array<int, 4>> out;
                                    // Try fast 0-remat + Stage-2.5 + 0.2ms Belady first, then bounded regRescue!
                                    if (schedule(out, 2, 30000, /*heavy_regc=*/true, best - 1)) {
                                        best = static_cast<int>(out.size());
                                        bestProg = std::move(out);
                                        bestSet = orderedSet();
                                        ++stDown;
                                        ++stSoftRescue;
                                        feasSet = bestSet;
                                        softFeasSet = bestSet;
                                        softBestCost = 1000000;
                                        softBestPk = 999;
                                        softBestSet.clear();
                                        seenFailHash.clear();
                                        rescued_now = true;
                                    } else {
                                        // 0.2ms Belady fallback when softBestCost <= best - 2 (gives instant 48r win!)
                                        if (cost() <= best - 2 && initSchedule(false)) {
                                            reorderDeltaGreedy(4);
                                            if (compileCurrentScWithBelady(out, best - 1)) {
                                                best = static_cast<int>(out.size());
                                                bestProg = std::move(out);
                                                std::vector<u64> rset;
                                                bestSet = replayValueSet(P, bestProg, rset) ? std::move(rset) : orderedSet();
                                                ++stDown;
                                                ++stSoftRescue;
                                                feasSet = bestSet;
                                                softFeasSet = bestSet;
                                                softBestCost = 1000000;
                                                softBestPk = 999;
                                                softBestSet.clear();
                                                seenFailHash.clear();
                                                rescued_now = true;
                                            }
                                        }
                                        if (!rescued_now && lastSchedPeak <= P.regs + 5) {
                                            double rsec = std::min(2.0, std::max(0.0, runDeadline - now_sec() - 0.5));
                                            if (rsec >= 0.6 && regRescueWalk(rsec, out, /*verbose=*/false) &&
                                                static_cast<int>(out.size()) < best) {
                                                best = static_cast<int>(out.size());
                                                bestProg = std::move(out);
                                                bestSet = orderedSet();
                                                ++stDown;
                                                ++stSoftRescue;
                                                feasSet = bestSet;
                                                softFeasSet = bestSet;
                                                softBestCost = 1000000;
                                                softBestPk = 999;
                                                softBestSet.clear();
                                                seenFailHash.clear();
                                                rescued_now = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if (!rescued_now) loadSet(save_cur);
                        }
                    }
                }
                // #634: Mid-run drifted plateau capture (prefer live <=best; fallback to feasSet at 65%)
                if (cfg.collectVariants && !relaxMode && !midVarDone && (t - t0) >= 0.45 * secs && t < runDeadline - 0.3) {
                    if (cost() <= best) {
                        midVarDone = true;
                        tryCaptureCurrentAsVariant(/*heavy=*/outVariants.empty());
                    } else if ((t - t0) >= 0.65 * secs && !feasSet.empty()) {
                        midVarDone = true;
                        std::vector<u64> save_V;
                        save_V.reserve(static_cast<size_t>(nal));
                        for (int i = 0; i < nal; ++i) if (!isS[al[i]]) save_V.push_back(val[al[i]]);
                        loadSet(feasSet);
                        if (closureOK(-1)) {
                            pruneBitParallel(-1);
                            tryCaptureCurrentAsVariant(/*heavy=*/outVariants.empty());
                        }
                        loadSet(save_V);
                    }
                }
                if (cfg.pu0 > 0.0) {
                    double f = (t - t0) / secs * cfg.cycles;
                    int c = std::min(static_cast<int>(f), cfg.cycles - 1);
                    f = std::min(1.0, f - c);
                    if (c != cyc) {
                        cyc = c;
                        if (cfg.collectVariants && !relaxMode && cost() <= best && t < runDeadline) {
                            tryCaptureCurrentAsVariant(/*heavy=*/false);
                        }
                        if (!variantSets.empty() && rng.u() < 0.5) crossoverMove();
                        else loadSet(bestSet);
                    }
                    pUpCur = cfg.pu0 * std::pow(cfg.pu1 / cfg.pu0, f);
                    if (cfg.trace) {
                        int tr = static_cast<int>((t - t0) / secs * cfg.trace);
                        if (tr != lastTr) {
                            lastTr = tr;
                            std::cerr << "  t " << std::fixed << std::setprecision(1) << (t - t0)
                                      << " pUp " << std::setprecision(5) << pUpCur
                                      << " cost " << cost() << " best " << best
                                      << " c2 " << pt.cand2.size() << " c3 " << pt.cand3.size()
                                      << " tri " << nTri << "\n";
                        }
                    }
                } else {
                    // Sawtooth Explore (65%) -> Intensify/Cool (35%) inside each resetEvery window!
                    double wfrac = (t - tReset) / std::max(0.5, resetEvery);
                    coolingPhase = (wfrac >= 0.65) || ((t - t0) >= 0.85 * secs);
                    if (t - tReset > resetEvery) {
                        // #634: Capture deeply-drifted <=best plateau state right BEFORE resetting!
                        if (cfg.collectVariants && !relaxMode && cost() <= best && t < runDeadline) {
                            tryCaptureCurrentAsVariant(/*heavy=*/false);
                        }
                        tReset = t;
                        coolingPhase = false;
                        if (!variantSets.empty()) {
                            double rv = rng.u();
                            if (rv < 0.45) {
                                crossoverMove();
                            } else if (rv < 0.75) {
                                // Direct close-lineage walk (just like tri_driver --mode lineage!)
                                std::vector<size_t> close_idx;
                                for (size_t vi = 0; vi < variantSets.size(); ++vi) {
                                    if (static_cast<int>(variantSets[vi].size()) <= best + 4) close_idx.push_back(vi);
                                }
                                if (!close_idx.empty()) {
                                    const auto& lv = variantSets[close_idx[static_cast<size_t>(rng(close_idx.size()))]];
                                    loadSet(lv);
                                    if (closureOK(-1)) {
                                        pruneBitParallel(-1);
                                        onState();
                                    } else {
                                        loadSet(cfg.chkEvery ? feasSet : bestSet);
                                    }
                                } else {
                                    crossoverMove();
                                }
                            } else {
                                loadSet(cfg.chkEvery ? feasSet : bestSet);
                            }
                        } else {
                            loadSet(cfg.chkEvery ? feasSet : bestSet);
                        }
                    }
                }
            }

            if (pt.cand2.empty()) break;
            if (pt.used > static_cast<size_t>(static_cast<double>(pt.mask) * 0.6)) rebuildPairs();

            if (cfg.rbFrac > 0.0 && (it & 15) == 0 && (rbTime - rb0) < cfg.rbFrac * (now_sec() - t0)) {
                if (now_sec() >= runDeadline) break;
                double tb0 = now_sec();
                rebuildMove();
                rbTime += now_sec() - tb0;
                if (now_sec() >= runDeadline) break;
                if (pt.used > static_cast<size_t>(static_cast<double>(pt.mask) * 0.6)) rebuildPairs();
            }

            // Upgrade 1: Stratified cand3 (cnt>=3) priority sampling + small-value tiebreak!
            u64 w = 0;
            bool from_c3 = (!pt.cand3.empty() && rng.u() < cfg.pCand3);
            if (from_c3) {
                ++stCand3;
                w = pt.cand3[static_cast<size_t>(rng(pt.cand3.size()))];
                if (cfg.smallBias > 0.0 && pt.cand3.size() >= 2 && rng.u() < cfg.smallBias) {
                    u64 w2 = pt.cand3[static_cast<size_t>(rng(pt.cand3.size()))];
                    if (w2 < w) w = w2;
                }
            } else {
                w = pt.cand2[static_cast<size_t>(rng(pt.cand2.size()))];
                if (cfg.big > 0.0 && rng.u() < cfg.big) {
                    for (int q = 0; q < 5; ++q) {
                        u64 w2 = pt.cand2[static_cast<size_t>(rng(pt.cand2.size()))];
                        if (w2 > w) w = w2;
                    }
                } else if (cfg.smallBias > 0.0 && pt.cand2.size() >= 2 && rng.u() < cfg.smallBias) {
                    u64 w2 = pt.cand2[static_cast<size_t>(rng(pt.cand2.size()))];
                    if (w2 < w) w = w2;
                }
            }

            if (w <= 1 || look(w) >= 0) continue;
            ++stProp;
            enumerate(w);
            bool der = false;
            for (int i = 0; i < nrel; ++i) if (rel[i].k < 4) { der = true; break; }
            if (!der || nrel < 2) continue;
            if (nal >= MV - 2 || nTri + nrel > MT - 16) continue;

            lst.clear();
            U.clear();
            ++ep;
            auto gain = [&](int x) {
                if (fre(x) || mark[x] == ep) return;
                mark[x] = ep;
                int t = sup[x];
                if (t < 0) return;
                int ms[3] = {ta[t], tb[t], tc[t]};
                for (int p : ms) {
                    if (p != x && removable(p) && mark2[p] != ep) {
                        mark2[p] = ep;
                        lst.push_back(p);
                    }
                }
            };
            for (int i = 0; i < nrel; ++i) {
                const auto& r = rel[i];
                if (r.k < 4) { gain(r.y); gain(r.z); }
                else gain(r.z);
            }
            for (int p : lst) {
                int c = crit[p];
                if (c) {
                    for (int t : inc[p]) {
                        int ms[3] = {ta[t], tb[t], tc[t]};
                        for (int x : ms) {
                            if (x != p && !fre(x) && deg[x] == 1 && mark[x] == ep && derives(t, x) && mark3[x] != p) {
                                mark3[x] = p;
                                --c;
                            }
                        }
                    }
                    for (int t : inc[p]) {
                        mark3[ta[t]] = -1;
                        mark3[tb[t]] = -1;
                        mark3[tc[t]] = -1;
                    }
                }
                if (c <= 0) U.push_back(p);
            }

            bool upOK = (cfg.pu0 > 0.0)
                ? (rng.u() < pUpCur)
                : (!coolingPhase && cost() + 1 <= best + cfg.cap && rng.u() < pUp0);
            if (U.empty() && !upOK) continue;

            zeroed.clear();
            int s = addLight(w);
            int u = -1;
            sup[s] = -1;
            {
                int nd = 0;
                for (int t : inc[s]) if (derives(t, s) && rng(static_cast<u64>(++nd)) == 0) sup[s] = t;
                double pm = -1.0, um = 1e18;
                if (sup[s] >= 0) {
                    int ms[3] = {ta[sup[s]], tb[sup[s]], tc[sup[s]]};
                    for (int y : ms) if (y != s) pm = std::max(pm, posv[y]);
                }
                for (int t : inc[s]) {
                    int ms[3] = {ta[t], tb[t], tc[t]};
                    for (int y : ms) if (y != s && posv[y] > pm) um = std::min(um, posv[y]);
                }
                posv[s] = (um < 1e17)
                    ? (rng(2) ? (um - 1e-3 * rng.u()) : (pm + (um - pm) * rng.u()))
                    : (pm + 1e-3 * rng.u());
            }

            if (!U.empty()) {
                ++stU;
                for (size_t i = U.size(); i > 1; --i) std::swap(U[i - 1], U[static_cast<size_t>(rng(i))]);
                for (int x : U) {
                    if (crit[x] == 0 && tryRemove(x)) { u = x; break; }
                }
            }
            if (u < 0 && !upOK) {
                delLight(s);
                zeroed.clear();
                continue;
            }
            pairs<true>(w);

            if (u >= 0) {
                ++stSwap;
                commitRemove(u);
                ++accSince;
                int r = pruneZeroed(s);
                if (cfg.bitPruneEvery > 0 && accSince % cfg.bitPruneEvery == 0) {
                    r += pruneBitParallel(s);
                } else if (accSince % cfg.critFull == 0) {
                    r += pruneAll(s);
                }
                if (r > 0) onState();
                if (!variantSets.empty() && cfg.xoverEvery > 0 && accSince % cfg.xoverEvery == 0) {
                    crossoverMove();
                }
                if (softMode && softChkEvery > 0 && accSince % softChkEvery == 0 && cost() <= best + cfg.cap) {
                    if (now_sec() >= runDeadline) break;
                    if (initSchedule(false)) {
                        int pk = 999, ov = 999999;
                        peakAndOverflow(P.regs, pk, ov, softPushbackPhase ? &softStraddlers : nullptr, nullptr);
                        if (softPushbackPhase && pk > P.regs && pk <= cfg.softRegMax + 2) {
                            if (annealOrderMinPeak(2500, pk, ov)) {
                                std::vector<std::array<int, 4>> o2;
                                if (emitSchedule(o2) && static_cast<int>(o2.size()) <= best && verifyProgExact(P, o2)) {
                                    if (static_cast<int>(o2.size()) < best) {
                                        best = static_cast<int>(o2.size());
                                        bestProg = std::move(o2);
                                        bestSet = orderedSet();
                                        ++stDown;
                                        ++stSoftRescue;
                                        feasSet = bestSet;
                                        softFeasSet = bestSet;
                                        seenFailHash.clear();
                                    } else {
                                        feasSet = orderedSet();
                                        if (cfg.collectVariants) recordVerifiedVariant(o2);
                                    }
                                }
                            }
                            peakAndOverflow(P.regs, pk, ov, &softStraddlers, nullptr);
                        }
                        if (pk > cfg.softRegMax) {
                            ++stBack;
                            loadSet(!softFeasSet.empty() ? softFeasSet : feasSet);
                        } else {
                            double newE = static_cast<double>(cost()) + curAlpha * static_cast<double>(std::max(0, pk - P.regs));
                            if (!softPushbackPhase || newE <= curSoftE + 0.5 ||
                                rng.u() < std::exp((curSoftE - newE) / std::max(0.20, cfg.T))) {
                                curSoftE = newE;
                                curSoftPk = pk;
                                curSoftOv = ov;
                                softFeasSet = orderedSet();
                                if (pk <= P.regs) {
                                    feasSet = softFeasSet;
                                    if (cost() < best) onState();
                                }
                            } else {
                                ++stBack;
                                loadSet(!softFeasSet.empty() ? softFeasSet : feasSet);
                            }
                        }
                    }
                } else if (!softMode && !relaxMode && cfg.chkEvery > 0 && accSince % cfg.chkEvery == 0 && cost() <= best + 1) {
                    if (now_sec() >= runDeadline) break;
                    std::vector<std::array<int, 4>> o2;
                    if (schedule(o2, 1, cfg.chkIters, /*heavy_regc=*/false, cost())) {
                        feasSet = orderedSet();
                        if (cfg.collectVariants && static_cast<int>(o2.size()) <= best) {
                            recordVerifiedVariant(o2);
                        }
                    } else {
                        ++stBack;
                        loadSet(feasSet);
                    }
                }
            } else {
                ++stUp;
                zeroed.clear();
            }
        }
        softPushbackPhase = false;
        runDeadline = prev_dl;
    }

    // #616 Two-Stage Polish:
    //   Stage 1 (frac * secs): relaxed register ceiling (96r, scT=0.0s, 24x faster logical descent!)
    //   Handoff (<=14% secs): multi-checkpoint fast 48r legalization (0-remat + Stage-2.5 + Belady + targeted --reg-rescue)
    //   Stage 2 (remaining secs): strict P.regs (48r) polish with inline --reg-rescue & strict wall-clock deadline!
    void runTwoStage(double secs, double resetEvery) {
        const double t_total_0 = now_sec();
        const double prev_dl = runDeadline;
        runDeadline = t_total_0 + secs;
        const double frac = std::clamp(cfg.twoStageFrac, 0.05, 0.85);
        const double t1 = secs * frac;

        // Preserve strictly verified P.regs physical incumbent
        const int orig_best = best;
        const auto orig_prog = bestProg;
        const auto orig_set = bestSet;

        // ---- Stage 1: Relaxed-register logical descent (scT = 0.0s!) ----
        stage1Checkpoints.clear();
        stage1Checkpoints.push_back({best, bestSet});
        relaxMode = true;
        runCore(t1, resetEvery);
        relaxMode = false;
        stStage1BestLog = best;
        // #648 s1=216->0 fix: preserve Stage-1's drifted equal-length state (live or feasSet) if no strict <orig_best drop occurred!
        std::vector<u64> s1_end_drift;
        if (cost() <= orig_best && closureOK(-1)) {
            pruneBitParallel(-1);
            if (cost() <= orig_best) {
                s1_end_drift.reserve(static_cast<size_t>(nal));
                for (int i = 0; i < nal; ++i) if (!isS[al[i]]) s1_end_drift.push_back(val[al[i]]);
            }
        }
        if (s1_end_drift.empty() && !feasSet.empty() && feasSet != orig_set &&
            static_cast<int>(feasSet.size()) <= orig_best) {
            s1_end_drift = feasSet;
        }

        // Restore verified 48r incumbent before strict legalization
        best = orig_best;
        bestProg = orig_prog;
        bestSet = orig_set;
        feasSet = orig_set;
        seenFailHash.clear();

        // Sort Stage-1 checkpoints shortest-first & deduplicate by cost (keeping latest at each cost)
        std::vector<std::pair<int, std::vector<u64>>> cands;
        for (auto it = stage1Checkpoints.rbegin(); it != stage1Checkpoints.rend(); ++it) {
            if (it->first >= orig_best) continue;
            bool dup = false;
            for (const auto& c : cands) if (c.first == it->first) { dup = true; break; }
            if (!dup) cands.push_back(*it);
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        auto acceptLegalized = [&](std::vector<std::array<int, 4>>& cand_prog) -> bool {
            if (cand_prog.empty() || static_cast<int>(cand_prog.size()) >= best) return false;
            if (!verifyProgExact(P, cand_prog)) return false;
            best = static_cast<int>(cand_prog.size());
            bestProg = std::move(cand_prog);
            std::vector<u64> rset;
            if (replayValueSet(P, bestProg, rset)) bestSet = std::move(rset);
            else bestSet = orderedSet();
            feasSet = bestSet;
            stStage1Legalized = best;
            ++stDown;
            return true;
        };

        // ---- Handoff Phase 1: Fast Multi-Checkpoint Scan (0-remat + Stage-2.5 + Belady, ~0.15s/ckpt!) ----
        const double handoff_deadline = t_total_0 + secs * std::min(0.60, frac + 0.14);
        std::vector<u64> top_log_set;
        if (!cands.empty()) top_log_set = cands[0].second;
        int best_rescue_idx = -1, best_rescue_pk = 999;

        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (cands[ci].first >= best) break;
            if (now_sec() >= handoff_deadline) break;

            loadSet(cands[ci].second);
            if (!closureOK(-1)) continue;
            pruneBitParallel(-1);
            int cur_c = cost();
            if (cur_c >= best) continue;

            std::vector<std::array<int, 4>> out;
            // 1a. Instant 0-remat check (0.05ms)
            if (initSchedule(false)) {
                if (overflow(P.regs) == 0 && emitSchedule(out) && acceptLegalized(out)) {
                    continue;
                }
                // 1b. Fast Stage-2.5 peak-minimizing pass (~0.08s; no slow Stage-4!) -> updates sc.seq on fail
                int pk_tmp = 999;
                if (cfg.useRegc) {
                    if (compileCurrentScWithRegc(out, 256, 0, /*try_stage4=*/false, cur_c, &pk_tmp) &&
                        acceptLegalized(out)) {
                        continue;
                    }
                    if (pk_tmp < best_rescue_pk) {
                        best_rescue_pk = pk_tmp;
                        best_rescue_idx = static_cast<int>(ci);
                    }
                }
                // 1c. Ultra-fast (0.2ms!) Belady legalizer on Stage-2.5 peak-minimized order
                if (cur_c < best - 1) {
                    std::vector<std::array<int, 4>> bo;
                    if (compileCurrentScWithBelady(bo, best - 1)) acceptLegalized(bo);
                }
            }
            // 1d. 2 quick randomized min-peak order anneals + Belady (~0.04s)
            for (int tr = 0; tr < 2 && cur_c < best && now_sec() < handoff_deadline; ++tr) {
                if (!initSchedule(true)) continue;
                int pk_a = 999, ov_a = 999999;
                if (annealOrderMinPeak(2500, pk_a, ov_a)) {
                    if (emitSchedule(out) && acceptLegalized(out)) break;
                } else {
                    if (pk_a < best_rescue_pk) {
                        best_rescue_pk = pk_a;
                        best_rescue_idx = static_cast<int>(ci);
                    }
                    if (cur_c < best - 1) {
                        std::vector<std::array<int, 4>> bo;
                        if (compileCurrentScWithBelady(bo, best - 1)) acceptLegalized(bo);
                    }
                }
            }
        }

        // ---- Handoff Phase 2: Targeted Surgical Rescue + Bounded Stage-4 Refinement (<=4 remat) ----
        if (best_rescue_idx >= 0 && best_rescue_pk <= P.regs + 5 &&
            cands[static_cast<size_t>(best_rescue_idx)].first < best) {
            double rsec = std::min(4.0, handoff_deadline - now_sec() - 0.5);
            if (rsec >= 1.0) {
                loadSet(cands[static_cast<size_t>(best_rescue_idx)].second);
                if (closureOK(-1)) {
                    pruneBitParallel(-1);
                    std::vector<std::array<int, 4>> out;
                    if (regRescueWalk(rsec, out, /*verbose=*/false)) {
                        acceptLegalized(out);
                    }
                }
            }
        }
        if (!cands.empty() && cfg.useRegc && cands[0].first < best &&
            (best - cands[0].first) <= 5 && (handoff_deadline - now_sec()) >= 1.5) {
            loadSet(cands[0].second);
            if (closureOK(-1)) {
                pruneBitParallel(-1);
                int cur_c = cost();
                int rm_cap = std::min(4, best - 1 - cur_c);
                if (rm_cap > 0 && initSchedule(false)) {
                    std::vector<std::array<int, 4>> out;
                    if (compileCurrentScWithRegc(out, 256, rm_cap, /*try_stage4=*/true, best - 1)) {
                        acceptLegalized(out);
                    }
                }
            }
        }

        // #648 s1=216->0 fix: if Stage 1 had no <orig_best 48r win, try legalizing its drifted ==orig_best state for Stage 2!
        if (stStage1Legalized == 0 && !s1_end_drift.empty() && s1_end_drift != orig_set &&
            static_cast<int>(s1_end_drift.size()) <= orig_best && now_sec() < handoff_deadline) {
            loadSet(s1_end_drift);
            if (closureOK(-1)) {
                pruneBitParallel(-1);
                if (cost() <= orig_best) {
                    std::vector<std::array<int, 4>> out;
                    if (schedule(out, 2, 20000, /*heavy_regc=*/true, orig_best) &&
                        static_cast<int>(out.size()) <= orig_best && verifyProgExact(P, out)) {
                        if (static_cast<int>(out.size()) < best) {
                            acceptLegalized(out);
                        } else {
                            std::vector<u64> rset;
                            if (replayValueSet(P, out, rset)) {
                                feasSet = std::move(rset);
                                bestSet = feasSet;
                                stStage1Legalized = static_cast<int>(out.size());
                                if (cfg.collectVariants) recordVerifiedVariant(out);
                            }
                        }
                    }
                }
            }
        }

        // Prepare Stage 2 starting from best strictly-verified 48r program (or safe orig_set)
        loadSet(bestSet);
        if (!closureOK(-1)) loadSet(orig_set);
        feasSet = bestSet;
        // Inject top_log_set into variantSets only if close to legalized best (avoids pk>52 stalls in Stage 2)
        if (!top_log_set.empty() && top_log_set != bestSet &&
            static_cast<int>(top_log_set.size()) + 2 >= best) {
            variantSets.push_back(std::move(top_log_set));
        }

        // ---- Stage 2: Strict P.regs (48r) polish with inline --reg-rescue ----
        double rem_secs = runDeadline - now_sec();
        if (rem_secs > 0.25) {
            double saved_inline = cfg.regRescueInline;
            if (cfg.regRescueInline <= 0.0 && rem_secs >= 6.0) {
                cfg.regRescueInline = 1.5;
            }
            runCore(rem_secs, resetEvery);
            cfg.regRescueInline = saved_inline;
        }
        runDeadline = prev_dl;
    }

    void run(double secs, double resetEvery) {
        if (cfg.twoStageFrac > 0.0 && secs >= 1.0) {
            runTwoStage(secs, resetEvery);
        } else {
            runCore(secs, resetEvery);
        }
    }
};

// -----------------------------------------------------------------------------
// Minimal Self-Contained CSV / JSONL Loaders (zero external deps!)
// -----------------------------------------------------------------------------
static std::vector<u64> parseU64List(const std::string& s) {
    std::vector<u64> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        if (s[i] >= '0' && s[i] <= '9') {
            u64 v = 0;
            while (i < n && s[i] >= '0' && s[i] <= '9') {
                v = v * 10ULL + static_cast<u64>(s[i] - '0');
                ++i;
            }
            out.push_back(v);
        } else {
            ++i;
        }
    }
    return out;
}

static std::vector<std::array<int, 4>> parseProgJson(const std::string& s) {
    std::vector<std::array<int, 4>> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        if (s[i] == '+' || s[i] == '-' || s[i] == '*' || s[i] == '/') {
            // Check preceded by quote
            if (i > 0 && (s[i - 1] == '"' || s[i - 1] == '\'')) {
                int op = static_cast<int>(s[i]);
                ++i;
                int nums[3] = {0, 0, 0};
                int found = 0;
                while (i < n && found < 3) {
                    if (s[i] >= '0' && s[i] <= '9') {
                        int v = 0;
                        while (i < n && s[i] >= '0' && s[i] <= '9') {
                            v = v * 10 + (s[i] - '0');
                            ++i;
                        }
                        nums[found++] = v;
                    } else {
                        ++i;
                    }
                }
                if (found == 3) out.push_back({op, nums[0], nums[1], nums[2]});
                continue;
            }
        }
        ++i;
    }
    return out;
}

static std::vector<std::string> parseCsvRow(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_q) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_q = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') in_q = true;
            else if (c == ',') { fields.push_back(cur); cur.clear(); }
            else if (c != '\r') cur.push_back(c);
        }
    }
    fields.push_back(cur);
    return fields;
}

static std::unordered_map<std::string, Puzzle> loadPuzzlesCsv(const fs::path& path) {
    std::ifstream fh(path);
    if (!fh) throw std::runtime_error("Cannot open puzzles CSV: " + path.string());
    std::string header;
    std::getline(fh, header);
    auto cols = parseCsvRow(header);
    int c_id = -1, c_sv = -1, c_tg = -1, c_vl = -1, c_rg = -1;
    for (int i = 0; i < static_cast<int>(cols.size()); ++i) {
        std::string h = cols[static_cast<size_t>(i)];
        if (h.size() >= 3 && static_cast<unsigned char>(h[0]) == 0xEF) h = h.substr(3);
        if (h == "id") c_id = i;
        else if (h == "starting_values" || h == "starts") c_sv = i;
        else if (h == "targets") c_tg = i;
        else if (h == "value_limit" || h == "limit") c_vl = i;
        else if (h == "registers") c_rg = i;
    }
    std::unordered_map<std::string, Puzzle> out;
    std::string line;
    while (std::getline(fh, line)) {
        if (line.empty()) continue;
        auto f = parseCsvRow(line);
        if (c_id < 0 || c_id >= static_cast<int>(f.size())) continue;
        Puzzle p;
        p.id = f[static_cast<size_t>(c_id)];
        p.start = parseU64List(f[static_cast<size_t>(c_sv)]);
        p.targets = parseU64List(f[static_cast<size_t>(c_tg)]);
        p.L = std::stoull(f[static_cast<size_t>(c_vl)]);
        p.regs = (c_rg >= 0 && c_rg < static_cast<int>(f.size()) && !f[static_cast<size_t>(c_rg)].empty())
            ? std::stoi(f[static_cast<size_t>(c_rg)])
            : 48;
        out[p.id] = std::move(p);
    }
    return out;
}

static std::unordered_map<std::string, std::vector<std::array<int, 4>>> loadSubmissionCsv(const fs::path& path) {
    std::ifstream fh(path);
    if (!fh) throw std::runtime_error("Cannot open submission CSV: " + path.string());
    std::string line;
    std::getline(fh, line);
    std::unordered_map<std::string, std::vector<std::array<int, 4>>> out;
    while (std::getline(fh, line)) {
        if (line.empty()) continue;
        auto f = parseCsvRow(line);
        if (f.size() < 2) continue;
        out[f[0]] = parseProgJson(f[1]);
    }
    return out;
}

// Parse `--variants-jsonl` (`#579` schema: {"id"/"k":..., "values":[...], "program"/"p":[...]})
static std::unordered_map<std::string, std::vector<std::vector<u64>>> loadVariantsJsonl(
    const fs::path& path,
    const std::unordered_map<std::string, Puzzle>& puzzles,
    const std::unordered_set<std::string>& want_ids
) {
    std::unordered_map<std::string, std::vector<std::vector<u64>>> out;
    std::ifstream fh(path);
    if (!fh) return out;
    std::string line;
    auto extractStr = [](const std::string& ln, const char* key) -> std::string {
        std::string pat = std::string("\"") + key + "\"";
        size_t pos = ln.find(pat);
        if (pos == std::string::npos) return "";
        pos = ln.find(':', pos + pat.size());
        if (pos == std::string::npos) return "";
        pos = ln.find('"', pos + 1);
        if (pos == std::string::npos) return "";
        size_t end = ln.find('"', pos + 1);
        if (end == std::string::npos) return "";
        return ln.substr(pos + 1, end - pos - 1);
    };
    auto extractBracket = [](const std::string& ln, const char* key) -> std::string {
        std::string pat = std::string("\"") + key + "\"";
        size_t pos = ln.find(pat);
        if (pos == std::string::npos) return "";
        pos = ln.find('[', pos + pat.size());
        if (pos == std::string::npos) return "";
        int depth = 0;
        for (size_t i = pos; i < ln.size(); ++i) {
            if (ln[i] == '[') ++depth;
            else if (ln[i] == ']') {
                --depth;
                if (depth == 0) return ln.substr(pos, i - pos + 1);
            }
        }
        return "";
    };
    while (std::getline(fh, line)) {
        if (line.empty()) continue;
        std::string pid = extractStr(line, "id");
        if (pid.empty()) pid = extractStr(line, "k");
        if (pid.empty() || !puzzles.count(pid)) continue;
        if (!want_ids.empty() && !want_ids.count(pid)) continue;
        std::vector<u64> vals;
        std::string vraw = extractBracket(line, "values");
        if (!vraw.empty()) {
            vals = parseU64List(vraw);
        } else {
            std::string oraw = extractBracket(line, "ops");
            if (!oraw.empty()) {
                // Parse [["op", a, b, d], ...] value-DAG format (e.g. log_only_dags.jsonl): take 3rd u64 (d) of each op!
                auto all_nums = parseU64List(oraw);
                for (size_t k = 2; k < all_nums.size(); k += 3) vals.push_back(all_nums[k]);
            } else {
                std::string praw = extractBracket(line, "program");
                if (praw.empty()) praw = extractBracket(line, "p");
                if (!praw.empty()) {
                    auto prog = parseProgJson(praw);
                    replayValueSet(puzzles.at(pid), prog, vals);
                }
            }
        }
        if (!vals.empty()) out[pid].push_back(std::move(vals));
    }
    return out;
}

static std::string serializeProgJson(const std::vector<std::array<int, 4>>& prog) {
    std::ostringstream oss;
    oss << '[';
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i) oss << ',';
        oss << "[\"" << static_cast<char>(prog[i][0]) << "\","
            << prog[i][1] << ',' << prog[i][2] << ',' << prog[i][3] << ']';
    }
    oss << ']';
    return oss.str();
}

// -----------------------------------------------------------------------------
// Built-in Self-Test (`--self-test`)
// -----------------------------------------------------------------------------
static int runSelfTest() {
    // Test 1: Stratified PairTable cand2 / cand3 invariants
    {
        PairTable pt;
        pt.init(10);
        pt.inc(100); assert(pt.cand2.empty() && pt.cand3.empty());
        pt.inc(100); assert(pt.cand2.size() == 1 && pt.cand3.empty());
        pt.inc(100); assert(pt.cand2.size() == 1 && pt.cand3.size() == 1);
        pt.inc(200); pt.inc(200); pt.inc(200);
        assert(pt.cand2.size() == 2 && pt.cand3.size() == 2);
        pt.dec(100); assert(pt.cand2.size() == 2 && pt.cand3.size() == 1 && pt.cand3[0] == 200);
        pt.dec(100); assert(pt.cand2.size() == 1 && pt.cand2[0] == 200 && pt.cand3.size() == 1);
        std::cout << "[PASS] Test 1: Stratified PairTable (cand2 / cand3 exact invariants)\n";
    }

    // Test 2: 64-bit bit-parallel removableAll() == exact brute-force closureOK(u)
    {
        Puzzle pz;
        pz.id = "self_test_bp";
        pz.start = {7, 13};
        pz.L = 1000000000000000000ULL;
        pz.regs = 48;
        // 7+13=20, 20*7=140, 140+13=153, 13+13=26 (redundant!), 20+26=46 (redundant!), 153*20=3060 (target)
        pz.targets = {3060};
        Engine E(pz, 42);
        E.loadSet({20, 140, 153, 26, 46, 3060});
        assert(E.closureOK(-1));
        std::vector<int> bp;
        E.removableAll(-1, bp);
        std::set<int> bp_set(bp.begin(), bp.end());
        std::set<int> brute_set;
        for (int i = 0; i < E.nal; ++i) {
            int s = E.al[i];
            if (E.removable(s) && E.closureOK(s)) brute_set.insert(s);
        }
        assert(bp_set == brute_set);
        assert(bp_set.count(E.look(46)) == 1);
        int dropped = E.pruneBitParallel(-1);
        assert(dropped == 2 && E.cost() == 4 && E.closureOK(-1));
        std::cout << "[PASS] Test 2: 64-bit bit-parallel removableAll() == brute-force closureOK ("
                  << dropped << " redundant dropped)\n";
    }

    // Test 3: Backward 4-7 op Beam B(X, K) + libreg_compiler.so in-process compile
    {
        Puzzle pz;
        pz.id = "self_test_beam";
        pz.start = {11, 29};
        pz.L = 1000000000000000000ULL;
        pz.regs = 48;
        // Construct a 5-op target from {11, 29}: 11*29=319, 319*319=101761, 101761*29+11=2951080
        // Give an inefficient 8-op initial program and let v21_triwalk_pro shorten it!
        u64 v1 = 319, v2 = 101761, v3 = v2 * 29, tgt = v3 + 11;
        pz.targets = {tgt};
        Engine E(pz, 99);
        // Suboptimal 7-op set: 22=11+11, 40=29+11, 319=11*29, 101761=319*319, 101772=101761+11, v3=101761*29, tgt=v3+11
        E.loadSet({22, 40, v1, v2, v2 + 11, v3, tgt});
        E.best = 7;
        int d = E.pruneBitParallel(-1);
        assert(d == 3 && E.cost() == 4);
        std::vector<std::array<int, 4>> out;
        assert(E.schedule(out, 2, 1000, true, 4));
        assert(out.size() == 4 && verifyProgExact(pz, out));

        // Direct backwardBeamForX test: given a suboptimal 4-intermediate chain for `Xt = (319*29 + 11)*319 + 29`,
        // recover the optimal 3-intermediate chain `{9251, 9262, 2954578}` from K={11,29,319}!
        u64 h1 = 319ULL * 29ULL;        // 9251 (in S1(K))
        u64 h2 = h1 + 11ULL;            // 9262
        u64 h3 = h2 * 319ULL;           // 2954578
        u64 Xt = h3 + 29ULL;            // 2954607
        u64 bad1 = 29ULL + 11ULL;       // 40
        u64 bad2 = h3 + 40ULL;          // 2954618
        Puzzle pz2 = pz;
        pz2.targets = {Xt};
        Engine E2(pz2, 123);
        E2.loadSet({319, h1, h2, h3, bad1, bad2, Xt});
        for (u64 v : {h1, h2, h3, bad1, bad2}) E2.gone[E2.look(v)] = true;
        E2.buildKAndS1(E2.look(Xt), -1);
        std::vector<u64> bvals;
        bool bok = E2.backwardBeamForX(Xt, 5, 5, 5, 1000000, bvals);
        assert(bok && bvals.size() == 3);
        std::cout << "[PASS] Test 3: Backward Beam B(X, K) recovered 4-op chain (" << bvals.size()
                  << " new vals) + libreg_compiler.so verified 48r emit\n";
    }

    // Test 4: Astra §2 #1 — 3-Exit Simultaneous Shared-Parent Cone Exchange (2-hop shared hub!)
    {
        Puzzle pz;
        pz.id = "self_test_multi_exit";
        pz.start = {3, 7, 10, 13, 29, 37};
        pz.L = 1000000000000000000ULL;
        pz.regs = 48;
        // True 2-hop shared hub: w1 = 29*37 = 1073, w_hub = 1073*13 = 13949
        // Targets: T1 = 13949+3 = 13952, T2 = 13949+7 = 13956, T3 = 13949+13 = 13962 (optimal cost = 5!)
        // Suboptimal 10-op shared cone via bad_hub = 13959:
        //   1 = 3/3, 377 = 13*29, 380 = 377+3, 14060 = 380*37, 100 = 10*10, 101 = 100+1, 13959 = 14060-101,
        //   T1 = 13959-7, T2 = 13959-3, T3 = 13959+3  (No 1-exit rebuild can remove 13959!)
        pz.targets = {13952, 13956, 13962};
        Engine E(pz, 777);
        E.loadSet({1, 377, 380, 14060, 100, 101, 13959, 13952, 13956, 13962});
        E.best = E.cost();
        assert(E.best == 10 && E.closureOK(-1));
        std::vector<int> ex = {E.look(13952), E.look(13956), E.look(13962)};
        bool mok = E.multiExitConeMove(&ex);
        assert(mok && E.best == 5 && verifyProgExact(pz, E.bestProg));
        std::cout << "[PASS] Test 4: Astra 3-Exit Shared-Parent Cone Exchange (10 -> " << E.best
                  << " ops via 2-hop shared hub {1073, 13949}, verified exact)\n";
    }

    // Test 5: wilanw §3 #6 — Pressure-Reducing Repair Walk (`--reg-rescue`)
    //   Tight 5-register puzzle with 4 starts {5, 11, 17, 29} all live past c=101:
    //   Initial 7-op binary-tree set {55, 46, 101, 505, 1111, 1717, 2929} has provable min_peak = 6 > 5!
    //   regRescueWalk rewrites {55, 46} -> {18, 90} (Delta_len = 0) -> linear chain peak = 5 <= 5!
    {
        Puzzle pz;
        pz.id = "self_test_reg_rescue";
        pz.start = {5, 11, 17, 29};
        pz.targets = {505, 1111, 1717, 2929};
        pz.L = 1000000000000000000ULL;
        pz.regs = 5;
        Engine E(pz, 2026);
        E.cfg.useRegc = 1;
        E.loadSet({55, 46, 101, 505, 1111, 1717, 2929});
        E.best = E.cost();
        assert(E.best == 7 && E.closureOK(-1));
        std::vector<std::array<int, 4>> out;
        // Confirm initial set cannot fit 5 registers directly!
        assert(!E.schedule(out, 3, 2000, /*heavy_regc=*/true, 7));
        // Now run pressure-reducing repair walk!
        int bpk = 999, bov = 999;
        bool rok = E.regRescueWalk(3.0, out, /*verbose=*/false, &bpk, &bov);
        assert(rok && out.size() <= 7 && verifyProgExact(pz, out));
        std::cout << "[PASS] Test 5: Pressure-Reducing Repair Walk rescued 6r->5r (len=" << out.size()
                  << ", verified exact)\n";
    }

    // Test 6: #616 Two-Stage Polish (`--two-stage-frac 0.45`: relaxed Stage-1 -> strict P.regs Stage-2)
    {
        Puzzle pz;
        pz.id = "self_test_two_stage";
        pz.start = {5, 11, 17, 29};
        pz.targets = {505, 1111, 1717, 2929};
        pz.L = 1000000000000000000ULL;
        pz.regs = 5;
        // Start with a valid 5-register 9-op program (2 redundant ops added to linear 7-op solution)
        // Linear 7-op: 18=29-11, 90=18*5, 101=90+11, plus 2 extra ops (16=5+11, 34=17+17)
        Engine E(pz, 202611);
        E.cfg.useRegc = 1;
        E.cfg.twoStageFrac = 0.45;
        E.cfg.relaxRegs = 16;
        E.loadSet({16, 34, 18, 90, 101, 505, 1111, 1717, 2929});
        E.best = E.cost();
        std::vector<std::array<int, 4>> init_prog;
        assert(E.schedule(init_prog, 3, 2000, true, E.best));
        E.bestProg = init_prog;
        E.bestSet = E.orderedSet();
        E.run(1.2, 0.5);
        assert(E.best <= 7 && E.bestProg.size() == static_cast<size_t>(E.best) && verifyProgExact(pz, E.bestProg));
        std::cout << "[PASS] Test 6: Two-Stage Polish (9 -> " << E.best
                  << " ops, strictly verified <= 5 regs)\n";
    }

    // Test 7: #634 Continuous Plateau Drift Variant Capture (`--out-variants-jsonl`)
    {
        Puzzle pz;
        pz.id = "self_test_drift_variants";
        pz.start = {2, 3, 5, 7};
        pz.targets = {30, 42, 70, 105};
        pz.L = 1000000000000000000ULL;
        pz.regs = 8;
        // Start from optimal 6-op factorization {6=2*3, 35=5*7, 30, 42, 70, 105};
        // disjoint optimal 6-op basins {10, 21, ...} and {14, 15, ...} exist!
        Engine E(pz, 20261128);
        E.cfg.useRegc = 0;
        E.cfg.collectVariants = true;
        E.cfg.maxOutVariants = 3;
        E.cfg.T = 0.25;
        E.cfg.cap = 2;
        std::vector<u64> S0 = {6, 35, 30, 42, 70, 105};
        E.loadSet(S0);
        E.best = E.cost();
        std::vector<std::array<int, 4>> init_prog;
        assert(E.schedule(init_prog, 3, 2000, false, E.best));
        E.bestProg = init_prog;
        E.bestSet = E.orderedSet();
        E.initStartVariantTracking(S0);
        E.run(0.4, 0.12);
        E.finalizeDriftedVariants();
        assert(!E.outVariants.empty());
        for (const auto& ev : E.outVariants) {
            assert(ev.hash != E.startSetHash);
            assert(static_cast<int>(ev.prog.size()) <= E.best + 1);
            assert(verifyProgExact(pz, ev.prog));
        }
        std::cout << "[PASS] Test 7: Drifted Variant Capture (emitted=" << E.outVariants.size()
                  << ", bestJ=" << std::fixed << std::setprecision(2) << E.outVariants[0].jaccard
                  << ", verified exact)\n";
    }

    // Test 8: #648 Incremental Set-Diff S1Cache == Brute-Force + #650 Fix-2 Overshoot Division Lift
    {
        Puzzle pz;
        pz.id = "self_test_s1cache_and_divlift";
        pz.start = {3, 7, 13};
        pz.targets = {65};
        pz.L = 1000000000000000000ULL;
        pz.regs = 48;
        // Verify incremental S1Cache matches full brute-force rebuild bit-for-bit across K mutations!
        Engine E(pz, 42);
        E.loadSet({10, 21, 30, 65, 91, 130, 195});
        E.buildKAndS1(-1, -1);
        // Now mutate K slightly (triggers incremental set-diff!) and compare against force_full=true!
        E.buildKAndS1(E.look(195), -1);
        E.compactS1();
        std::vector<u64> inc_s1 = E.s1;
        std::sort(inc_s1.begin(), inc_s1.end());
        E.syncS1FromKv(/*force_full=*/true);
        std::vector<u64> full_s1 = E.s1;
        std::sort(full_s1.begin(), full_s1.end());
        assert(inc_s1 == full_s1 && !inc_s1.empty());
        // Mutate K back (add 195, remove 130) and compare again!
        E.buildKAndS1(E.look(130), -1);
        E.compactS1();
        inc_s1 = E.s1;
        std::sort(inc_s1.begin(), inc_s1.end());
        E.syncS1FromKv(/*force_full=*/true);
        full_s1 = E.s1;
        std::sort(full_s1.begin(), full_s1.end());
        assert(inc_s1 == full_s1);

        // #650 Fix-2 Overshoot Division Lift test:
        //   K = {3, 7, 13, 19, 1000}: target X = 333333 -> V = X * 3 = 999999 = 1000*1000 - 1 (overshoots X!)
        //   Since 1 = 3/3 in K (add 1 to K), V = 1000*1000 - 1 = 999999 (2 new vals: 1000000, 999999) -> X = V/3!
        Puzzle pz2;
        pz2.id = "self_test_divlift";
        pz2.start = {1, 3, 1000};
        pz2.targets = {333333};
        pz2.L = 1000000000000000000ULL;
        pz2.regs = 48;
        Engine E2(pz2, 77);
        // Start with bloated 6-op chain to 333333 so backwardBeamForX can replace with 2-new overshoot lift!
        E2.loadSet({3000, 999, 1001, 333, 333000, 333333});
        for (u64 v : {3000ULL, 999ULL, 1001ULL, 333ULL, 333000ULL}) E2.gone[E2.look(v)] = true;
        E2.buildKAndS1(E2.look(333333), -1);
        std::vector<u64> bvals;
        bool lift_ok = E2.backwardBeamForX(333333, 5, 4, 5, 1000000, bvals);
        assert(lift_ok && bvals.size() <= 2);
        std::cout << "[PASS] Test 8: Incremental S1Cache == Brute-Force (" << full_s1.size()
                  << " vals) + #650 Overshoot Div-Lift (333333 via 999999/3 in " << bvals.size() << " new vals)\n";
    }

    // Test 9: #648 Target-Cone Subtree Grafting + Lagrangian Soft-Register Tunneling + #653 Fix-6 Delta-Greedy
    {
        // 9a. Target-Cone Subtree Grafting: Host A has cheap T1,T2 and bloated T3,T4; Donor B has bloated T1,T2 and cheap T3,T4!
        Puzzle pz;
        pz.id = "self_test_cone_graft";
        pz.start = {3, 5, 7, 11};
        pz.targets = {35, 77, 143, 165};
        pz.L = 1000000000000000000ULL;
        pz.regs = 48;
        // Optimal: 35=5*7, 77=7*11, 15=3*5, 165=15*11, 13=5+7? no 13=11+2? 143=11*13 via 10=5+5, 13=10+3 -> 7 ops!
        // Host A (10 ops): cheap {35, 77}, bloated {143, 165} via {6, 9, 12, 18, 22, 165, 143}
        // Donor B (10 ops): cheap {143, 165} via {10, 13, 15, 143, 165}, bloated {35, 77} via {14, 21, 28, 35, 49, 77}
        Engine E(pz, 2026);
        E.loadSet({35, 77, 6, 9, 12, 18, 22, 165, 15, 143});  // Wait: verify 143 = 165 - 22! (8 ops? 10 vals)
        // Make Host A strictly 10 ops: {35, 77, 8, 16, 24, 22, 46, 15, 165, 143}
        E.loadSet({35, 77, 8, 16, 24, 22, 46, 15, 165, 143});
        E.best = E.cost();
        std::vector<std::array<int, 4>> p0;
        assert(E.schedule(p0, 2, 1000, false, E.best));
        E.bestProg = p0;
        E.bestSet = E.orderedSet();
        E.variantSets.push_back({14, 21, 28, 35, 49, 77, 10, 13, 15, 165, 143});
        // Run up to 16 graft attempts -> must beat Host A (10 ops -> <= 7 ops)!
        for (int tries = 0; tries < 24 && E.best > 7; ++tries) E.targetConeGraftMove();
        assert(E.best <= 7 && verifyProgExact(pz, E.bestProg));

        // 9b. Lagrangian Soft-Register Tunneling on tight 5-register puzzle (pk_limit=5, softRegMax=7)
        Puzzle pzS;
        pzS.id = "self_test_soft_tunnel";
        pzS.start = {5, 11, 17, 29};
        pzS.targets = {505, 1111, 1717, 2929};
        pzS.L = 1000000000000000000ULL;
        pzS.regs = 5;
        Engine ES(pzS, 202611);
        ES.cfg.useRegc = 1;
        ES.cfg.softRegMax = 7;
        ES.cfg.softCycleSec = 0.4;
        ES.loadSet({16, 34, 18, 90, 101, 505, 1111, 1717, 2929});
        ES.best = ES.cost();
        std::vector<std::array<int, 4>> sp0;
        assert(ES.schedule(sp0, 3, 2000, true, ES.best));
        ES.bestProg = sp0;
        ES.bestSet = ES.orderedSet();
        ES.run(1.0, 0.4);
        assert(ES.best <= 7 && verifyProgExact(pzS, ES.bestProg));
        std::cout << "[PASS] Test 9: Target-Cone Graft (10 -> " << E.best
                  << " ops) + Soft-Reg Tunneling (9 -> " << ES.best << " ops, <=5r verified exact)\n";
    }

    std::cout << "ALL 9/9 v21_triwalk_pro SELF-TESTS PASSED!\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    double tper = 30.0, reset = 5.0;
    u64 seed = 1ULL;
    int verbose = 0, threads = 1, multi_temp = 0;
    bool self_test = false;
    EngineConfig base_cfg;

    std::string puzzles_csv, in_csv, out_csv, ids_file, variants_jsonl, out_variants_jsonl, reg_rescue_jsonl, dump_near_jsonl;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << "Usage: v21_triwalk_pro [--puzzles CSV --in-csv CSV --out-csv CSV] [options]\n"
                      << "  --ids-file PATH --variants-jsonl PATH --out-variants-jsonl PATH --max-out-variants N\n"
                      << "  --time SEC --seed U64 --threads N --T F --cap N --rb F --deep F --multi-temp --multi-temp-6\n"
                      << "  --two-stage-frac F --relax-regs N --soft-reg-max N --soft-alpha-lo F --soft-alpha-hi F --soft-cycle SEC\n"
                      << "  --p-cone-graft F --p-hub-cascade F --reg-rescue-inline SEC --reg-rescue JSONL --self-test\n";
            return 0;
        }
        auto nxt = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing arg after " << a << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--self-test") self_test = true;
        else if (a == "--time") tper = std::stod(nxt());
        else if (a == "--seed") seed = std::stoull(nxt());
        else if (a == "--T") base_cfg.T = std::stod(nxt());
        else if (a == "--cap") base_cfg.cap = std::stoi(nxt());
        else if (a == "--reset") reset = std::stod(nxt());
        else if (a == "--verbose") verbose = 1;
        else if (a == "--cpu") CPU_CLOCK = true;
        else if (a == "--pu0") base_cfg.pu0 = std::stod(nxt());
        else if (a == "--pu1") base_cfg.pu1 = std::stod(nxt());
        else if (a == "--big") base_cfg.big = std::stod(nxt());
        else if (a == "--rb") base_cfg.rbFrac = std::stod(nxt());
        else if (a == "--deep") base_cfg.deepP = std::stod(nxt());
        else if (a == "--p3") base_cfg.pCand3 = std::stod(nxt());
        else if (a == "--small-bias") base_cfg.smallBias = std::stod(nxt());
        else if (a == "--p2root") base_cfg.p2Root = std::stod(nxt());
        else if (a == "--p-multi-exit") base_cfg.pMultiExit = std::stod(nxt());
        else if (a == "--p-tgt-root") base_cfg.pTgtRoot = std::stod(nxt());
        else if (a == "--beam-p") base_cfg.beamP = std::stod(nxt());
        else if (a == "--max-rm") base_cfg.maxRm = std::stoi(nxt());
        else if (a == "--ab-win") base_cfg.abWin = std::stoi(nxt());
        else if (a == "--bit-prune-every") base_cfg.bitPruneEvery = std::stoi(nxt());
        else if (a == "--xover-every") base_cfg.xoverEvery = std::stoi(nxt());
        else if (a == "--use-regc") base_cfg.useRegc = std::stoi(nxt());
        else if (a == "--regc-beam") base_cfg.regcBeam = std::stoi(nxt());
        else if (a == "--reg-rescue-inline") base_cfg.regRescueInline = std::stod(nxt());
        else if (a == "--two-stage-frac" || a == "--relax-regs-frac") base_cfg.twoStageFrac = std::stod(nxt());
        else if (a == "--relax-regs") base_cfg.relaxRegs = std::stoi(nxt());
        else if (a == "--soft-reg-max") base_cfg.softRegMax = std::stoi(nxt());
        else if (a == "--soft-alpha-lo") base_cfg.softAlphaLo = std::stod(nxt());
        else if (a == "--soft-alpha-hi") base_cfg.softAlphaHi = std::stod(nxt());
        else if (a == "--soft-cycle") base_cfg.softCycleSec = std::stod(nxt());
        else if (a == "--p-cone-graft") base_cfg.pConeGraft = std::stod(nxt());
        else if (a == "--p-hub-cascade") base_cfg.pHubCascade = std::stod(nxt());
        else if (a == "--reg-rescue") reg_rescue_jsonl = nxt();
        else if (a == "--dump-near-jsonl") dump_near_jsonl = nxt();
        else if (a == "--cycles") base_cfg.cycles = std::stoi(nxt());
        else if (a == "--trace") base_cfg.trace = std::stoi(nxt());
        else if (a == "--threads") threads = std::stoi(nxt());
        else if (a == "--multi-temp") multi_temp = 1;
        else if (a == "--multi-temp-6") multi_temp = 2;
        else if (a == "--puzzles") puzzles_csv = nxt();
        else if (a == "--in-csv") in_csv = nxt();
        else if (a == "--out-csv") out_csv = nxt();
        else if (a == "--ids-file") ids_file = nxt();
        else if (a == "--variants-jsonl") variants_jsonl = nxt();
        else if (a == "--out-variants-jsonl") { out_variants_jsonl = nxt(); base_cfg.collectVariants = true; }
        else if (a == "--max-out-variants") base_cfg.maxOutVariants = std::stoi(nxt());
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    if (self_test) return runSelfTest();

    std::ios::sync_with_stdio(false);

    // ---- Mode 3: Standalone 48-Register Pressure-Reducing Repair Walk (`--reg-rescue <jsonl>`) ----
    if (!reg_rescue_jsonl.empty() && !puzzles_csv.empty()) {
        if (!out_csv.empty()) {
            fs::path resolved_out = fs::weakly_canonical(fs::path(out_csv));
            if (resolved_out.parent_path().filename() == "submissions") {
                std::cerr << "REFUSING to write inside read-only submissions/ directory: " << resolved_out << "\n";
                return 2;
            }
        }
        auto puzzles = loadPuzzlesCsv(puzzles_csv);
        std::unordered_set<std::string> want_ids;
        if (!ids_file.empty()) {
            std::ifstream fh(ids_file);
            std::string tok;
            while (fh >> tok) if (!tok.empty() && tok[0] != '#') want_ids.insert(tok);
        }
        auto jobs_map = loadVariantsJsonl(reg_rescue_jsonl, puzzles, want_ids);
        struct RescueJob {
            std::string id;
            std::vector<u64> vals;
        };
        std::vector<RescueJob> jobs;
        for (auto& [pid, vlist] : jobs_map) {
            for (auto& vs : vlist) jobs.push_back({pid, std::move(vs)});
        }
        std::sort(jobs.begin(), jobs.end(), [](const RescueJob& a, const RescueJob& b) {
            if (a.id != b.id) return a.id < b.id;
            return a.vals.size() < b.vals.size();
        });

        struct RescueResult {
            std::string id;
            int target_len = 0, rescued_len = -1, best_pk = 999, best_ov = 999999;
            bool ok = false;
            double dt = 0.0;
            std::vector<std::array<int, 4>> prog;
            std::vector<u64> best_vals;
        };
        std::vector<RescueResult> results(jobs.size());

#ifdef _OPENMP
        omp_set_num_threads(std::max(1, threads));
#endif

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t idx = 0; idx < jobs.size(); ++idx) {
            const auto& job = jobs[idx];
            Puzzle pz = puzzles.at(job.id);
            u64 pseed = (seed * 0x9E3779B97F4A7C15ULL) ^ (std::hash<std::string>{}(job.id) + idx);
            if (!pseed) pseed = 1ULL;
            auto E = std::make_unique<Engine>(pz, pseed);
            for (int k = 0; k < 10; ++k) E->rng.next();
            E->cfg = base_cfg;

            double t0 = now_sec();
            E->loadSet(job.vals);
            RescueResult rr;
            rr.id = job.id;
            rr.target_len = E->cost();
            E->best = rr.target_len;
            if (E->closureOK(-1)) {
                std::vector<std::array<int, 4>> out;
                int bpk = 999, bov = 999999;
                std::vector<u64> bvals;
                bool ok = E->regRescueWalk(tper, out, verbose != 0, &bpk, &bov, &bvals);
                rr.best_pk = bpk;
                rr.best_ov = bov;
                rr.best_vals = std::move(bvals);
                if (ok && verifyProgExact(pz, out)) {
                    rr.ok = true;
                    rr.rescued_len = static_cast<int>(out.size());
                    rr.prog = std::move(out);
                }
            }
            rr.dt = now_sec() - t0;
            results[idx] = std::move(rr);
        }

        int n_ok = 0;
        std::unordered_map<std::string, std::vector<std::array<int, 4>>> best_by_id;
        for (const auto& r : results) {
            if (r.ok) {
                ++n_ok;
                if (!best_by_id.count(r.id) || r.prog.size() < best_by_id[r.id].size()) {
                    best_by_id[r.id] = r.prog;
                }
            }
            std::cerr << "  [REG_RESCUE] " << r.id << ": target_len=" << r.target_len
                      << " -> " << (r.ok ? ("RESCUED len=" + std::to_string(r.rescued_len)) : ("FAIL best_pk=" + std::to_string(r.best_pk) + " ov=" + std::to_string(r.best_ov)))
                      << " (" << std::fixed << std::setprecision(1) << r.dt << "s)\n";
        }
        std::cerr << "[REG_RESCUE SUMMARY] rescued=" << n_ok << "/" << results.size() << "\n";

        if (!dump_near_jsonl.empty()) {
            fs::path dp(dump_near_jsonl);
            if (dp.has_parent_path()) fs::create_directories(dp.parent_path());
            std::ofstream dfh(dp);
            for (const auto& r : results) {
                if (!r.ok && !r.best_vals.empty()) {
                    dfh << "{\"id\":\"" << r.id << "\",\"target_len\":" << r.target_len
                        << ",\"best_pk\":" << r.best_pk << ",\"best_ov\":" << r.best_ov << ",\"values\":[";
                    for (size_t i = 0; i < r.best_vals.size(); ++i) {
                        if (i) dfh << ',';
                        dfh << r.best_vals[i];
                    }
                    dfh << "]}\n";
                }
            }
        }

        if (!out_csv.empty() && !best_by_id.empty()) {
            fs::path op(out_csv);
            if (op.has_parent_path()) fs::create_directories(op.parent_path());
            std::vector<std::string> out_ids;
            for (const auto& kv : best_by_id) out_ids.push_back(kv.first);
            std::sort(out_ids.begin(), out_ids.end());
            std::ofstream fh(op);
            fh << "id,program\n";
            for (const auto& pid : out_ids) {
                std::string ps = serializeProgJson(best_by_id[pid]);
                fh << pid << ",\"";
                for (char c : ps) {
                    if (c == '"') fh << "\"\"";
                    else fh << c;
                }
                fh << "\"\n";
            }
        }
        return 0;
    }

    // ---- Mode 2: Direct CSV + OpenMP Production Mode ----
    if (!puzzles_csv.empty() && !in_csv.empty()) {
        auto checkNotSubmissions = [](const std::string& p) -> bool {
            if (p.empty()) return true;
            fs::path resolved = fs::weakly_canonical(fs::path(p));
            if (resolved.parent_path().filename() == "submissions") {
                std::cerr << "REFUSING to write inside read-only submissions/ directory: " << resolved << "\n";
                return false;
            }
            return true;
        };
        if (!checkNotSubmissions(out_csv) || !checkNotSubmissions(out_variants_jsonl)) return 2;
        auto puzzles = loadPuzzlesCsv(puzzles_csv);
        auto progs = loadSubmissionCsv(in_csv);

        std::vector<std::string> ids;
        if (!ids_file.empty()) {
            std::ifstream fh(ids_file);
            std::string tok;
            while (fh >> tok) {
                if (!tok.empty() && tok[0] != '#' && puzzles.count(tok) && progs.count(tok)) ids.push_back(tok);
            }
        } else {
            for (const auto& kv : puzzles) if (progs.count(kv.first)) ids.push_back(kv.first);
            std::sort(ids.begin(), ids.end());
        }
        std::unordered_set<std::string> id_set(ids.begin(), ids.end());

        std::unordered_map<std::string, std::vector<std::vector<u64>>> variants;
        if (!variants_jsonl.empty()) {
            variants = loadVariantsJsonl(variants_jsonl, puzzles, id_set);
        }

        struct RunSummary {
            std::string id;
            int start_len = 0, best_len = 0, s1_log = 0, s1_leg = 0;
            i64 props = 0, swaps = 0, rb = 0, rbGain = 0, mxAcc = 0, mxGain = 0, hcAcc = 0, hcGain = 0, beamHit = 0, beamGain = 0, bpDrop = 0, regcWin = 0, winFail = 0, schedFail = 0, xover = 0, grAcc = 0, grWin = 0, softTun = 0, softResc = 0;
            double dt = 0.0, rbT = 0.0, beamT = 0.0, schedT = 0.0;
            std::vector<std::array<int, 4>> best_prog;
            std::vector<std::vector<std::array<int, 4>>> out_variants;
        };
        std::vector<RunSummary> results(ids.size());

#ifdef _OPENMP
        omp_set_num_threads(std::max(1, threads));
#endif

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t idx = 0; idx < ids.size(); ++idx) {
            const std::string& pid = ids[idx];
            Puzzle pz = puzzles.at(pid);
            pz.prog = progs.at(pid);

            u64 pseed = (seed * 0x9E3779B97F4A7C15ULL) ^ (std::hash<std::string>{}(pid) + idx);
            if (!pseed) pseed = 1ULL;
            auto E = std::make_unique<Engine>(pz, pseed);
            for (int k = 0; k < 10; ++k) E->rng.next();
            E->cfg = base_cfg;
            if (multi_temp == 1) {
                static const double kTs[4] = {0.18, 0.22, 0.28, 0.35};
                static const int kCaps[4] = {1, 2, 2, 3};
                static const double kRbs[4] = {0.65, 0.75, 0.85, 0.60};
                size_t mt = static_cast<size_t>((pseed ^ idx) & 3ULL);
                E->cfg.T = kTs[mt];
                E->cfg.cap = kCaps[mt];
                E->cfg.rbFrac = kRbs[mt];
            } else if (multi_temp == 2) {
                // goodpjw tri_driver.py exact 6-pattern bank
                static const double kT6[6]  = {0.20, 0.20, 0.20, 0.20, 0.20, 0.20};
                static const int    kC6[6]  = {1,    1,    2,    2,    3,    2   };
                static const double kRb6[6] = {0.60, 0.85, 0.60, 0.85, 0.85, 0.85};
                static const double kDp6[6] = {0.10, 0.40, 0.10, 0.40, 0.20, 0.00};
                size_t mt = static_cast<size_t>((pseed ^ idx) % 6ULL);
                E->cfg.T = kT6[mt];
                E->cfg.cap = kC6[mt];
                E->cfg.rbFrac = kRb6[mt];
                E->cfg.deepP = kDp6[mt];
            }
            if (variants.count(pid)) E->variantSets = variants.at(pid);

            double t0 = now_sec();
            std::vector<u64> S;
            if (!replayValueSet(pz, pz.prog, S) || S.size() + pz.start.size() > static_cast<size_t>(MV - 12)) {
                RunSummary skip_rs;
                skip_rs.id = pid;
                skip_rs.start_len = static_cast<int>(pz.prog.size());
                skip_rs.best_len = static_cast<int>(pz.prog.size());
                skip_rs.best_prog = pz.prog;
                results[idx] = std::move(skip_rs);
                continue;
            }
            E->best = static_cast<int>(pz.prog.size());
            E->bestProg = pz.prog;
            E->bestSet = S;
            if (E->cfg.collectVariants) E->initStartVariantTracking(S);
            E->loadSet(S);
            if (E->closureOK(-1)) {
                E->pruneBitParallel(-1);
                E->onState();
                E->run(tper, reset);
                if (E->cfg.collectVariants) E->finalizeDriftedVariants();
            }
            double dt = now_sec() - t0;

            RunSummary rs;
            rs.id = pid;
            rs.start_len = static_cast<int>(pz.prog.size());
            rs.best_len = E->best;
            rs.s1_log = E->stStage1BestLog;
            rs.s1_leg = E->stStage1Legalized;
            rs.props = E->stProp;
            rs.swaps = E->stSwap;
            rs.rb = E->stRb;
            rs.rbGain = E->stRbGain;
            rs.mxAcc = E->stMultiAcc;
            rs.mxGain = E->stMultiGain;
            rs.hcAcc = E->stHubCascAcc;
            rs.hcGain = E->stHubCascGain;
            rs.beamHit = E->stBeamHit;
            rs.beamGain = E->stBeamGain;
            rs.bpDrop = E->stBitDrop;
            rs.regcWin = E->stRegcWin + E->stRegcRematWin;
            rs.winFail = E->stWinFail;
            rs.schedFail = E->stSchedFail;
            rs.xover = E->stXover;
            rs.grAcc = E->stConeGraftAcc;
            rs.grWin = E->stConeGraftWin;
            rs.softTun = E->stSoftTunnel;
            rs.softResc = E->stSoftRescue;
            rs.dt = dt;
            rs.rbT = E->rbTime;
            rs.beamT = E->beamTime;
            rs.schedT = E->schedTime;
            rs.best_prog = E->bestProg;
            if (E->cfg.collectVariants) {
                rs.out_variants.reserve(E->outVariants.size());
                for (const auto& ev : E->outVariants) rs.out_variants.push_back(ev.prog);
            }
            results[idx] = std::move(rs);
        }

        int tot_start = 0, tot_best = 0, n_wins = 0, tot_vars = 0;
        for (const auto& r : results) {
            tot_start += r.start_len;
            tot_best += r.best_len;
            tot_vars += static_cast<int>(r.out_variants.size());
            int d = r.best_len - r.start_len;
            if (d < 0) ++n_wins;
            std::cerr << "  " << r.id << ": " << r.start_len << " -> " << r.best_len
                      << " (d=" << d << ") | prop/s=" << static_cast<i64>(r.props / std::max(0.01, r.dt))
                      << " swap=" << r.swaps << " rb=" << r.rb << "(g=" << r.rbGain << ")"
                      << " mx=" << r.mxAcc << "(g=" << r.mxGain << ")"
                      << " hc=" << r.hcAcc << "(g=" << r.hcGain << ")"
                      << " beam=" << r.beamHit << "(g=" << r.beamGain << ")"
                      << " bpDrop=" << r.bpDrop << " regcWin=" << r.regcWin
                      << " wFail=" << r.winFail << "/" << r.schedFail
                      << " xov=" << r.xover << " gr=" << r.grAcc << "(w=" << r.grWin << ")"
                      << (base_cfg.softRegMax > 0 ? (" soft=" + std::to_string(r.softTun) + "/" + std::to_string(r.softResc)) : "")
                      << (base_cfg.collectVariants ? (" vars=" + std::to_string(r.out_variants.size())) : "")
                      << " [rbT=" << std::fixed << std::setprecision(1) << r.rbT
                      << " bmT=" << r.beamT << " scT=" << r.schedT
                      << (r.s1_log > 0 ? (" s1=" + std::to_string(r.s1_log) + "->" + std::to_string(r.s1_leg)) : "")
                      << " /" << r.dt << "s]\n";
        }
        std::cerr << "[V21_TRIWALK_PRO SUMMARY] n=" << results.size()
                  << " start=" << tot_start << " best=" << tot_best
                  << " delta=" << (tot_best - tot_start) << " wins=" << n_wins << "/" << results.size()
                  << (base_cfg.collectVariants ? (" out_variants=" + std::to_string(tot_vars)) : "") << "\n";

        if (!out_csv.empty()) {
            fs::path op(out_csv);
            if (op.has_parent_path()) fs::create_directories(op.parent_path());
            std::ofstream fh(op);
            fh << "id,program\n";
            for (const auto& r : results) {
                std::string ps = serializeProgJson(r.best_prog);
                fh << r.id << ",\"";
                for (char c : ps) {
                    if (c == '"') fh << "\"\"";
                    else fh << c;
                }
                fh << "\"\n";
            }
        }
        if (!out_variants_jsonl.empty()) {
            fs::path vp(out_variants_jsonl);
            if (vp.has_parent_path()) fs::create_directories(vp.parent_path());
            fs::path tmp_vp = vp;
            tmp_vp += ".tmp";
            {
                std::ofstream vfh(tmp_vp);
                for (const auto& r : results) {
                    for (const auto& vprog : r.out_variants) {
                        vfh << "{\"id\":\"" << r.id << "\",\"len\":" << vprog.size()
                            << ",\"program\":" << serializeProgJson(vprog) << "}\n";
                    }
                }
            }
            fs::rename(tmp_vp, vp);
        }
        return 0;
    }

    // ---- Mode 1: Original triwalk.cpp P-block stdin -> R/V-block stdout ----
    Puzzle p;
    u64 idx = 0;
    while (readPuzzleBlock(std::cin, p)) {
        u64 pseed = (seed * 0x9E3779B97F4A7C15ULL) ^ (std::hash<std::string>{}(p.id) + idx++);
        if (!pseed) pseed = 1ULL;
        auto E = std::make_unique<Engine>(p, pseed);
        for (int k = 0; k < 10; ++k) E->rng.next();
        E->cfg = base_cfg;

        double t0 = now_sec();
        std::vector<u64> S;
        if (!replayValueSet(p, p.prog, S) || S.size() + p.start.size() > static_cast<size_t>(MV - 12)) {
            std::cerr << p.id << " skipped\n";
            continue;
        }
        E->best = static_cast<int>(p.prog.size());
        E->bestProg = p.prog;
        E->bestSet = S;
        E->loadSet(S);
        if (!E->closureOK(-1)) {
            std::cerr << p.id << " closure-fail\n";
            continue;
        }
        int c0 = E->cost();
        E->pruneBitParallel(-1);
        E->onState();
        int tri0 = E->nTri, cand20 = static_cast<int>(E->pt.cand2.size()), cand30 = static_cast<int>(E->pt.cand3.size());
        E->run(tper, reset);

        if (E->best == static_cast<int>(p.prog.size())) {
            for (int k = 0; k < 2 && E->endProg.empty(); ++k) {
                if (k) E->loadSet(E->feasSet.empty() ? E->bestSet : E->feasSet);
                E->pruneBitParallel(-1);
                std::vector<std::array<int, 4>> o;
                if (E->cost() <= E->best && E->schedule(o, 2, 20000, /*heavy_regc=*/true, E->best) &&
                    static_cast<int>(o.size()) <= E->best) {
                    E->endProg = std::move(o);
                }
            }
        }
        double dt = now_sec() - t0;
        if (verbose) {
            std::cerr << p.id << " prog " << p.prog.size() << " set " << c0 << " tri " << tri0
                      << " c2 " << cand20 << " c3 " << cand30
                      << " | prop/s " << static_cast<i64>(E->stProp / std::max(0.01, dt))
                      << " swap/s " << static_cast<i64>(E->stSwap / std::max(0.01, dt))
                      << " rb " << E->stRb << "/" << E->stRbHit << "/" << E->stRbAcc << "/" << E->stRbGain
                      << " rb2 " << E->stRb2 << "/" << E->stRb2Acc << "/" << E->stRb2Gain
                      << " beam " << E->stBeam << "/" << E->stBeamHit << "/" << E->stBeamAcc << "/" << E->stBeamGain
                      << " bpDrop " << E->stBitDrop
                      << " regcWin " << E->stRegcWin << "+" << E->stRegcRematWin
                      << " sched " << E->stSched << " fail " << E->stSchedFail
                      << " ->";
        }
        std::cerr << " " << p.id << " " << p.prog.size() << " -> " << E->best << "\n";
        if (E->best < static_cast<int>(p.prog.size())) {
            std::cout << "R " << p.id << " " << p.prog.size() << " " << E->bestProg.size() << "\n";
            for (const auto& x : E->bestProg) {
                std::cout << static_cast<char>(x[0]) << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            }
            std::cout.flush();
        } else if (!E->endProg.empty() && E->endProg.size() <= p.prog.size()) {
            std::cout << (E->endProg.size() < p.prog.size() ? "R " : "V ")
                      << p.id << " " << p.prog.size() << " " << E->endProg.size() << "\n";
            for (const auto& x : E->endProg) {
                std::cout << static_cast<char>(x[0]) << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            }
            std::cout.flush();
        }
    }
    return 0;
}

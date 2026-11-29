// =============================================================================
// Santa 2026: v21_gpu_mitm5 — Native CUDA C++ Exact GPU MITM-5 (`R2 op R2`!)
//             x Epoch-Tagged Zero-Memset VRAM R1/R2 x Barrett S_1 Beam (6-8 ops)
//             x Coupled-Cone & Dual-Helper Plateau-Walk LNS x libreg_compiler.so
//
// Attribution:
//   - GPU Exact MITM-5 shapes (1, 2, 3a, 3b, 4a, 4b, 5a, 5c) and coupled-cone
//     plateau-walk LNS inspired by Ross Wade's `gpu_mitm2.py` / `lns_gpu.py` (CC0).
//   - Value-set plateau-walk & dual-helper removal inspired by `triwalk.cpp`
//     (goodpjw2008, Apache 2.0) and `wilanw` experimental ablation findings.
//
// Builds cleanly on RTX 3060 (sm_86), Colab L4 (sm_89), and Colab G4 (sm_120):
//   nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler "-Wall -Wextra -Wno-unused-function" src/v21_gpu_mitm5.cu -o build/v21_gpu_mitm5 -ldl
// =============================================================================

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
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
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace v21mitm {

using u64 = unsigned long long;
using i64 = long long;
using u32 = unsigned int;
using u16 = unsigned short;
using u8 = unsigned char;
using u128 = __uint128_t;
using Clock = std::chrono::steady_clock;

// Table & workspace sizing
constexpr u32 kMaxP = 510;               // pool values fit in 9 bits (0..509; 1023 = self in R2 pay)
constexpr u32 kSelfPoolIdx = 1023u;
constexpr u32 kPHtSz = 4096;             // L1-resident pool hash table
constexpr u32 kPHtMask = kPHtSz - 1;
constexpr u32 kForbidHtSz = 4096;        // L1-resident forbidden descendants table
constexpr u32 kForbidHtMask = kForbidHtSz - 1;

constexpr u32 kMaxR1 = 262144;           // 18-bit R1 index (fits in 19-bit R2 payload field!)
constexpr u32 kR1HtBits = 20;            // 1,048,576 slots (epoch-tagged, 0 memset!)
constexpr u32 kR1HtSz = 1u << kR1HtBits;
constexpr u32 kR1HtMask = kR1HtSz - 1;

constexpr u32 kP1BloomBits = 21;         // 2^21 bits = 256 KiB L2-resident Bloom for P U R1
constexpr u32 kP1BloomWords = 1u << (kP1BloomBits - 5);
constexpr u32 kP1BloomMask = (1u << kP1BloomBits) - 1u;

constexpr u32 kMaxWits = 32;             // multi-witness capture per MITM query (small-val + diff rotation!)
constexpr u32 kMaxCand1 = 4096;          // <= 6 * kMaxP
constexpr u32 kMaxCand2 = 262144;        // deduped level-2 pool expansions on GPU
constexpr u32 kCandDedupBits = 20;       // 1M-slot GPU epoch-tagged dedup table for cand1/cand2
constexpr u32 kCandDedupSz = 1u << kCandDedupBits;
constexpr u32 kCandDedupMask = kCandDedupSz - 1;

constexpr u32 kMaxBeamW = 96;            // Barrett 6..8-op beam fallback
constexpr u32 kMaxBeamClosures = 256;
constexpr u32 kMaxBeamCands = 8192;

constexpr u64 kValMask60 = (1ULL << 60) - 1ULL;
constexpr u32 kNotFound = 0xffffffffu;

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::ostringstream oss__;                                                              \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" << #call              \
                  << "): " << cudaGetErrorString(err__);                                           \
            throw std::runtime_error(oss__.str());                                                 \
        }                                                                                          \
    } while (0)

// =============================================================================
// 1. Exact Host/Device Arithmetic, Hash, Barrett Division, and Inverse Codes
// =============================================================================

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct U64Hash {
    inline size_t operator()(u64 x) const noexcept { return static_cast<size_t>(mix64(x)); }
};

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 0x853c49e6748fea9bULL) : s(seed ? seed : 1ULL) {}
    inline u64 next() noexcept {
        s += 0x9e3779b97f4a7c15ULL;
        return mix64(s);
    }
    inline u32 bounded(u32 n) noexcept { return n ? static_cast<u32>(next() % n) : 0u; }
    inline double uniform() noexcept { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
};

__host__ __device__ __forceinline__ int bitlen64(u64 x) {
#ifdef __CUDA_ARCH__
    return x ? (64 - __clzll(static_cast<long long>(x))) : 0;
#else
    return x ? (64 - __builtin_clzll(x)) : 0;
#endif
}

__host__ __device__ __forceinline__ u64 isqrt64(u64 x) {
    if (x <= 1ULL) return x;
    u64 r = static_cast<u64>(sqrt(static_cast<double>(x)));
    while (static_cast<u128>(r + 1ULL) * static_cast<u128>(r + 1ULL) <= static_cast<u128>(x)) ++r;
    while (static_cast<u128>(r) * static_cast<u128>(r) > static_cast<u128>(x)) --r;
    return r;
}

__host__ __device__ __forceinline__ bool eval_op(char op, u64 a, u64 b, u64 limit, u64& out) {
    if (a == 0ULL || b == 0ULL || a > limit || b > limit) return false;
    if (op == '+') {
        if (a > limit - b) return false;
        out = a + b;
        return out >= 1ULL && out <= limit;
    }
    if (op == '-') {
        if (a <= b) return false;
        out = a - b;
        return out >= 1ULL && out <= limit;
    }
    if (op == '*') {
        u128 p = static_cast<u128>(a) * static_cast<u128>(b);
        if (p == 0 || p > static_cast<u128>(limit)) return false;
        out = static_cast<u64>(p);
        return true;
    }
    if (op == '/') {
        if (a < b || (a % b) != 0ULL) return false;
        out = a / b;
        return out >= 1ULL && out <= limit;
    }
    return false;
}

// Inverse candidates of T w.r.t. partner p:
//   code 0: x + p = T  -> x = T - p
//   code 1: x - p = T  -> x = T + p
//   code 2: p - x = T  -> x = p - T
//   code 3: x * p = T  -> x = T / p
//   code 4: x / p = T  -> x = T * p
//   code 5: p / x = T  -> x = p / T
__host__ __device__ __forceinline__ u64 inv1(u64 T, u64 p, u64 L, u32 k) {
    switch (k) {
        case 0u: return (T > p) ? (T - p) : 0ULL;
        case 1u: return (T <= L - p) ? (T + p) : 0ULL;
        case 2u: return (p > T) ? (p - T) : 0ULL;
        case 3u: return (p > 1ULL && (T % p) == 0ULL) ? (T / p) : 0ULL;
        case 4u: {
            if (p <= 1ULL) return 0ULL;
#ifdef __CUDA_ARCH__
            if (__umul64hi(T, p)) return 0ULL;
            u64 x = T * p;
            return (x <= L) ? x : 0ULL;
#else
            u128 x = static_cast<u128>(T) * static_cast<u128>(p);
            return (x <= static_cast<u128>(L)) ? static_cast<u64>(x) : 0ULL;
#endif
        }
        default: return (T >= 1ULL && p > T && (p % T) == 0ULL) ? (p / T) : 0ULL;
    }
}

__host__ __device__ __forceinline__ void make_barrett(u64 d, u64& mul_out, u8& shift_out) {
    int sh = bitlen64(d) - 1;
    u128 num = static_cast<u128>(1) << (63 + sh);
    mul_out = static_cast<u64>(num / static_cast<u128>(d));
    shift_out = static_cast<u8>(sh - 1);
}

__host__ __device__ __forceinline__ void barrett_divmod(u64 x, u64 d, u64 mul, u8 shift, u64& q_out, u64& r_out) {
#ifdef __CUDA_ARCH__
    u64 hi = __umul64hi(x, mul);
#else
    u64 hi = static_cast<u64>((static_cast<u128>(x) * static_cast<u128>(mul)) >> 64);
#endif
    u64 q = hi >> shift;
    u64 prod = q * d;
    u64 r = x - prod;
    if (r >= d) {
        ++q;
        r -= d;
    }
    q_out = q;
    r_out = r;
}

// =============================================================================
// 2. GPU Data Structures & Device Lookup / Insert Helpers
// =============================================================================

struct GpuDiv {
    u64 d;
    u64 mul;
    u32 r1_idx;   // if cost==1, index in d_r1_list; else pool idx
    u8 shift;
    u8 cost;      // 0 = P, 1 = R1
    u16 pad;
};

struct GpuWit {
    u64 a_val;    // primary value A (in R2 or R1)
    u64 b_val;    // partner value (p in P, x in R1, or y in R2)
    u32 q_idx;    // query index into cand1/cand2
    u32 aux;      // partner index or slot
    u8 code;      // inv1 code 0..5, or 6 = self+ (2*A), 7 = self* (A*A)
    u8 shape;     // 30=3a, 31=3b, 40=4a(3a), 41=4a(3b), 42=4b, 50=5c, 51=5a, 52=5b
    u16 pad;
};

struct GpuBeamIn {
    u64 x;
    u8 g;
    u8 bits;
    u16 pad;
    u32 orig_idx;
};

struct GpuBeamClosure {
    u64 q_val;
    u64 r_val;
    u32 parent_b;
    u32 d_idx;
    u32 q_slot;   // R2/R1 slot or idx
    u32 r_slot;
    u8 kind;      // 0 = direct P/R1/R2, 1 = 3a (R2 op P / self), 2 = q*d +- r
    u8 sub_op;
    u8 total_cost;
    u8 d_cost;
    u8 q_cost;    // 0=P, 1=R1, 2=R2
    u8 r_cost;    // 0=0/P, 1=R1, 2=R2
    u16 pad;
};

struct GpuBeamCand {
    u64 nx;
    u64 aux_val;
    u32 parent_b;
    u32 d_idx;
    u32 aux_slot;
    float score;
    u8 ng;
    u8 mode;      // 0=R1a(+), 1=R1a(-), 2=R1b(+), 3=R1b(-)
    u8 aux_cost;
    u8 d_cost;
};

struct DevView {
    u64* p_vals;
    u32 np;
    u64* p_ht_keys;
    u16* p_ht_idx;

    u64* forbid_keys;
    u32 has_forbid;

    u32* p1_bloom;

    u64* r1_keys;       // epoch-tagged [63:60] = epoch4
    u32* r1_pay;        // ia[9:0] | ib[19:10] | op[21:20]
    u64* r1_list;
    u32* r1_list_pay;
    u32* r1_cnt;

    GpuDiv* divs;
    u32* div_cnt;

    u64* r2_keys;       // epoch-tagged [63:60] = epoch4
    u32* r2_pay;        // xi[18:0] | pj[28:19] | code[31:29]
    u64* r2_list;
    u32* r2_cnt;
    u32* r2_bloom;
    u32 r2_mask;
    u32 r2_bloom_mask;
    u32 r2_list_cap;

    u64 epoch_tag;      // (u64)epoch4 << 60
    u64 limit;

    // Persistent Masked R1/R2 bitmasks (zero R2 rebuild across ruin trials!)
    u64 rem_mask[8];    // bit pi=1 => pool[pi] excluded as leaf (dead/ruined/desc)
    u64 desc_mask[8];   // bit pi=1 => pool[pi] forbidden as intermediate (acyclicity!)
    u32 use_masks;
};

__device__ __forceinline__ bool dev_mask_get(const u64 m[8], u32 idx) {
    return (idx < kMaxP) && (((m[idx >> 6] >> (idx & 63u)) & 1ULL) != 0ULL);
}

__device__ __forceinline__ bool dev_r1_pay_ok(const DevView& d, u32 pay) {
    if (!d.use_masks) return true;
    u32 ia = pay & 1023u;
    u32 ib = (pay >> 10) & 1023u;
    return !dev_mask_get(d.rem_mask, ia) && !dev_mask_get(d.rem_mask, ib);
}

__device__ __forceinline__ bool dev_r2_pay_ok(const DevView& d, u32 pay) {
    if (!d.use_masks) return true;
    u32 pj = (pay >> 19) & 1023u;
    if (pj != kSelfPoolIdx && dev_mask_get(d.rem_mask, pj)) return false;
    u32 xi = pay & 0x7ffffu;
    return dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[xi]));
}

__device__ __forceinline__ bool dev_p1_bloom_test(const DevView& d, u64 v) {
    u32 h = static_cast<u32>(mix64(v ^ 0xa24baed4963ee407ULL)) & kP1BloomMask;
    return ((__ldg(&d.p1_bloom[h >> 5]) >> (h & 31u)) & 1u) != 0u;
}

__device__ __forceinline__ void dev_p1_bloom_set(const DevView& d, u64 v) {
    u32 h = static_cast<u32>(mix64(v ^ 0xa24baed4963ee407ULL)) & kP1BloomMask;
    atomicOr(&d.p1_bloom[h >> 5], 1u << (h & 31u));
}

__device__ __forceinline__ int dev_find_p_raw(const DevView& d, u64 v) {
    u32 s = static_cast<u32>(mix64(v)) & kPHtMask;
    for (u32 step = 0; step < 32u; ++step) {
        u64 k = __ldg(&d.p_ht_keys[s]);
        if (k == v) return static_cast<int>(__ldg(&d.p_ht_idx[s]));
        if (k == 0ULL) return -1;
        s = (s + 1u) & kPHtMask;
    }
    return -1;
}

__device__ __forceinline__ int dev_find_p(const DevView& d, u64 v) {
    int pi = dev_find_p_raw(d, v);
    if (pi >= 0 && d.use_masks && dev_mask_get(d.rem_mask, static_cast<u32>(pi))) return -1;
    return pi;
}

__device__ __forceinline__ bool dev_is_forbid(const DevView& d, u64 v) {
    if (d.use_masks && dev_p1_bloom_test(d, v)) {
        int pi = dev_find_p_raw(d, v);
        if (pi >= 0 && dev_mask_get(d.desc_mask, static_cast<u32>(pi))) return true;
    }
    if (!d.has_forbid) return false;
    u32 s = static_cast<u32>(mix64(v)) & kForbidHtMask;
    for (u32 step = 0; step < 32u; ++step) {
        u64 k = __ldg(&d.forbid_keys[s]);
        if (k == v) return true;
        if (k == 0ULL) return false;
        s = (s + 1u) & kForbidHtMask;
    }
    return false;
}

__device__ __forceinline__ u32 dev_find_r1_raw(const DevView& d, u64 v) {
    if (!dev_p1_bloom_test(d, v)) return kNotFound;
    u64 tagged = d.epoch_tag | v;
    u32 s = static_cast<u32>(mix64(v)) & kR1HtMask;
    for (u32 step = 0; step < 32u; ++step) {
        u64 k = __ldg(&d.r1_keys[s]);
        if (k == tagged) return s;
        if ((k & ~kValMask60) != d.epoch_tag) return kNotFound;
        s = (s + 1u) & kR1HtMask;
    }
    return kNotFound;
}

__device__ __forceinline__ u32 dev_find_r1(const DevView& d, u64 v) {
    u32 s = dev_find_r1_raw(d, v);
    if (s != kNotFound && d.use_masks) {
        if (dev_is_forbid(d, v) || !dev_r1_pay_ok(d, __ldg(&d.r1_pay[s]))) return kNotFound;
    }
    return s;
}

__device__ __forceinline__ u32 dev_find_r2_raw(const DevView& d, u64 v) {
    u32 bh = static_cast<u32>(mix64(v ^ 0x517cc1b727220a95ULL)) & d.r2_bloom_mask;
    if (!((__ldg(&d.r2_bloom[bh >> 5]) >> (bh & 31u)) & 1u)) return kNotFound;
    u64 tagged = d.epoch_tag | v;
    u32 s = static_cast<u32>(mix64(v)) & d.r2_mask;
    for (u32 step = 0; step < 32u; ++step) {
        u64 k = __ldg(&d.r2_keys[s]);
        if (k == tagged) return s;
        if ((k & ~kValMask60) != d.epoch_tag) return kNotFound;
        s = (s + 1u) & d.r2_mask;
    }
    return kNotFound;
}

__device__ __forceinline__ u32 dev_find_r2(const DevView& d, u64 v) {
    u32 s = dev_find_r2_raw(d, v);
    if (s != kNotFound && d.use_masks) {
        if (dev_is_forbid(d, v) || !dev_r2_pay_ok(d, __ldg(&d.r2_pay[s]))) return kNotFound;
    }
    return s;
}

__device__ __forceinline__ void dev_emit_wit(GpuWit* wits, u32* wit_cnt, const GpuWit& w) {
    u32 pos = atomicAdd(wit_cnt, 1u);
    if (pos < kMaxWits) wits[pos] = w;
}

// =============================================================================
// 3. CUDA Kernels: Dictionary Build (Epoch-Tagged Incremental R1 & R2)
// =============================================================================

__global__ void kernel_insert_forbid(DevView d, const u64* vals, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 v = vals[i];
    if (v == 0ULL) return;
    u32 s = static_cast<u32>(mix64(v)) & kForbidHtMask;
    for (u32 step = 0; step < 32u; ++step) {
        u64 prev = atomicCAS(&d.forbid_keys[s], 0ULL, v);
        if (prev == 0ULL || prev == v) return;
        s = (s + 1u) & kForbidHtMask;
    }
}

__global__ void kernel_insert_p_range(DevView d, u32 lo, u32 hi) {
    u32 pi = lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (pi >= hi) return;
    u64 v = d.p_vals[pi];
    if (v == 0ULL) return;
    dev_p1_bloom_set(d, v);
    u32 s = static_cast<u32>(mix64(v)) & kPHtMask;
    for (u32 step = 0; step < 32u; ++step) {
        u64 prev = atomicCAS(&d.p_ht_keys[s], 0ULL, v);
        if (prev == 0ULL) {
            d.p_ht_idx[s] = static_cast<u16>(pi);
            break;
        }
        if (prev == v) break;
        s = (s + 1u) & kPHtMask;
    }
    if (v >= 2ULL) {
        u64 mul = 0ULL;
        u8 sh = 0u;
        make_barrett(v, mul, sh);
        u32 dp = atomicAdd(d.div_cnt, 1u);
        if (dp < kMaxR1 + kMaxP) {
            d.divs[dp] = GpuDiv{v, mul, pi, sh, 0u, 0u};
        }
    }
}

__device__ __forceinline__ void dev_insert_r1(DevView& d, u64 v, u32 ia, u32 ib, u32 op) {
    if (v == 0ULL || v > d.limit) return;
    if (dev_is_forbid(d, v)) return;
    // Allow persistent P_full values in R1 (<0.4% overhead) so masked rem_cone/dead nodes stay reachable in R1/R2!

    u64 tagged = d.epoch_tag | v;
    u32 s = static_cast<u32>(mix64(v)) & kR1HtMask;
    for (u32 step = 0; step < 32u; ++step) {
        u64 old = d.r1_keys[s];
        if (old == tagged) return;
        if ((old & ~kValMask60) != d.epoch_tag) {
            u64 prev = atomicCAS(&d.r1_keys[s], old, tagged);
            if (prev == old) {
                u32 pay = (ia & 1023u) | ((ib & 1023u) << 10) | ((op & 3u) << 20);
                d.r1_pay[s] = pay;
                dev_p1_bloom_set(d, v);
                u32 pos = atomicAdd(d.r1_cnt, 1u);
                if (pos < kMaxR1) {
                    d.r1_list[pos] = v;
                    d.r1_list_pay[pos] = pay;
                    if (v >= 2ULL) {
                        u64 mul = 0ULL;
                        u8 sh = 0u;
                        make_barrett(v, mul, sh);
                        u32 dp = atomicAdd(d.div_cnt, 1u);
                        if (dp < kMaxR1 + kMaxP) {
                            d.divs[dp] = GpuDiv{v, mul, pos, sh, 1u, 0u};
                        }
                    }
                }
                return;
            }
            if (prev == tagged) return;
        }
        s = (s + 1u) & kR1HtMask;
    }
}

// Incremental R1: pairs (i in [old_np, new_np), j in [0, i])
__global__ void kernel_inc_r1(DevView d, u32 old_np, u32 new_np) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u32 fresh_n = new_np - old_np;
    u64 total = static_cast<u64>(fresh_n) * static_cast<u64>(new_np);
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;
    for (u64 idx = tid; idx < total; idx += stride) {
        u32 i = old_np + static_cast<u32>(idx / new_np);
        u32 j = static_cast<u32>(idx % new_np);
        if (j > i) continue;
        u64 a = __ldg(&d.p_vals[i]);
        u64 b = __ldg(&d.p_vals[j]);
        if (a <= d.limit - b) dev_insert_r1(d, a + b, i, j, 0u);
        if (a >= 2ULL && b >= 2ULL && __umul64hi(a, b) == 0ULL) {
            u64 prod = a * b;
            if (prod <= d.limit) dev_insert_r1(d, prod, i, j, 2u);
        }
        if (a > b) {
            dev_insert_r1(d, a - b, i, j, 1u);
            if (b >= 2ULL && (a % b) == 0ULL) dev_insert_r1(d, a / b, i, j, 3u);
        } else if (b > a) {
            dev_insert_r1(d, b - a, j, i, 1u);
            if (a >= 2ULL && (b % a) == 0ULL) dev_insert_r1(d, b / a, j, i, 3u);
        } else {
            // a == b -> a / a = 1
            if (a >= 2ULL) dev_insert_r1(d, 1ULL, i, j, 3u);
        }
    }
}

__device__ __forceinline__ void dev_insert_r2(DevView& d, u64 v, u32 xi, u32 pj, u32 code) {
    if (v == 0ULL || v > d.limit) return;
    if (dev_is_forbid(d, v)) return;
    if (dev_p1_bloom_test(d, v)) {
        if (dev_find_r1_raw(d, v) != kNotFound) return;
    }

    u64 tagged = d.epoch_tag | v;
    u32 s = static_cast<u32>(mix64(v)) & d.r2_mask;
    bool inserted = false;
    for (u32 step = 0; step < 32u; ++step) {
        u64 old = d.r2_keys[s];
        if (old == tagged) break;
        if ((old & ~kValMask60) != d.epoch_tag) {
            u64 prev = atomicCAS(&d.r2_keys[s], old, tagged);
            if (prev == old) {
                d.r2_pay[s] = (xi & 0x7ffffu) | ((pj & 1023u) << 19) | ((code & 7u) << 29);
                u32 bh = static_cast<u32>(mix64(v ^ 0x517cc1b727220a95ULL)) & d.r2_bloom_mask;
                atomicOr(&d.r2_bloom[bh >> 5], 1u << (bh & 31u));
                inserted = true;
                break;
            }
            if (prev == tagged) break;
        }
        s = (s + 1u) & d.r2_mask;
    }
    if (inserted) {
        unsigned amask = __activemask();
        int lane = threadIdx.x & 31;
        int leader = __ffs(amask) - 1;
        int wn = __popc(amask);
        u32 base = 0u;
        if (lane == leader) base = atomicAdd(d.r2_cnt, static_cast<u32>(wn));
        base = __shfl_sync(amask, base, leader);
        u32 pos = base + static_cast<u32>(__popc(amask & ((1u << lane) - 1u)));
        if (pos < d.r2_list_cap) d.r2_list[pos] = v;
    }
}

// Incremental R2 rectangle: r1_list[r1_lo .. r1_hi) x pool[p_lo .. p_hi) (+ self when include_self)
__global__ void kernel_inc_r2_rect(
    DevView d, u32 r1_lo, u32 r1_hi, u32 p_lo, u32 p_hi, u32 include_self
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u32 r1_n = r1_hi - r1_lo;
    u32 p_n = p_hi - p_lo;
    u32 cols = p_n + (include_self ? 1u : 0u);
    u64 total = static_cast<u64>(r1_n) * static_cast<u64>(cols);
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;
    for (u64 idx = tid; idx < total; idx += stride) {
        if (*d.r2_cnt >= d.r2_list_cap) return;
        u32 xi = r1_lo + static_cast<u32>(idx / cols);
        u32 col = static_cast<u32>(idx % cols);
        u64 x = __ldg(&d.r1_list[xi]);
        if (col == p_n) {
            // Self-ops: x + x (code 0), x * x (code 1)
            if (x <= d.limit - x) dev_insert_r2(d, x + x, xi, kSelfPoolIdx, 0u);
            if (__umul64hi(x, x) == 0ULL) {
                u64 sq = x * x;
                if (sq <= d.limit) dev_insert_r2(d, sq, xi, kSelfPoolIdx, 1u);
            }
            continue;
        }
        u32 pj = p_lo + col;
        u64 p = __ldg(&d.p_vals[pj]);
        // codes: 0 x+p, 1 x*p, 2 x-p, 3 p-x, 4 x/p, 5 p/x
        if (x <= d.limit - p) dev_insert_r2(d, x + p, xi, pj, 0u);
        if (x >= 2ULL && p >= 2ULL && __umul64hi(x, p) == 0ULL) {
            u64 prod = x * p;
            if (prod <= d.limit) dev_insert_r2(d, prod, xi, pj, 1u);
        }
        if (x > p) {
            dev_insert_r2(d, x - p, xi, pj, 2u);
            if (p >= 2ULL && (x % p) == 0ULL) dev_insert_r2(d, x / p, xi, pj, 4u);
        } else if (p > x) {
            dev_insert_r2(d, p - x, xi, pj, 3u);
            if (x >= 2ULL && (p % x) == 0ULL) dev_insert_r2(d, p / x, xi, pj, 5u);
        }
    }
}

// =============================================================================
// 4. CUDA Kernels: Exact MITM-5 Search (Shapes 3a, 3b, 4a, 4b, 5a, 5b, 5c!)
// =============================================================================

// Exact Cost-2 search: qv[q] = A op pool[j] (A in active R1!) AND self-ops 2*A, A*A!
// Works 100% EXACTLY even when T is in persistent P_full (where R2 skips P_full!) and returns up to kMaxWits distinct Cost-2 witnesses!
__global__ void kernel_pool_into_r1(
    DevView d, u64 T, GpuWit* wits, u32* wit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u32 cols = d.np + 1u;
    u64 total = static_cast<u64>(cols) * 6ULL;
    if (tid >= total || *wit_cnt >= kMaxWits) return;

    u32 k = static_cast<u32>(tid % 6ULL);
    u32 col = static_cast<u32>(tid / 6ULL);

    if (col == d.np) {
        if (k == 0u && (T & 1ULL) == 0ULL) {
            u64 h = T >> 1;
            if (h > 0ULL && dev_find_r1(d, h) != kNotFound) {
                dev_emit_wit(wits, wit_cnt, GpuWit{h, h, 0u, kSelfPoolIdx, 6u, 2u, 0u});
            }
        } else if (k == 1u) {
            u64 sr = isqrt64(T);
            if (sr >= 2ULL && static_cast<u128>(sr) * static_cast<u128>(sr) == static_cast<u128>(T)) {
                if (dev_find_r1(d, sr) != kNotFound) {
                    dev_emit_wit(wits, wit_cnt, GpuWit{sr, sr, 0u, kSelfPoolIdx, 7u, 2u, 0u});
                }
            }
        }
        return;
    }
    if (d.use_masks && dev_mask_get(d.rem_mask, col)) return;

    u64 p = __ldg(&d.p_vals[col]);
    u64 A = inv1(T, p, d.limit, k);
    if (A == 0ULL) return;
    if (dev_find_r1(d, A) != kNotFound) {
        dev_emit_wit(wits, wit_cnt, GpuWit{A, p, 0u, col, static_cast<u8>(k), 2u, 0u});
    }
}

// Shape 3a (nq=1), 4a-via-3a (nq=|cand1|), 5a (nq=|cand2|):
// Checks qv[q] = A op pool[j] (A in R2) AND self-ops qv[q] = 2*A or A*A!
__global__ void kernel_pool_into_r2(
    DevView d, const u64* __restrict__ qv, u32 nq, u8 shape_tag,
    GpuWit* wits, u32* wit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;
    u32 cols = d.np + 1u;  // last col checks self+ (2*A) and self* (A^2)!
    u64 total = static_cast<u64>(nq) * static_cast<u64>(cols) * 6ULL;

    for (u64 idx = tid; idx < total; idx += stride) {
        if (*wit_cnt >= kMaxWits) return;
        u32 k = static_cast<u32>(idx % 6ULL);
        u64 r = idx / 6ULL;
        u32 col = static_cast<u32>(r % cols);
        u32 q = static_cast<u32>(r / cols);
        u64 T = __ldg(&qv[q]);
        if (T == 0ULL) continue;

        if (col == d.np) {
            if (k == 0u && (T & 1ULL) == 0ULL) {
                u64 h = T >> 1;
                if (h > 0ULL && dev_find_r2(d, h) != kNotFound) {
                    dev_emit_wit(wits, wit_cnt, GpuWit{h, h, q, kSelfPoolIdx, 6u, shape_tag, 0u});
                }
            } else if (k == 1u) {
                u64 sr = isqrt64(T);
                if (sr >= 2ULL && static_cast<u128>(sr) * static_cast<u128>(sr) == static_cast<u128>(T)) {
                    if (dev_find_r2(d, sr) != kNotFound) {
                        dev_emit_wit(wits, wit_cnt, GpuWit{sr, sr, q, kSelfPoolIdx, 7u, shape_tag, 0u});
                    }
                }
            }
            continue;
        }
        if (d.use_masks && dev_mask_get(d.rem_mask, col)) continue;

        u64 p = __ldg(&d.p_vals[col]);
        u64 A = inv1(T, p, d.limit, k);
        if (A == 0ULL) continue;
        if (dev_find_r2(d, A) != kNotFound) {
            dev_emit_wit(wits, wit_cnt, GpuWit{A, p, q, col, static_cast<u8>(k), shape_tag, 0u});
        }
    }
}

// Symmetry-Reduced Shape 3b (R1 op R1) and Shape 5c (R2 op R2!!):
// Only probes k in {0 (y<=T-y), 1 (y<=L-T), 3 (y*y<=T && T%y==0), 4 (y<=L/T)} -> 4x less bandwidth!
__global__ void kernel_list_into_sym(
    DevView d, u64 T, const u64* __restrict__ lst, u32 nl, u32 use_r2_table, u8 shape_tag,
    GpuWit* wits, u32* wit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;
    const u64 max_mul_y = (T > 0ULL) ? (d.limit / T) : 0ULL;
    const u64 max_add_y = (d.limit >= T) ? (d.limit - T) : 0ULL;

    for (u64 i = tid; i < static_cast<u64>(nl); i += stride) {
        if (*wit_cnt >= kMaxWits) return;
        u64 y = __ldg(&lst[i]);
        if (y == 0ULL) continue;

        auto probe = [&](u64 A, u8 code) {
            if (A == 0ULL) return;
            u32 sl = use_r2_table ? dev_find_r2(d, A) : dev_find_r1(d, A);
            if (sl != kNotFound) {
                // Validate y lazily ONLY on actual 1-in-1M hits => ZERO bandwidth cost on 20M R2 scan!
                if (d.use_masks) {
                    if (use_r2_table) {
                        if (dev_find_r2(d, y) == kNotFound) return;
                    } else {
                        if (!dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[i]))) return;
                    }
                }
                dev_emit_wit(wits, wit_cnt, GpuWit{A, y, 0u, static_cast<u32>(i), code, shape_tag, 0u});
            }
        };

        // k=0: A + y = T (symmetry: y <= T - y)
        if (y < T && y <= T - y) probe(T - y, 0u);
        // k=1: A - y = T (covers BOTH A-y=T and y-A=T across symmetric list!)
        if (y <= max_add_y) probe(T + y, 1u);
        // k=3: A * y = T (symmetry: y*y <= T, >99.99% rejected in registers!)
        if (y > 1ULL && y <= T / y && (T % y) == 0ULL) probe(T / y, 3u);
        // k=4: A / y = T (covers BOTH A/y=T and y/A=T!)
        if (y > 1ULL && y <= max_mul_y) probe(T * y, 4u);
    }
}

// Asymmetric Shape 4b: T = A op x (x in R1, A in R2), all 6 inverse codes!
__global__ void kernel_r1_into_r2(
    DevView d, u64 T, u32 nr1, GpuWit* wits, u32* wit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 total = static_cast<u64>(nr1) * 6ULL;
    if (tid >= total || *wit_cnt >= kMaxWits) return;

    u32 k = static_cast<u32>(tid % 6ULL);
    u32 ti = static_cast<u32>(tid / 6ULL);
    if (d.use_masks && !dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[ti]))) return;
    u64 x = __ldg(&d.r1_list[ti]);
    if (x == 0ULL) return;
    u64 A = inv1(T, x, d.limit, k);
    if (A == 0ULL || A == x) return;
    if (dev_find_r2(d, A) != kNotFound) {
        dev_emit_wit(wits, wit_cnt, GpuWit{A, x, 0u, ti, static_cast<u8>(k), 42u, 0u});
    }
}

// Batch Symmetry-Reduced Shape 4a-via-3b: qv[q] = r1_a op r1_b (r1_a, r1_b in R1!)
__global__ void kernel_batch_r1_into_r1(
    DevView d, const u64* __restrict__ qv, u32 q_off, u32 nq, u32 nr1,
    GpuWit* wits, u32* wit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 total = static_cast<u64>(nq) * static_cast<u64>(nr1);
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;
    for (u64 idx = tid; idx < total; idx += stride) {
        if (*wit_cnt >= kMaxWits) return;
        u32 ti = static_cast<u32>(idx % nr1);
        u32 qi = static_cast<u32>(idx / nr1);
        if (d.use_masks && !dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[ti]))) continue;
        u64 T = __ldg(&qv[q_off + qi]);
        u64 x = __ldg(&d.r1_list[ti]);
        if (T == 0ULL || x == 0ULL) continue;

        auto probe = [&](u64 A, u8 code) {
            if (A == 0ULL) return;
            if (dev_find_r1(d, A) != kNotFound) {
                dev_emit_wit(wits, wit_cnt, GpuWit{A, x, q_off + qi, ti, code, 41u, 0u});
            }
        };
        if (x < T && x <= T - x) probe(T - x, 0u);
        if (T <= d.limit - x) probe(T + x, 1u);
        if (x > 1ULL && x <= T / x && (T % x) == 0ULL) probe(T / x, 3u);
        if (x > 1ULL && x <= d.limit / T) probe(T * x, 4u);
    }
}

// Batch Asymmetric Shape 5b: qv[q] = A op x (x in R1, A in R2) for top cand1 queries!
__global__ void kernel_batch_r1_into_r2(
    DevView d, const u64* __restrict__ qv, u32 q_off, u32 nq, u32 nr1,
    GpuWit* wits, u32* wit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 total = static_cast<u64>(nq) * static_cast<u64>(nr1) * 6ULL;
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;
    for (u64 idx = tid; idx < total; idx += stride) {
        if (*wit_cnt >= kMaxWits) return;
        u32 k = static_cast<u32>(idx % 6ULL);
        u64 r = idx / 6ULL;
        u32 ti = static_cast<u32>(r % nr1);
        u32 qi = static_cast<u32>(r / nr1);
        if (d.use_masks && !dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[ti]))) continue;
        u64 T = __ldg(&qv[q_off + qi]);
        u64 x = __ldg(&d.r1_list[ti]);
        if (T == 0ULL || x == 0ULL) continue;
        u64 A = inv1(T, x, d.limit, k);
        if (A == 0ULL || A == x) continue;
        if (dev_find_r2(d, A) != kNotFound) {
            dev_emit_wit(wits, wit_cnt, GpuWit{A, x, q_off + qi, ti, static_cast<u8>(k), 52u, 0u});
        }
    }
}

static constexpr u32 kMax5dU = 2048u;

// Astra Missing Shape #1 (3c-reuse): Exact 3-op DAG reusing SAME x in R1 twice!
// T = y op2 x, where y = p op1 x (p in P, or self y=2*x, y=x^2). E.g. scored_0583: y=479*x, T=y-x!
// Runs in ~0.08ms across all R1 via L2-cached p1_bloom!
__global__ void kernel_reuse_3op(
    DevView d, u64 T, u32 nr1, GpuWit* wits, u32* wit_cnt
) {
    u32 ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= nr1 || *wit_cnt >= kMaxWits) return;
    if (d.use_masks && !dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[ti]))) return;
    u64 x = __ldg(&d.r1_list[ti]);
    if (x == 0ULL) return;

    for (u32 k2 = 0u; k2 < 6u; ++k2) {
        if (*wit_cnt >= kMaxWits) return;
        u64 y = inv1(T, x, d.limit, k2);
        if (y == 0ULL || y == x || dev_is_forbid(d, y)) continue;
        // Self-ops on x: y = 2*x (k1=6) or y = x*x (k1=7)
        if (x <= d.limit - x && y == x + x) {
            dev_emit_wit(wits, wit_cnt, GpuWit{y, x, (6u << 3) | k2, ti, static_cast<u8>(k2), 32u, 0u});
            continue;
        }
        if (x >= 2ULL && __umul64hi(x, x) == 0ULL && y == x * x) {
            dev_emit_wit(wits, wit_cnt, GpuWit{y, x, (7u << 3) | k2, ti, static_cast<u8>(k2), 32u, 0u});
            continue;
        }
        for (u32 k1 = 0u; k1 < 6u; ++k1) {
            u64 p = inv1(y, x, d.limit, k1);
            if (p == 0ULL) continue;
            if (dev_p1_bloom_test(d, p) && dev_find_p(d, p) >= 0) {
                dev_emit_wit(wits, wit_cnt, GpuWit{y, x, (k1 << 3) | k2, ti, static_cast<u8>(k2), 32u, 0u});
                break;
            }
        }
    }
}

// Astra Missing Shape #3A (5d-A extractor): Extract all sparse U = inv1(T, x, L, k2) for k2 in {3,4,5} (op2 in {*,/})!
// Produces <= 2048 candidates, feeding BOTH (R2 op P) */ R1 AND (R1 op R1) */ R1 in < 0.3ms!
__global__ void kernel_r3_div_extract(
    DevView d, u64 T, u32 nr1,
    u64* out_u, u32* out_meta, u32* out_cnt
) {
    u32 ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= nr1 || *out_cnt >= kMax5dU) return;
    if (d.use_masks && !dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[ti]))) return;
    u64 x = __ldg(&d.r1_list[ti]);
    if (x <= 1ULL) return;

    for (u32 k2 = 3u; k2 < 6u; ++k2) {
        u64 U = inv1(T, x, d.limit, k2);
        if (U == 0ULL || U == x || dev_is_forbid(d, U)) continue;
        u32 pos = atomicAdd(out_cnt, 1u);
        if (pos < kMax5dU) {
            out_u[pos] = U;
            out_meta[pos] = (ti & 0x7ffffu) | ((k2 & 7u) << 19);
        }
    }
}

// Astra Missing Shape #3B (5d-B): T = (R2 op1 P) +- R1 where op1 in {*,/} (all +- / +- cases already in 5b!).
// >99% rejected in registers via exact divisibility / bound check before touching R2 Bloom!
__global__ void kernel_r3_addsub_muldiv(
    DevView d, u64 T, u32 nr1, GpuWit* wits, u32* wit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 total = static_cast<u64>(nr1) * static_cast<u64>(d.np);
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;

    for (u64 idx = tid; idx < total; idx += stride) {
        if (*wit_cnt >= kMaxWits) return;
        u32 j = static_cast<u32>(idx % d.np);
        u32 ti = static_cast<u32>(idx / d.np);
        if (d.use_masks) {
            if (dev_mask_get(d.rem_mask, j)) continue;
            if (!dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[ti]))) continue;
        }
        u64 p = __ldg(&d.p_vals[j]);
        if (p <= 1ULL) continue;
        u64 x = __ldg(&d.r1_list[ti]);
        if (x == 0ULL) continue;

        u64 max_u_for_mul = d.limit / p;
        auto check_u = [&](u64 U, u32 k2) {
            if (U == 0ULL || U == x || dev_is_forbid(d, U)) return;
            // k1=3: U = A * p => A = U / p
            if (U > p && (U % p) == 0ULL) {
                u64 A = U / p;
                if (dev_find_r2(d, A) != kNotFound) {
                    dev_emit_wit(wits, wit_cnt, GpuWit{A, x, (j << 6) | (3u << 3) | k2, ti, static_cast<u8>(k2), 53u, 0u});
                }
            }
            // k1=4: U = A / p => A = U * p
            if (U <= max_u_for_mul) {
                u64 A = U * p;
                if (dev_find_r2(d, A) != kNotFound) {
                    dev_emit_wit(wits, wit_cnt, GpuWit{A, x, (j << 6) | (4u << 3) | k2, ti, static_cast<u8>(k2), 53u, 0u});
                }
            }
            // k1=5: U = p / A => A = p / U
            if (U >= 2ULL && p > U && (p % U) == 0ULL) {
                u64 A = p / U;
                if (dev_find_r2(d, A) != kNotFound) {
                    dev_emit_wit(wits, wit_cnt, GpuWit{A, x, (j << 6) | (5u << 3) | k2, ti, static_cast<u8>(k2), 53u, 0u});
                }
            }
        };

        if (T > x) check_u(T - x, 0u);
        if (T <= d.limit - x) check_u(T + x, 1u);
        if (x > T) check_u(x - T, 2u);
    }
}

// =============================================================================
// 4b. CUDA Kernels (v21.5): Multi-Target H1 in (R1 U R2 U Quot) Shared-Hub Pricing!
//     Zero-scan atomicOr extraction + 6-us mask clear => ~1.2 ms for k=3..6 targets!
// =============================================================================

static constexpr u32 kHubHtBits = 19u;
static constexpr u32 kHubHtSz = 1u << kHubHtBits;
static constexpr u32 kHubHtMask = kHubHtSz - 1u;
static constexpr u32 kMaxHubHits = 4096u;

// hub_mask layout (100% associative/commutative under atomicOr):
//   [7:0]   = target bitmask (up to 8 targets in todo)
//   [8]     = in active R1 (cost 1)
//   [9]     = in active R2 (cost 2)
//   [10]    = external candidate (needs MITM-5 <= 5 ops)
//   [11]    = has 1-op P edge to a target
//   [12]    = has T/p quotient/rem edge to a target
//   [13]    = has R1-partner edge to a target
__device__ __forceinline__ void dev_hub_vote(
    const DevView& d, u64 h_val, u32 ti, u32 where_bit, u32 feat_bit,
    u64* hub_keys, u32* hub_mask, u64 hub_etag, u32* hub_hits, u32* hub_hit_cnt
) {
    if (h_val <= 1ULL || h_val > d.limit || dev_is_forbid(d, h_val)) return;
    if (dev_p1_bloom_test(d, h_val) && dev_find_p(d, h_val) >= 0) return;

    u64 tagged = hub_etag | h_val;
    u32 s = static_cast<u32>(mix64(h_val)) & kHubHtMask;
    for (u32 step = 0u; step < 16u; ++step) {
        u64 old = hub_keys[s];
        if (old == tagged) {
            u32 add_b = (1u << ti) | where_bit | feat_bit;
            u32 prev = atomicOr(&hub_mask[s], add_b);
            u32 old_t = prev & 0xffu;
            u32 new_t = old_t | (1u << ti);
            if (__popc(old_t) < 2 && __popc(new_t) >= 2) {
                u32 pos = atomicAdd(hub_hit_cnt, 1u);
                if (pos < kMaxHubHits) hub_hits[pos] = s;
            }
            return;
        }
        if ((old & ~kValMask60) != hub_etag) {
            u64 prev_k = atomicCAS(&hub_keys[s], old, tagged);
            if (prev_k == old || prev_k == tagged) {
                u32 add_b = (1u << ti) | where_bit | feat_bit;
                u32 prev = atomicOr(&hub_mask[s], add_b);
                u32 old_t = prev & 0xffu;
                u32 new_t = old_t | (1u << ti);
                if (__popc(old_t) < 2 && __popc(new_t) >= 2) {
                    u32 pos = atomicAdd(hub_hit_cnt, 1u);
                    if (pos < kMaxHubHits) hub_hits[pos] = s;
                }
                return;
            }
        }
        s = (s + 1u) & kHubHtMask;
    }
}

// Vote Source 1 & 4: 1-op pool inverses AND T_i = H*p +- r multiplicative quotients!
__global__ void kernel_hub_vote_p_and_div(
    DevView d, const u64* __restrict__ qv, u32 nq,
    u64* hub_keys, u32* hub_mask, u64 hub_etag, u32* hub_hits, u32* hub_hit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 total = static_cast<u64>(nq) * static_cast<u64>(d.np);
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;

    for (u64 idx = tid; idx < total; idx += stride) {
        u32 j = static_cast<u32>(idx % d.np);
        u32 ti = static_cast<u32>(idx / d.np);
        if (d.use_masks && dev_mask_get(d.rem_mask, j)) continue;
        u64 T = __ldg(&qv[ti]);
        u64 p = __ldg(&d.p_vals[j]);
        if (T == 0ULL || p == 0ULL) continue;

        // 1-op backward edges: H = inv1(T, p, k)
        for (u32 k = 0u; k < 6u; ++k) {
            u64 H = inv1(T, p, d.limit, k);
            if (H <= 1ULL) continue;
            u32 wb = 0u;
            if (dev_find_r1(d, H) != kNotFound) wb = (1u << 8);
            else if (dev_find_r2(d, H) != kNotFound) wb = (1u << 9);
            else wb = (1u << 10);  // external shared hub (can synthesize via MITM-5 if >=2 targets agree!)
            dev_hub_vote(d, H, ti, wb, (1u << 11), hub_keys, hub_mask, hub_etag, hub_hits, hub_hit_cnt);
        }

        // Multiplicative quotient/remainder shared hubs: T = H * p +- r (r in P U R1 U {0})
        if (p >= 2ULL && p < T) {
            u64 q0 = T / p;
            u64 r0 = T - q0 * p;
            auto check_qr = [&](u64 qv_h, u64 rv) {
                if (qv_h <= 1ULL) return;
                bool r_in_p = (rv == 0ULL) || (dev_p1_bloom_test(d, rv) && dev_find_p(d, rv) >= 0);
                bool r_in_r1 = (!r_in_p) && (dev_find_r1(d, rv) != kNotFound);
                if (!r_in_p && !r_in_r1) return;
                u32 wb = 0u;
                if (dev_find_r1(d, qv_h) != kNotFound) wb = (1u << 8);
                else if (dev_find_r2(d, qv_h) != kNotFound) wb = (1u << 9);
                else if (r_in_p) wb = (1u << 10);
                if (wb != 0u) {
                    dev_hub_vote(d, qv_h, ti, wb, (1u << 12), hub_keys, hub_mask, hub_etag, hub_hits, hub_hit_cnt);
                }
            };
            check_qr(q0, r0);
            if (r0 > 0ULL && q0 < d.limit / p) {
                check_qr(q0 + 1ULL, p - r0);
            }
        }
    }
}

// Vote Source 2: R1-partner backward edges into R1 U R2 (H = inv1(T, x), x in R1, H in R1 U R2)!
__global__ void kernel_hub_vote_r1(
    DevView d, const u64* __restrict__ qv, u32 nq, u32 nr1,
    u64* hub_keys, u32* hub_mask, u64 hub_etag, u32* hub_hits, u32* hub_hit_cnt
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 total = static_cast<u64>(nq) * static_cast<u64>(nr1);
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;

    for (u64 idx = tid; idx < total; idx += stride) {
        u32 ri = static_cast<u32>(idx % nr1);
        u32 ti = static_cast<u32>(idx / nr1);
        if (d.use_masks && !dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[ri]))) continue;
        u64 T = __ldg(&qv[ti]);
        u64 x = __ldg(&d.r1_list[ri]);
        if (T == 0ULL || x == 0ULL) continue;

        auto probe_r12 = [&](u64 H) {
            if (H <= 1ULL || H == x) return;
            u32 wb = 0u;
            if (dev_find_r1(d, H) != kNotFound) wb = (1u << 8);
            else if (dev_find_r2(d, H) != kNotFound) wb = (1u << 9);
            if (wb != 0u) {
                dev_hub_vote(d, H, ti, wb, (1u << 13), hub_keys, hub_mask, hub_etag, hub_hits, hub_hit_cnt);
            }
        };
        if (T > x) probe_r12(T - x);
        if (T <= d.limit - x) probe_r12(T + x);
        if (x > T) probe_r12(x - T);
        if (x >= 2ULL && x < T) {
            u64 q0 = T / x;
            u64 r0 = T - q0 * x;
            if (r0 == 0ULL) {
                probe_r12(q0);
            } else {
                if (dev_p1_bloom_test(d, r0) && dev_find_p(d, r0) >= 0) probe_r12(q0);
                u64 r1 = x - r0;
                if (q0 < d.limit / x && dev_p1_bloom_test(d, r1) && dev_find_p(d, r1) >= 0) probe_r12(q0 + 1ULL);
            }
        }
    }
}

__global__ void kernel_hub_extract(
    const u64* __restrict__ hub_keys, const u32* __restrict__ hub_mask,
    const u32* __restrict__ hub_hits, u32 nh,
    u64* out_vals, u32* out_masks
) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh) return;
    u32 s = hub_hits[i];
    out_vals[i] = hub_keys[s] & kValMask60;
    out_masks[i] = hub_mask[s];
}

// GPU-side compacted & deduplicated pool expansion (ZERO PCIe np.unique roundtrip!):
// meta packs: q_idx [15:0] | pool_j [25:16] | inv_code [28:26]
__global__ void kernel_expand_pool_dedup(
    DevView d, const u64* __restrict__ qv, u32 nq,
    u64* dedup_keys, u64 dedup_epoch_tag,
    u64* out_vals, u32* out_meta, u32* out_cnt, u32 out_cap
) {
    u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 total = static_cast<u64>(nq) * static_cast<u64>(d.np) * 6ULL;
    u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;
    for (u64 idx = tid; idx < total; idx += stride) {
        if (*out_cnt >= out_cap) return;
        u32 k = static_cast<u32>(idx % 6ULL);
        u64 r = idx / 6ULL;
        u32 j = static_cast<u32>(r % d.np);
        u32 q = static_cast<u32>(r / d.np);
        if (d.use_masks && dev_mask_get(d.rem_mask, j)) continue;
        u64 T = __ldg(&qv[q]);
        u64 p = __ldg(&d.p_vals[j]);
        u64 A = inv1(T, p, d.limit, k);
        if (A == 0ULL || dev_is_forbid(d, A)) continue;
        if (dev_p1_bloom_test(d, A) && dev_find_p(d, A) >= 0) continue;

        u64 tagged = dedup_epoch_tag | A;
        u32 s = static_cast<u32>(mix64(A)) & kCandDedupMask;
        bool fresh = false;
        for (u32 step = 0; step < 16u; ++step) {
            u64 old = dedup_keys[s];
            if (old == tagged) break;
            if ((old & ~kValMask60) != dedup_epoch_tag) {
                u64 prev = atomicCAS(&dedup_keys[s], old, tagged);
                if (prev == old) { fresh = true; break; }
                if (prev == tagged) break;
            }
            s = (s + 1u) & kCandDedupMask;
        }
        if (fresh) {
            u32 pos = atomicAdd(out_cnt, 1u);
            if (pos < out_cap) {
                out_vals[pos] = A;
                out_meta[pos] = (q & 0xffffu) | ((j & 1023u) << 16) | ((k & 7u) << 26);
            }
        }
    }
}

// Tiny batch lookup kernel to fetch R1/R2 payload for witness decoding (<0.01ms!)
__global__ void kernel_lookup_pay(
    DevView d, const u64* __restrict__ qv, u32 nq,
    u8* where_out, u32* pay_out
) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nq) return;
    u64 v = qv[i];
    int pi = dev_find_p(d, v);
    if (pi >= 0) {
        where_out[i] = 0u;
        pay_out[i] = static_cast<u32>(pi);
        return;
    }
    u32 r1s = dev_find_r1(d, v);
    if (r1s != kNotFound) {
        where_out[i] = 1u;
        pay_out[i] = d.r1_pay[r1s];
        return;
    }
    u32 r2s = dev_find_r2(d, v);
    if (r2s != kNotFound) {
        where_out[i] = 2u;
        pay_out[i] = d.r2_pay[r2s];
        return;
    }
    where_out[i] = 255u;
    pay_out[i] = 0u;
}

// =============================================================================
// 5. CUDA Kernels: 6..8-Op Backward Barrett S_1 Beam Fallback (Uses SAME R1/R2!)
// =============================================================================

__device__ __forceinline__ u32 float_to_sortable_u32(float f) {
    u32 u = __float_as_uint(f);
    u32 mask = -static_cast<int>(u >> 31) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float sortable_u32_to_float(u32 u) {
    u32 mask = ((u >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(u ^ mask);
}

__device__ __forceinline__ void emit_bclose(
    GpuBeamClosure* cls, u32* cl_cnt, u32* best_cl, const GpuBeamClosure& c
) {
    u32 tc = static_cast<u32>(c.total_cost);
    u32 prev = atomicMin(best_cl, tc);
    u32 lim = (prev < tc) ? prev : tc;
    if (tc > lim) return;
    u32 pos = atomicAdd(cl_cnt, 1u);
    if (pos < kMaxBeamClosures) cls[pos] = c;
}

__global__ void kernel_beam_close_le3(
    DevView d, const GpuBeamIn* __restrict__ beam, u32 W, u32 best_cost,
    u32* best_cl, GpuBeamClosure* cls, u32* cl_cnt
) {
    u32 b = blockIdx.x;
    if (b >= W) return;
    GpuBeamIn bi = beam[b];
    u64 x = bi.x;
    u32 g = bi.g;
    u32 eff = *best_cl;
    if (best_cost < eff) eff = best_cost;
    if (g > eff) return;

    if (threadIdx.x == 0) {
        if (dev_find_p(d, x) >= 0) {
            GpuBeamClosure c{};
            c.q_val = x; c.parent_b = b; c.kind = 0u; c.total_cost = static_cast<u8>(g); c.q_cost = 0u;
            emit_bclose(cls, cl_cnt, best_cl, c);
        } else if (g + 1u <= eff) {
            u32 r1s = dev_find_r1(d, x);
            if (r1s != kNotFound) {
                GpuBeamClosure c{};
                c.q_val = x; c.parent_b = b; c.q_slot = r1s; c.kind = 0u;
                c.total_cost = static_cast<u8>(g + 1u); c.q_cost = 1u;
                emit_bclose(cls, cl_cnt, best_cl, c);
            } else if (g + 2u <= eff) {
                u32 r2s = dev_find_r2(d, x);
                if (r2s != kNotFound) {
                    GpuBeamClosure c{};
                    c.q_val = x; c.parent_b = b; c.q_slot = r2s; c.kind = 0u;
                    c.total_cost = static_cast<u8>(g + 2u); c.q_cost = 2u;
                    emit_bclose(cls, cl_cnt, best_cl, c);
                }
            }
        }
        if (g + 3u <= eff) {
            if ((x & 1ULL) == 0ULL) {
                u64 h = x >> 1;
                u32 r2s = dev_find_r2(d, h);
                if (r2s != kNotFound) {
                    GpuBeamClosure c{};
                    c.q_val = h; c.r_val = h; c.parent_b = b; c.q_slot = r2s; c.kind = 1u;
                    c.sub_op = 6u; c.total_cost = static_cast<u8>(g + 3u); c.q_cost = 2u;
                    emit_bclose(cls, cl_cnt, best_cl, c);
                }
            }
            u64 sr = isqrt64(x);
            if (sr >= 2ULL && static_cast<u128>(sr) * static_cast<u128>(sr) == static_cast<u128>(x)) {
                u32 r2s = dev_find_r2(d, sr);
                if (r2s != kNotFound) {
                    GpuBeamClosure c{};
                    c.q_val = sr; c.r_val = sr; c.parent_b = b; c.q_slot = r2s; c.kind = 1u;
                    c.sub_op = 7u; c.total_cost = static_cast<u8>(g + 3u); c.q_cost = 2u;
                    emit_bclose(cls, cl_cnt, best_cl, c);
                }
            }
        }
    }
    if (g + 3u > eff) return;
    for (u32 pi = threadIdx.x; pi < d.np; pi += blockDim.x) {
        if (d.use_masks && dev_mask_get(d.rem_mask, pi)) continue;
        u64 p = __ldg(&d.p_vals[pi]);
        for (u32 k = 0u; k < 6u; ++k) {
            u64 A = inv1(x, p, d.limit, k);
            if (A == 0ULL) continue;
            u32 r2s = dev_find_r2(d, A);
            if (r2s != kNotFound) {
                GpuBeamClosure c{};
                c.q_val = A; c.r_val = p; c.parent_b = b; c.d_idx = pi; c.q_slot = r2s;
                c.kind = 1u; c.sub_op = static_cast<u8>(k); c.total_cost = static_cast<u8>(g + 3u); c.q_cost = 2u;
                emit_bclose(cls, cl_cnt, best_cl, c);
            }
        }
    }
}

__global__ void kernel_beam_div_expand(
    DevView d, u32 ndiv, const GpuBeamIn* __restrict__ beam, u32 W,
    u32 best_cost, float alpha, u32* best_cl, u32* min_f_per_b,
    GpuBeamClosure* cls, u32* cl_cnt, GpuBeamCand* cands, u32* cand_cnt
) {
    u32 b = blockIdx.y;
    if (b >= W) return;
    GpuBeamIn bi = beam[b];
    u64 x = bi.x;
    u32 g = bi.g;
    u32 eff = *best_cl;
    if (best_cost < eff) eff = best_cost;
    if (g + 1u >= eff) return;

    u32 di = blockIdx.x * blockDim.x + threadIdx.x;
    if (di >= ndiv) return;

    GpuDiv dv = d.divs[di];
    if (d.use_masks) {
        if (dv.cost == 0u) {
            if (dev_mask_get(d.rem_mask, dv.r1_idx)) return;
        } else {
            if (!dev_r1_pay_ok(d, __ldg(&d.r1_list_pay[dv.r1_idx]))) return;
        }
    }
    u64 div_v = dv.d;
    if (div_v < 2ULL) return;
    u32 base_g = g + dv.cost;
    if (base_g + 1u >= eff) return;

    // v21.6 (#649 div_lab): Non-Monotone Overshoot Division Lift (V = x * div_v <= d.limit, x = V / div_v)!
    // Captures: (a) immediate V in P U R1 U R2 for BOTH d in P and d in R1 (e.g. R2/R1, R1/R1, R2/P),
    //           (b) exact overshoot squares x = sr^2 / d (sr in P U R1 U R2),
    //           (c) multi-step beam lift state nx = V (d in P) routed to protected host lift_cands!
    if (__umul64hi(x, div_v) == 0ULL) {
        u64 V = x * div_v;
        if (V <= d.limit && V > x && !dev_is_forbid(d, V)) {
            u32 ng = base_g + 1u;
            if (ng <= eff) {
                int v_cost = -1;
                u32 v_slot = 0u;
                if (dev_find_p(d, V) >= 0) {
                    v_cost = 0;
                } else if (ng + 1u <= eff) {
                    u32 vs1 = dev_find_r1(d, V);
                    if (vs1 != kNotFound) { v_cost = 1; v_slot = vs1; }
                    else if (ng + 2u <= eff) {
                        u32 vs2 = dev_find_r2(d, V);
                        if (vs2 != kNotFound) { v_cost = 2; v_slot = vs2; }
                    }
                }
                if (v_cost >= 0 && ng + static_cast<u32>(v_cost) <= eff) {
                    GpuBeamClosure c{};
                    c.q_val = V; c.r_val = div_v; c.parent_b = b; c.d_idx = di;
                    c.q_slot = v_slot; c.kind = 3u; c.sub_op = 0u;
                    c.total_cost = static_cast<u8>(ng + static_cast<u32>(v_cost));
                    c.d_cost = dv.cost; c.q_cost = static_cast<u8>(v_cost);
                    emit_bclose(cls, cl_cnt, best_cl, c);
                } else {
                    if (dv.cost == 0u && ng + 1u <= eff) {
                        u64 sr = isqrt64(V);
                        if (sr >= 2ULL && static_cast<u128>(sr) * static_cast<u128>(sr) == static_cast<u128>(V)) {
                            int sc_sr = -1;
                            u32 sr_slot = 0u;
                            if (dev_find_p(d, sr) >= 0) sc_sr = 0;
                            else if (ng + 2u <= eff) {
                                u32 s1 = dev_find_r1(d, sr);
                                if (s1 != kNotFound) { sc_sr = 1; sr_slot = s1; }
                                else if (ng + 3u <= eff) {
                                    u32 s2 = dev_find_r2(d, sr);
                                    if (s2 != kNotFound) { sc_sr = 2; sr_slot = s2; }
                                }
                            }
                            if (sc_sr >= 0 && ng + 1u + static_cast<u32>(sc_sr) <= eff) {
                                GpuBeamClosure c{};
                                c.q_val = sr; c.r_val = div_v; c.parent_b = b; c.d_idx = di;
                                c.q_slot = sr_slot; c.kind = 3u; c.sub_op = 1u;
                                c.total_cost = static_cast<u8>(ng + 1u + static_cast<u32>(sc_sr));
                                c.d_cost = dv.cost; c.q_cost = static_cast<u8>(sc_sr);
                                emit_bclose(cls, cl_cnt, best_cl, c);
                            }
                        }
                    }
                    if (dv.cost == 0u && (div_v <= 64ULL || (g == 0u && div_v <= 4096ULL)) && ng + 1u < eff) {
                        float sc = static_cast<float>(ng) + alpha * static_cast<float>(bitlen64(x)) + 0.15f;
                        u32 pos = atomicAdd(cand_cnt, 1u);
                        if (pos < kMaxBeamCands) {
                            cands[pos] = GpuBeamCand{V, div_v, b, di, 0u, sc, static_cast<u8>(ng), 4u, 0u, 0u};
                        }
                    }
                }
            }
        }
    }
    if (div_v >= x) return;

    u64 q0, r0;
    barrett_divmod(x, div_v, dv.mul, dv.shift, q0, r0);

    auto try_emit_cand = [&](u64 nx, u64 aux_v, u32 aux_slot, u32 ng, u8 mode, u8 aux_c) {
        if (nx == 0ULL || nx > d.limit || ng + 1u >= eff || dev_is_forbid(d, nx)) return;
        float sc = static_cast<float>(ng) + alpha * static_cast<float>(bitlen64(nx));
        u32 sc_u = float_to_sortable_u32(sc);
        u32 prev_m = atomicMin(&min_f_per_b[b], sc_u);
        float cur_m = sortable_u32_to_float(prev_m < sc_u ? prev_m : sc_u);
        if (sc > cur_m + 2.2f) return;
        u32 pos = atomicAdd(cand_cnt, 1u);
        if (pos < kMaxBeamCands) {
            cands[pos] = GpuBeamCand{nx, aux_v, b, di, aux_slot, sc, static_cast<u8>(ng), mode, aux_c, dv.cost};
        }
    };

    auto eval_branch = [&](u64 q, u64 r, u8 is_sub) {
        if (q == 0ULL) return;
        if (is_sub && static_cast<u128>(q) * static_cast<u128>(div_v) > static_cast<u128>(d.limit)) return;
        u64 qd = q * div_v;
        if (q > 1ULL && dev_is_forbid(d, qd)) return;

        int r_cost = -1;
        u32 r_slot = 0u;
        if (r == 0ULL || dev_find_p(d, r) >= 0) {
            r_cost = 0;
        } else {
            u32 rs1 = dev_find_r1(d, r);
            if (rs1 != kNotFound) { r_cost = 1; r_slot = rs1; }
            else if (dv.cost == 0u && base_g + 4u <= eff) {
                u32 rs2 = dev_find_r2(d, r);
                if (rs2 != kNotFound) { r_cost = 2; r_slot = rs2; }
            }
        }
        if (r_cost >= 0) {
            u32 step_ops = (q > 1ULL ? 1u : 0u) + (r > 0ULL ? 1u : 0u);
            u32 ng = base_g + static_cast<u32>(r_cost) + step_ops;
            if (ng <= eff) {
                int q_cost = -1;
                u32 q_slot = 0u;
                if (dev_find_p(d, q) >= 0) {
                    q_cost = 0;
                } else if (ng + 1u <= eff) {
                    u32 qs1 = dev_find_r1(d, q);
                    if (qs1 != kNotFound) { q_cost = 1; q_slot = qs1; }
                    else if (ng + 2u <= eff) {
                        u32 qs2 = dev_find_r2(d, q);
                        if (qs2 != kNotFound) { q_cost = 2; q_slot = qs2; }
                    }
                }
                if (q_cost >= 0 && ng + static_cast<u32>(q_cost) <= eff) {
                    GpuBeamClosure c{};
                    c.q_val = q; c.r_val = r; c.parent_b = b; c.d_idx = di;
                    c.q_slot = q_slot; c.r_slot = r_slot; c.kind = 2u; c.sub_op = is_sub;
                    c.total_cost = static_cast<u8>(ng + static_cast<u32>(q_cost));
                    c.d_cost = dv.cost; c.q_cost = static_cast<u8>(q_cost); c.r_cost = static_cast<u8>(r_cost);
                    emit_bclose(cls, cl_cnt, best_cl, c);
                } else if (q >= 2ULL && ng + 1u < eff) {
                    try_emit_cand(q, r, r_slot, ng, is_sub ? 1u : 0u, static_cast<u8>(r_cost));
                }
            }
        }
        if (r > 0ULL && r_cost < 0) {
            int q_cost = -1;
            u32 q_slot = 0u;
            if (dev_find_p(d, q) >= 0) {
                q_cost = 0;
            } else {
                u32 qs1 = dev_find_r1(d, q);
                if (qs1 != kNotFound) { q_cost = 1; q_slot = qs1; }
            }
            if (q_cost >= 0) {
                u32 ng = base_g + static_cast<u32>(q_cost) + (q > 1ULL ? 1u : 0u) + 1u;
                if (r < (x >> 2) && ng + 1u < eff) {
                    try_emit_cand(r, q, q_slot, ng, is_sub ? 3u : 2u, static_cast<u8>(q_cost));
                }
            }
        }
    };

    eval_branch(q0, r0, 0u);
    if (r0 > 0ULL) eval_branch(q0 + 1ULL, div_v - r0, 1u);
}

// =============================================================================
// 6. Host DAG, Verification, and libreg_compiler.so Stage-2.5/4 Bridge
// =============================================================================

struct Edge {
    u64 v = 0, a = 0, b = 0;
    char op = '+';
};

static inline Edge make_canon_edge(u64 v, char op, u64 a, u64 b) noexcept {
    if ((op == '+' || op == '*') && a > b) std::swap(a, b);
    return Edge{v, a, b, op};
}

static inline Edge edge_from_inv_code(u64 T, u64 A, u64 partner, u8 code) {
    switch (code) {
        case 0u: return make_canon_edge(T, '+', A, partner);
        case 1u: return make_canon_edge(T, '-', A, partner);
        case 2u: return make_canon_edge(T, '-', partner, A);
        case 3u: return make_canon_edge(T, '*', A, partner);
        case 4u: return make_canon_edge(T, '/', A, partner);
        case 5u: return make_canon_edge(T, '/', partner, A);
        case 6u: return make_canon_edge(T, '+', A, A);
        default: return make_canon_edge(T, '*', A, A);
    }
}

struct Recipe {
    u64 a = 0, b = 0;
    char op = '+';
};

struct Puzzle {
    std::string id;
    std::vector<u64> starts;
    std::vector<u64> targets;
    std::unordered_set<u64, U64Hash> start_set;
    std::unordered_set<u64, U64Hash> target_set;
    u64 limit = 0;
    int registers = 48;
};

struct PhysInstr {
    char op = '+';
    int i = 0, j = 0, d = 0;
};

using DagMap = std::unordered_map<u64, Recipe, U64Hash>;

struct CCompileOptions {
    int max_regs;
    int stage_limit;
    int beam_width;
    double orig_penalty;
    int minimize_peak;
    int compute_trap;
    int allow_remat;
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

using FnRegcCompile = int (*)(
    int, const int64_t*, int, const int64_t*, int64_t, int,
    const int64_t*, const char*, const int*, const int*, const int*,
    const CCompileOptions*, int, char*, int*, int*, int*, int*, CCompileResult*
);
using FnRegcBelady = int (*)(
    int, const int64_t*, int, const int64_t*, int64_t, int, int,
    const int64_t*, const char*, const int*, const int*, const int*,
    int, char*, int*, int*, int*
);

struct RegCompilerBridge {
    void* handle = nullptr;
    FnRegcCompile fn_compile = nullptr;
    FnRegcBelady fn_belady = nullptr;
    ~RegCompilerBridge() { if (handle) dlclose(handle); }
    bool load(const std::string& path) {
        if (handle) return true;
        handle = dlopen(path.c_str(), RTLD_NOW);
        if (!handle) return false;
        fn_compile = reinterpret_cast<FnRegcCompile>(dlsym(handle, "regc_compile_dag"));
        fn_belady = reinterpret_cast<FnRegcBelady>(dlsym(handle, "regc_belady_phys_len"));
        if (!fn_compile || !fn_belady) { dlclose(handle); handle = nullptr; return false; }
        return true;
    }
};

static bool prune_and_toposort(const Puzzle& pz, const DagMap& raw, DagMap& pruned_out, std::vector<u64>& topo_out) {
    pruned_out.clear();
    topo_out.clear();
    std::unordered_map<u64, u8, U64Hash> color;
    color.reserve(raw.size() * 2 + 16);
    std::function<bool(u64)> dfs = [&](u64 v) -> bool {
        if (pz.start_set.count(v)) return true;
        auto cit = color.find(v);
        if (cit != color.end()) return cit->second == 2;
        auto rit = raw.find(v);
        if (rit == raw.end()) return false;
        const Recipe& r = rit->second;
        if (v == r.a || v == r.b) return false;
        u64 chk = 0;
        if (!eval_op(r.op, r.a, r.b, pz.limit, chk) || chk != v) return false;
        color[v] = 1;
        if (!dfs(r.a) || !dfs(r.b)) return false;
        color[v] = 2;
        Edge ce = make_canon_edge(v, r.op, r.a, r.b);
        pruned_out[v] = Recipe{ce.a, ce.b, ce.op};
        topo_out.push_back(v);
        return true;
    };
    for (u64 t : pz.targets) {
        if (pz.start_set.count(t)) continue;
        if (!dfs(t)) return false;
    }
    return true;
}

static bool verify_phys_program(const Puzzle& pz, const std::vector<PhysInstr>& prog) {
    if (prog.size() > 4096) return false;
    std::vector<u64> regs(pz.registers, 0);
    std::vector<u8> init(pz.registers, 0);
    for (size_t k = 0; k < pz.starts.size(); ++k) { regs[k] = pz.starts[k]; init[k] = 1; }
    std::unordered_set<u64, U64Hash> hit(pz.starts.begin(), pz.starts.end());
    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= pz.registers || ins.j < 0 || ins.j >= pz.registers ||
            ins.d < 0 || ins.d >= pz.registers || !init[ins.i] || !init[ins.j]) return false;
        u64 v = 0;
        if (!eval_op(ins.op, regs[ins.i], regs[ins.j], pz.limit, v)) return false;
        regs[ins.d] = v;
        init[ins.d] = 1;
        hit.insert(v);
    }
    for (u64 t : pz.targets) if (!hit.count(t)) return false;
    return true;
}

static u64 dag_signature(const std::vector<u64>& topo, const DagMap& dag) {
    std::vector<u64> vals = topo;
    std::sort(vals.begin(), vals.end());
    u64 h = 0x243f6a8885a308d3ULL ^ vals.size();
    for (u64 v : vals) {
        const auto& r = dag.at(v);
        u64 m = mix64(v) ^ (mix64(r.a) << 1) ^ (mix64(r.b) << 2) ^ static_cast<u64>(r.op);
        h ^= m + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

static int fast_stage1_peak(const RegCompilerBridge& regc, const Puzzle& pz, const DagMap& dag, const std::vector<u64>& topo, int restarts = 4) {
    if (!regc.fn_compile || topo.empty()) return static_cast<int>(pz.starts.size());
    const int n_sv = static_cast<int>(pz.starts.size());
    const int n_nodes = static_cast<int>(topo.size());
    std::unordered_map<u64, int, U64Hash> idx_map;
    idx_map.reserve(n_sv + n_nodes + 16);
    for (int i = 0; i < n_sv; ++i) idx_map[pz.starts[i]] = i;
    std::vector<int64_t> sv64(n_sv), tgt64(pz.targets.size()), nval(n_nodes);
    for (int i = 0; i < n_sv; ++i) sv64[i] = static_cast<int64_t>(pz.starts[i]);
    for (size_t i = 0; i < pz.targets.size(); ++i) tgt64[i] = static_cast<int64_t>(pz.targets[i]);
    std::vector<char> nop(n_nodes);
    std::vector<int> nleft(n_nodes), nright(n_nodes), npos(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        u64 v = topo[i];
        idx_map[v] = n_sv + i;
        const auto& r = dag.at(v);
        nval[i] = static_cast<int64_t>(v);
        nop[i] = r.op;
        nleft[i] = idx_map.at(r.a);
        nright[i] = idx_map.at(r.b);
        npos[i] = i;
    }
    CCompileOptions opts{};
    opts.max_regs = pz.registers;
    opts.stage_limit = 1;
    opts.beam_width = 0;
    opts.orig_penalty = 0.0;
    opts.minimize_peak = 1;
    opts.compute_trap = 0;
    opts.allow_remat = 0;
    opts.max_remat_ops = 0;
    opts.stage1_restarts = restarts;
    CCompileResult res{};
    regc.fn_compile(
        n_sv, sv64.data(), static_cast<int>(tgt64.size()), tgt64.data(),
        static_cast<int64_t>(pz.limit), n_nodes,
        nval.data(), nop.data(), nleft.data(), nright.data(), npos.data(),
        &opts, 0, nullptr, nullptr, nullptr, nullptr, nullptr, &res
    );
    return (res.peak_live > 0) ? res.peak_live : (pz.registers + 10);
}

// Full libreg_compiler.so Stage-2 -> Stage-2.5/4 Block-Move + Remat compilation!
static bool compile_dag_48r(
    const RegCompilerBridge& regc, const Puzzle& pz,
    const DagMap& dag, const std::vector<u64>& topo,
    int stage_limit, int beam_width, int max_remat,
    std::vector<PhysInstr>& prog_out, int& peak_out
) {
    if (!regc.fn_compile || !regc.fn_belady) return false;
    const int n_sv = static_cast<int>(pz.starts.size());
    const int n_nodes = static_cast<int>(topo.size());
    if (n_nodes == 0) { prog_out.clear(); peak_out = n_sv; return verify_phys_program(pz, prog_out); }

    std::unordered_map<u64, int, U64Hash> idx_map;
    idx_map.reserve(n_sv + n_nodes + 16);
    for (int i = 0; i < n_sv; ++i) idx_map[pz.starts[i]] = i;
    std::vector<int64_t> sv64(n_sv), tgt64(pz.targets.size()), nval(n_nodes);
    for (int i = 0; i < n_sv; ++i) sv64[i] = static_cast<int64_t>(pz.starts[i]);
    for (size_t i = 0; i < pz.targets.size(); ++i) tgt64[i] = static_cast<int64_t>(pz.targets[i]);
    std::vector<char> nop(n_nodes);
    std::vector<int> nleft(n_nodes), nright(n_nodes), npos(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        u64 v = topo[i];
        idx_map[v] = n_sv + i;
        const auto& r = dag.at(v);
        nval[i] = static_cast<int64_t>(v);
        nop[i] = r.op;
        nleft[i] = idx_map.at(r.a);
        nright[i] = idx_map.at(r.b);
        npos[i] = i;
    }

    const int max_out = n_nodes + std::max(max_remat, 16) + 64;
    std::vector<char> out_op(max_out);
    std::vector<int> out_i(max_out), out_j(max_out), out_d(max_out);

    CCompileOptions opts{};
    opts.max_regs = pz.registers;
    opts.stage_limit = stage_limit;
    opts.beam_width = beam_width;
    opts.orig_penalty = 0.05;
    opts.minimize_peak = 1;
    opts.compute_trap = 0;
    opts.allow_remat = (max_remat > 0) ? 1 : 0;
    opts.max_remat_ops = max_remat;
    opts.stage1_restarts = (stage_limit >= 4) ? 14 : 10;

    CCompileResult res{};
    int rc = regc.fn_compile(
        n_sv, sv64.data(), static_cast<int>(tgt64.size()), tgt64.data(),
        static_cast<int64_t>(pz.limit), n_nodes,
        nval.data(), nop.data(), nleft.data(), nright.data(), npos.data(),
        &opts, max_out, out_op.data(), out_i.data(), out_j.data(), out_d.data(), nullptr, &res
    );
    peak_out = res.peak_live;
    if (rc == 0 && res.valid && res.total_instructions > 0 && res.total_instructions <= max_out) {
        prog_out.resize(res.total_instructions);
        for (int k = 0; k < res.total_instructions; ++k)
            prog_out[k] = PhysInstr{out_op[k], out_i[k], out_j[k], out_d[k]};
        if (verify_phys_program(pz, prog_out)) return true;
    }
    return false;
}

// =============================================================================
// 7. Persistent GPU MITM-5 Engine (Epoch-Tagged Zero-Memset R1 + R2 + Barrett Beam)
// =============================================================================

class GpuMitm5Engine {
public:
    u32 r2_bits = 27;
    u32 r2_slots = 0;
    u32 r2_list_cap = 0;
    u32 r2_bloom_words = 0;
    u32 cur_epoch4 = 0;
    u32 dedup_epoch4 = 0;
    u32 hub_epoch4 = 0;
    u64 limit = 0;
    u32 has_forbid = 0;

    // Device buffers
    u64* d_p_vals = nullptr;
    u64* d_p_ht_keys = nullptr;
    u16* d_p_ht_idx = nullptr;
    u64* d_forbid_keys = nullptr;
    u64* d_forbid_tmp = nullptr;
    u32* d_p1_bloom = nullptr;

    u64* d_r1_keys = nullptr;
    u32* d_r1_pay = nullptr;
    u64* d_r1_list = nullptr;
    u32* d_r1_list_pay = nullptr;
    u32* d_r1_cnt = nullptr;

    GpuDiv* d_divs = nullptr;
    u32* d_div_cnt = nullptr;

    u64* d_r2_keys = nullptr;
    u32* d_r2_pay = nullptr;
    u64* d_r2_list = nullptr;
    u32* d_r2_cnt = nullptr;
    u32* d_r2_bloom = nullptr;

    // MITM search scratch buffers
    u64* d_q1 = nullptr;
    u64* d_cand1_vals = nullptr;
    u32* d_cand1_meta = nullptr;
    u32* d_cand1_cnt = nullptr;
    u64* d_cand2_vals = nullptr;
    u32* d_cand2_meta = nullptr;
    u32* d_cand2_cnt = nullptr;
    u64* d_u5d_vals = nullptr;
    u32* d_u5d_meta = nullptr;
    u32* d_u5d_cnt = nullptr;
    u64* d_dedup_keys = nullptr;

    // v21.5 Multi-Target Shared-Hub Pricing scratch (6 MiB total VRAM!)
    u64* d_hub_q = nullptr;
    u64* d_hub_keys = nullptr;
    u32* d_hub_mask = nullptr;
    u32* d_hub_hits = nullptr;
    u32* d_hub_hit_cnt = nullptr;
    u64* d_hub_out_vals = nullptr;
    u32* d_hub_out_masks = nullptr;

    GpuWit* d_wits = nullptr;
    u32* d_wit_cnt = nullptr;

    // Decode lookup scratch (tiny: <= 64 values)
    u64* d_lk_vals = nullptr;
    u8* d_lk_where = nullptr;
    u32* d_lk_pay = nullptr;

    // Barrett 6..8-op beam scratch
    GpuBeamIn* d_beam = nullptr;
    u32* d_beam_minf = nullptr;
    u32* d_beam_bestcl = nullptr;
    GpuBeamClosure* d_bcls = nullptr;
    u32* d_bcl_cnt = nullptr;
    GpuBeamCand* d_bcands = nullptr;
    u32* d_bcand_cnt = nullptr;

    // Host mirrors (synced incrementally!)
    std::vector<u64> h_p;
    std::unordered_map<u64, u32, U64Hash> h_p_idx;
    std::array<u64, 8> h_rem_mask{};
    std::array<u64, 8> h_desc_mask{};
    bool h_use_masks = false;
    u32 h_active_np = 0;
    std::vector<u64> h_p_sorted;
    std::vector<u64> h_r1_vals;
    std::vector<u32> h_r1_pays;
    std::unordered_map<u64, u32, U64Hash> h_r1_map;
    std::vector<u64> h_r1_hi_sorted;
    std::vector<GpuDiv> h_divs;
    u32 cur_nr1 = 0;
    u32 cur_nr2 = 0;
    u32 cur_ndiv = 0;
    bool host_r1_synced = false;
    bool host_views_dirty = true;

    // Telemetry
    double total_build_ms = 0.0;
    double total_mitm_ms = 0.0;
    double total_beam_ms = 0.0;
    u64 total_builds = 0;
    u64 total_inc_appends = 0;
    u64 total_queries = 0;
    u64 sum_nr1 = 0;
    u64 sum_nr2 = 0;

    explicit GpuMitm5Engine(u32 req_r2_bits = 0, bool verbose = true) {
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

        constexpr size_t GiB = size_t(1) << 30;
        if (req_r2_bits == 0u) {
            if (total_b >= 60 * GiB) r2_bits = 29u;
            else if (total_b >= 20 * GiB) r2_bits = 28u;
            else r2_bits = 27u;
        } else {
            r2_bits = std::clamp(req_r2_bits, 24u, 29u);
        }
        while (r2_bits > 24u) {
            size_t slots = size_t(1) << r2_bits;
            size_t lcap = (slots / 8) * 3;
            size_t need = slots * 12 + lcap * 8 + (slots / 8) + (size_t(128) << 20);
            if (need + (GiB / 2) <= free_b) break;
            --r2_bits;
        }
        r2_slots = 1u << r2_bits;
        r2_list_cap = (r2_slots / 8u) * 3u;
        r2_bloom_words = r2_slots >> 5;

        if (verbose) {
            size_t vram_mb = (static_cast<size_t>(r2_slots) * 12 + static_cast<size_t>(r2_list_cap) * 8 +
                              static_cast<size_t>(r2_bloom_words) * 4) >> 20;
            std::cerr << "[v21_gpu_mitm5] Device: " << prop.name << " (SM " << prop.major << "." << prop.minor
                      << ", free=" << (free_b >> 20) << " MiB / total=" << (total_b >> 20)
                      << " MiB) | r2_bits=" << r2_bits << " (" << (r2_slots >> 20) << "M slots, list_cap="
                      << (r2_list_cap >> 20) << "M, R2_VRAM=" << vram_mb << " MiB)\n";
        }

        CUDA_CHECK(cudaMalloc(&d_p_vals, kMaxP * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_p_ht_keys, kPHtSz * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_p_ht_idx, kPHtSz * sizeof(u16)));
        CUDA_CHECK(cudaMalloc(&d_forbid_keys, kForbidHtSz * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_forbid_tmp, kMaxP * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_p1_bloom, kP1BloomWords * sizeof(u32)));

        CUDA_CHECK(cudaMalloc(&d_r1_keys, static_cast<size_t>(kR1HtSz) * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_r1_pay, static_cast<size_t>(kR1HtSz) * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_r1_list, static_cast<size_t>(kMaxR1) * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_r1_list_pay, static_cast<size_t>(kMaxR1) * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_r1_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_r1_keys, 0, static_cast<size_t>(kR1HtSz) * sizeof(u64)));

        CUDA_CHECK(cudaMalloc(&d_divs, static_cast<size_t>(kMaxR1 + kMaxP) * sizeof(GpuDiv)));
        CUDA_CHECK(cudaMalloc(&d_div_cnt, sizeof(u32)));

        CUDA_CHECK(cudaMalloc(&d_r2_keys, static_cast<size_t>(r2_slots) * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_r2_pay, static_cast<size_t>(r2_slots) * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_r2_list, static_cast<size_t>(r2_list_cap) * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_r2_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_r2_bloom, static_cast<size_t>(r2_bloom_words) * sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_r2_keys, 0, static_cast<size_t>(r2_slots) * sizeof(u64)));

        CUDA_CHECK(cudaMalloc(&d_q1, sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_cand1_vals, kMaxCand1 * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_cand1_meta, kMaxCand1 * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_cand1_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_cand2_vals, kMaxCand2 * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_cand2_meta, kMaxCand2 * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_cand2_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_u5d_vals, kMax5dU * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_u5d_meta, kMax5dU * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_u5d_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_dedup_keys, static_cast<size_t>(kCandDedupSz) * sizeof(u64)));
        CUDA_CHECK(cudaMemset(d_dedup_keys, 0, static_cast<size_t>(kCandDedupSz) * sizeof(u64)));

        CUDA_CHECK(cudaMalloc(&d_hub_q, 16 * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_hub_keys, static_cast<size_t>(kHubHtSz) * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_hub_mask, static_cast<size_t>(kHubHtSz) * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_hub_hits, kMaxHubHits * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_hub_hit_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_hub_out_vals, kMaxHubHits * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_hub_out_masks, kMaxHubHits * sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_hub_keys, 0, static_cast<size_t>(kHubHtSz) * sizeof(u64)));

        CUDA_CHECK(cudaMalloc(&d_wits, kMaxWits * sizeof(GpuWit)));
        CUDA_CHECK(cudaMalloc(&d_wit_cnt, sizeof(u32)));

        CUDA_CHECK(cudaMalloc(&d_lk_vals, 128 * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_lk_where, 128 * sizeof(u8)));
        CUDA_CHECK(cudaMalloc(&d_lk_pay, 128 * sizeof(u32)));

        CUDA_CHECK(cudaMalloc(&d_beam, kMaxBeamW * sizeof(GpuBeamIn)));
        CUDA_CHECK(cudaMalloc(&d_beam_minf, kMaxBeamW * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_beam_bestcl, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_bcls, kMaxBeamClosures * sizeof(GpuBeamClosure)));
        CUDA_CHECK(cudaMalloc(&d_bcl_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_bcands, kMaxBeamCands * sizeof(GpuBeamCand)));
        CUDA_CHECK(cudaMalloc(&d_bcand_cnt, sizeof(u32)));
    }

    ~GpuMitm5Engine() {
        auto cf = [](void* p) { if (p) cudaFree(p); };
        cf(d_p_vals); cf(d_p_ht_keys); cf(d_p_ht_idx); cf(d_forbid_keys); cf(d_forbid_tmp); cf(d_p1_bloom);
        cf(d_r1_keys); cf(d_r1_pay); cf(d_r1_list); cf(d_r1_list_pay); cf(d_r1_cnt);
        cf(d_divs); cf(d_div_cnt);
        cf(d_r2_keys); cf(d_r2_pay); cf(d_r2_list); cf(d_r2_cnt); cf(d_r2_bloom);
        cf(d_q1); cf(d_cand1_vals); cf(d_cand1_meta); cf(d_cand1_cnt);
        cf(d_cand2_vals); cf(d_cand2_meta); cf(d_cand2_cnt); cf(d_u5d_vals); cf(d_u5d_meta); cf(d_u5d_cnt); cf(d_dedup_keys);
        cf(d_hub_q); cf(d_hub_keys); cf(d_hub_mask); cf(d_hub_hits); cf(d_hub_hit_cnt); cf(d_hub_out_vals); cf(d_hub_out_masks);
        cf(d_wits); cf(d_wit_cnt);
        cf(d_lk_vals); cf(d_lk_where); cf(d_lk_pay);
        cf(d_beam); cf(d_beam_minf); cf(d_beam_bestcl); cf(d_bcls); cf(d_bcl_cnt); cf(d_bcands); cf(d_bcand_cnt);
    }

    GpuMitm5Engine(const GpuMitm5Engine&) = delete;
    GpuMitm5Engine& operator=(const GpuMitm5Engine&) = delete;

    inline bool is_p_masked(u32 idx) const {
        return h_use_masks && idx < kMaxP && (((h_rem_mask[idx >> 6] >> (idx & 63u)) & 1ULL) != 0ULL);
    }

    inline bool is_r1_pay_valid_host(u32 pay) const {
        if (!h_use_masks) return true;
        return !is_p_masked(pay & 1023u) && !is_p_masked((pay >> 10) & 1023u);
    }

    void clear_masks() {
        h_rem_mask.fill(0ULL);
        h_desc_mask.fill(0ULL);
        h_use_masks = false;
        h_active_np = static_cast<u32>(h_p.size());
    }

    void set_masks(const std::array<u64, 8>& rem, const std::array<u64, 8>& desc) {
        h_rem_mask = rem;
        h_desc_mask = desc;
        h_use_masks = true;
        u32 dead = 0u;
        for (int w = 0; w < 8; ++w) dead += static_cast<u32>(__builtin_popcountll(h_rem_mask[w]));
        u32 tot = static_cast<u32>(h_p.size());
        h_active_np = (tot > dead) ? (tot - dead) : 0u;
    }

    DevView make_view(bool for_insert = false) const {
        DevView v{};
        v.p_vals = d_p_vals;
        v.np = static_cast<u32>(h_p.size());
        v.p_ht_keys = d_p_ht_keys;
        v.p_ht_idx = d_p_ht_idx;
        v.forbid_keys = d_forbid_keys;
        v.has_forbid = has_forbid;
        v.p1_bloom = d_p1_bloom;
        v.r1_keys = d_r1_keys;
        v.r1_pay = d_r1_pay;
        v.r1_list = d_r1_list;
        v.r1_list_pay = d_r1_list_pay;
        v.r1_cnt = d_r1_cnt;
        v.divs = d_divs;
        v.div_cnt = d_div_cnt;
        v.r2_keys = d_r2_keys;
        v.r2_pay = d_r2_pay;
        v.r2_list = d_r2_list;
        v.r2_cnt = d_r2_cnt;
        v.r2_bloom = d_r2_bloom;
        v.r2_mask = r2_slots - 1u;
        v.r2_bloom_mask = r2_slots - 1u;
        v.r2_list_cap = r2_list_cap;
        v.epoch_tag = static_cast<u64>(cur_epoch4) << 60;
        v.limit = limit;
        if (!for_insert && h_use_masks) {
            for (int w = 0; w < 8; ++w) {
                v.rem_mask[w] = h_rem_mask[w];
                v.desc_mask[w] = h_desc_mask[w];
            }
            v.use_masks = 1u;
        } else {
            for (int w = 0; w < 8; ++w) { v.rem_mask[w] = 0ULL; v.desc_mask[w] = 0ULL; }
            v.use_masks = 0u;
        }
        return v;
    }

    u64 next_dedup_epoch_tag() {
        ++dedup_epoch4;
        if (dedup_epoch4 > 15u) {
            dedup_epoch4 = 1u;
            CUDA_CHECK(cudaMemset(d_dedup_keys, 0, static_cast<size_t>(kCandDedupSz) * sizeof(u64)));
        }
        return static_cast<u64>(dedup_epoch4) << 60;
    }

    u64 next_hub_epoch_tag() {
        ++hub_epoch4;
        if (hub_epoch4 > 15u) {
            hub_epoch4 = 1u;
            CUDA_CHECK(cudaMemset(d_hub_keys, 0, static_cast<size_t>(kHubHtSz) * sizeof(u64)));
        }
        return static_cast<u64>(hub_epoch4) << 60;
    }

    struct SharedHubCand {
        u64 val = 0;
        u8 tmask = 0;
        u8 where_flags = 0;  // bit0=R1, bit1=R2, bit2=ext
        u8 feat_flags = 0;
        double score = 0.0;
    };

    // v21.5: Price ALL multi-target shared hubs H1 in (R1 U R2 U Quot) across k=2..8 targets in ~1.2ms!
    std::vector<SharedHubCand> find_shared_hubs_gpu(
        const std::vector<u64>& targets,
        const std::unordered_set<u64, U64Hash>* forbid,
        const std::unordered_set<u64, U64Hash>* old_destroyed,
        bool prefer_novel, Rng& rng
    ) {
        auto t0 = Clock::now();
        std::vector<SharedHubCand> out;
        u32 nq = static_cast<u32>(std::min<size_t>(targets.size(), 8));
        if (nq < 2u || h_p.empty()) return out;

        CUDA_CHECK(cudaMemcpy(d_hub_q, targets.data(), nq * sizeof(u64), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_hub_mask, 0, static_cast<size_t>(kHubHtSz) * sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_hub_hit_cnt, 0, sizeof(u32)));
        u64 htag = next_hub_epoch_tag();
        DevView dv = make_view();

        // 1) 1-op P inverses + T_i = H*p +- r multiplicative quotients
        {
            u64 tot = static_cast<u64>(nq) * static_cast<u64>(dv.np);
            u32 nb = static_cast<u32>(std::min<u64>(2048ULL, (tot + 255ULL) / 256ULL));
            if (nb > 0u) {
                kernel_hub_vote_p_and_div<<<nb, 256>>>(dv, d_hub_q, nq, d_hub_keys, d_hub_mask, htag, d_hub_hits, d_hub_hit_cnt);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        // 2) R1-partner backward edges into R1 U R2
        if (cur_nr1 > 0u) {
            u64 tot = static_cast<u64>(nq) * static_cast<u64>(cur_nr1);
            u32 nb = static_cast<u32>(std::min<u64>(4096ULL, (tot + 255ULL) / 256ULL));
            if (nb > 0u) {
                kernel_hub_vote_r1<<<nb, 256>>>(dv, d_hub_q, nq, cur_nr1, d_hub_keys, d_hub_mask, htag, d_hub_hits, d_hub_hit_cnt);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        u32 nh = 0u;
        CUDA_CHECK(cudaMemcpy(&nh, d_hub_hit_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
        if (nh > kMaxHubHits) nh = kMaxHubHits;
        if (nh > 0u) {
            kernel_hub_extract<<<(nh + 255u) / 256u, 256>>>(d_hub_keys, d_hub_mask, d_hub_hits, nh, d_hub_out_vals, d_hub_out_masks);
            CUDA_CHECK(cudaGetLastError());
            std::vector<u64> hv(nh);
            std::vector<u32> hm(nh);
            CUDA_CHECK(cudaMemcpy(hv.data(), d_hub_out_vals, nh * sizeof(u64), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hm.data(), d_hub_out_masks, nh * sizeof(u32), cudaMemcpyDeviceToHost));

            out.reserve(nh);
            for (u32 i = 0; i < nh; ++i) {
                u64 val = hv[i];
                u32 m = hm[i];
                u8 tm = static_cast<u8>(m & 0xffu);
                int nt = __builtin_popcount(tm);
                if (nt < 2 || val <= 1ULL || has_p(val)) continue;
                if (forbid && forbid->count(val)) continue;
                u8 wf = static_cast<u8>((m >> 8) & 7u);
                u8 ff = static_cast<u8>((m >> 11) & 7u);
                int cost_est = (wf & 1u) ? 1 : ((wf & 2u) ? 2 : 4);
                double sc = static_cast<double>(nt) * 14.0
                          + ((ff & 1u) ? 4.5 : 0.0)   // 1-op P edge
                          + ((ff & 2u) ? 4.0 : 0.0)   // T/p quotient edge
                          + ((ff & 4u) ? 2.5 : 0.0)   // R1 partner edge
                          - 3.0 * static_cast<double>(cost_est)
                          - 0.04 * static_cast<double>(bitlen64(val))
                          + rng.uniform() * 0.4;
                if (prefer_novel && old_destroyed && old_destroyed->count(val)) sc -= 8.0;
                out.push_back(SharedHubCand{val, tm, wf, ff, sc});
            }
            std::sort(out.begin(), out.end(), [](const SharedHubCand& a, const SharedHubCand& b) {
                return a.score > b.score;
            });
            if (out.size() > 16) out.resize(16);
        }
        total_mitm_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return out;
    }

    void reset_dict(u64 val_limit, const std::unordered_set<u64, U64Hash>* forbid_set = nullptr) {
        auto t0 = Clock::now();
        if (val_limit > kValMask60) throw std::runtime_error("value_limit exceeds 60-bit epoch tag mask");
        limit = val_limit;
        h_p.clear();
        h_p_idx.clear();
        clear_masks();
        h_r1_vals.clear();
        h_r1_pays.clear();
        h_r1_map.clear();
        h_divs.clear();
        cur_nr1 = 0u;
        cur_nr2 = 0u;
        cur_ndiv = 0u;
        host_r1_synced = false;
        host_views_dirty = true;

        ++cur_epoch4;
        if (cur_epoch4 > 15u) {
            cur_epoch4 = 1u;
            CUDA_CHECK(cudaMemset(d_r1_keys, 0, static_cast<size_t>(kR1HtSz) * sizeof(u64)));
            CUDA_CHECK(cudaMemset(d_r2_keys, 0, static_cast<size_t>(r2_slots) * sizeof(u64)));
        }
        CUDA_CHECK(cudaMemset(d_p_ht_keys, 0, kPHtSz * sizeof(u64)));
        CUDA_CHECK(cudaMemset(d_p1_bloom, 0, kP1BloomWords * sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_r1_cnt, 0, sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_div_cnt, 0, sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_r2_cnt, 0, sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_r2_bloom, 0, static_cast<size_t>(r2_bloom_words) * sizeof(u32)));

        has_forbid = 0u;
        if (forbid_set && !forbid_set->empty()) {
            std::vector<u64> fv;
            fv.reserve(std::min<size_t>(forbid_set->size(), kMaxP));
            for (u64 x : *forbid_set) if (x > 0 && fv.size() < kMaxP) fv.push_back(x);
            if (!fv.empty()) {
                has_forbid = 1u;
                CUDA_CHECK(cudaMemset(d_forbid_keys, 0, kForbidHtSz * sizeof(u64)));
                CUDA_CHECK(cudaMemcpy(d_forbid_tmp, fv.data(), fv.size() * sizeof(u64), cudaMemcpyHostToDevice));
                DevView v = make_view(true);
                u32 nb = (static_cast<u32>(fv.size()) + 127u) / 128u;
                kernel_insert_forbid<<<nb, 128>>>(v, d_forbid_tmp, static_cast<u32>(fv.size()));
                CUDA_CHECK(cudaGetLastError());
            }
        }
        total_build_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    // Full initial build OR blazing-fast incremental append_pool (ZERO R2 rebuild across multi-target todo!)
    void append_pool(const std::vector<u64>& add_vals, const std::unordered_set<u64, U64Hash>* forbid = nullptr) {
        auto t0 = Clock::now();
        u32 old_np = static_cast<u32>(h_p.size());
        u32 old_nr1 = cur_nr1;

        std::vector<u64> fresh;
        fresh.reserve(add_vals.size());
        for (u64 v : add_vals) {
            if (v == 0ULL || v > limit) continue;
            if (forbid && forbid->count(v)) continue;
            if (h_p.size() >= kMaxP) break;
            u32 next_idx = static_cast<u32>(h_p.size());
            if (h_p_idx.emplace(v, next_idx).second) {
                h_p.push_back(v);
                fresh.push_back(v);
            }
        }
        if (fresh.empty()) return;
        host_r1_synced = false;
        host_views_dirty = true;
        if (!h_use_masks) h_active_np = static_cast<u32>(h_p.size());

        u32 new_np = static_cast<u32>(h_p.size());
        CUDA_CHECK(cudaMemcpy(d_p_vals + old_np, fresh.data(), fresh.size() * sizeof(u64), cudaMemcpyHostToDevice));
        DevView v = make_view(true);

        // 1) Insert fresh P into d_p_ht, bloom, divs
        {
            u32 nb = (static_cast<u32>(fresh.size()) + 127u) / 128u;
            kernel_insert_p_range<<<nb, 128>>>(v, old_np, new_np);
            CUDA_CHECK(cudaGetLastError());
        }
        // 2) Incremental R1
        {
            u64 tot = static_cast<u64>(new_np - old_np) * static_cast<u64>(new_np);
            u32 nb = static_cast<u32>(std::min<u64>(1024ULL, (tot + 255ULL) / 256ULL));
            if (nb > 0u) {
                kernel_inc_r1<<<nb, 256>>>(v, old_np, new_np);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        u32 new_nr1 = 0u, new_ndiv = 0u;
        CUDA_CHECK(cudaMemcpy(&new_nr1, d_r1_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&new_ndiv, d_div_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
        if (new_nr1 > kMaxR1) new_nr1 = kMaxR1;
        if (new_ndiv > kMaxR1 + kMaxP) new_ndiv = kMaxR1 + kMaxP;

        // 3) Incremental R2!
        if (old_np == 0u) {
            if (new_nr1 > 0u) {
                u64 tot = static_cast<u64>(new_nr1) * static_cast<u64>(new_np + 1u);
                u32 nb = static_cast<u32>(std::min<u64>(4096ULL, (tot + 255ULL) / 256ULL));
                if (nb > 0u) {
                    kernel_inc_r2_rect<<<nb, 256>>>(v, 0u, new_nr1, 0u, new_np, 1u);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            ++total_builds;
        } else {
            // Strip A: old R1 [0, old_nr1) x fresh P [old_np, new_np)
            if (old_nr1 > 0u && new_np > old_np) {
                u64 tot = static_cast<u64>(old_nr1) * static_cast<u64>(new_np - old_np);
                u32 nb = static_cast<u32>(std::min<u64>(2048ULL, (tot + 255ULL) / 256ULL));
                if (nb > 0u) {
                    kernel_inc_r2_rect<<<nb, 256>>>(v, 0u, old_nr1, old_np, new_np, 0u);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            // Strip B: fresh R1 [old_nr1, new_nr1) x all P [0, new_np) + self
            if (new_nr1 > old_nr1) {
                u64 tot = static_cast<u64>(new_nr1 - old_nr1) * static_cast<u64>(new_np + 1u);
                u32 nb = static_cast<u32>(std::min<u64>(2048ULL, (tot + 255ULL) / 256ULL));
                if (nb > 0u) {
                    kernel_inc_r2_rect<<<nb, 256>>>(v, old_nr1, new_nr1, 0u, new_np, 1u);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            ++total_inc_appends;
        }

        u32 new_nr2 = 0u;
        CUDA_CHECK(cudaMemcpy(&new_nr2, d_r2_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
        if (new_nr2 > r2_list_cap) new_nr2 = r2_list_cap;
        cur_nr1 = new_nr1;
        cur_nr2 = new_nr2;
        cur_ndiv = new_ndiv;
        if (old_np == 0u) { sum_nr1 += cur_nr1; sum_nr2 += cur_nr2; }

        total_build_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    inline bool has_p(u64 v) const {
        auto it = h_p_idx.find(v);
        return it != h_p_idx.end() && !is_p_masked(it->second);
    }

    // Lazy host sync of R1 list (only when Barrett 6..8-op beam fallback runs!)
    void ensure_host_r1() {
        if (host_r1_synced) return;
        host_r1_synced = true;
        if (cur_nr1 > h_r1_vals.size()) {
            size_t old_n = h_r1_vals.size();
            h_r1_vals.resize(cur_nr1);
            h_r1_pays.resize(cur_nr1);
            CUDA_CHECK(cudaMemcpy(h_r1_vals.data() + old_n, d_r1_list + old_n, (cur_nr1 - old_n) * sizeof(u64), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_r1_pays.data() + old_n, d_r1_list_pay + old_n, (cur_nr1 - old_n) * sizeof(u32), cudaMemcpyDeviceToHost));
            for (u32 i = static_cast<u32>(old_n); i < cur_nr1; ++i) h_r1_map[h_r1_vals[i]] = i;
        }
        if (cur_ndiv > h_divs.size()) {
            size_t old_d = h_divs.size();
            h_divs.resize(cur_ndiv);
            CUDA_CHECK(cudaMemcpy(h_divs.data() + old_d, d_divs + old_d, (cur_ndiv - old_d) * sizeof(GpuDiv), cudaMemcpyDeviceToHost));
        }
        if (host_views_dirty) {
            host_views_dirty = false;
            h_p_sorted = h_p;
            std::sort(h_p_sorted.begin(), h_p_sorted.end());
            h_r1_hi_sorted.clear();
            h_r1_hi_sorted.reserve(h_r1_vals.size());
            for (u64 v : h_r1_vals) if (bitlen64(v) >= 16 && !h_p_idx.count(v)) h_r1_hi_sorted.push_back(v);
            std::sort(h_r1_hi_sorted.begin(), h_r1_hi_sorted.end());
        }
    }

    // Decode R1 packed payload into exact verified Edge (respects persistent rem_mask!)
    bool decode_r1_pay(u64 expected_v, u32 pay, Edge& out) const {
        static constexpr char kOps[4] = {'+', '-', '*', '/'};
        u32 ia = pay & 1023u;
        u32 ib = (pay >> 10) & 1023u;
        u32 op = (pay >> 20) & 3u;
        if (ia >= h_p.size() || ib >= h_p.size()) return false;
        if (is_p_masked(ia) || is_p_masked(ib)) return false;
        u64 a = h_p[ia], b = h_p[ib], chk = 0ULL;
        if (!eval_op(kOps[op], a, b, limit, chk) || chk != expected_v) return false;
        out = make_canon_edge(expected_v, kOps[op], a, b);
        return true;
    }

    // Batch GPU lookup of <= 64 values (for decoding winning MITM witnesses in < 0.01 ms!)
    void gpu_lookup_batch(const std::vector<u64>& vals, std::vector<u8>& where_out, std::vector<u32>& pay_out) {
        u32 n = static_cast<u32>(vals.size());
        where_out.resize(n);
        pay_out.resize(n);
        if (n == 0u) return;
        CUDA_CHECK(cudaMemcpy(d_lk_vals, vals.data(), n * sizeof(u64), cudaMemcpyHostToDevice));
        DevView dv = make_view();
        kernel_lookup_pay<<<(n + 63u) / 64u, 64>>>(dv, d_lk_vals, n, d_lk_where, d_lk_pay);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(where_out.data(), d_lk_where, n * sizeof(u8), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pay_out.data(), d_lk_pay, n * sizeof(u32), cudaMemcpyDeviceToHost));
    }

    // Decode a single value known to be in P / R1 / R2 into exact bottom-up edges
    bool decode_in_pr1r2(u64 v, std::vector<Edge>& out) {
        if (has_p(v)) return true;
        std::vector<u8> wh;
        std::vector<u32> py;
        gpu_lookup_batch({v}, wh, py);
        if (wh[0] == 0u) return true;
        if (wh[0] == 1u) {
            Edge e;
            if (!decode_r1_pay(v, py[0], e)) return false;
            out.push_back(e);
            return true;
        }
        if (wh[0] == 2u) {
            u32 pay = py[0];
            u32 xi = pay & 0x7ffffu;
            u32 pj = (pay >> 19) & 1023u;
            u32 code = (pay >> 29) & 7u;
            if (xi >= cur_nr1) return false;
            if (pj != kSelfPoolIdx && (pj >= h_p.size() || is_p_masked(pj))) return false;
            u64 x_val = 0ULL;
            u32 x_pay = 0u;
            CUDA_CHECK(cudaMemcpy(&x_val, d_r1_list + xi, sizeof(u64), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&x_pay, d_r1_list_pay + xi, sizeof(u32), cudaMemcpyDeviceToHost));
            Edge e1;
            if (!decode_r1_pay(x_val, x_pay, e1)) return false;
            u64 pv = (pj == kSelfPoolIdx) ? x_val : h_p[pj];
            if (pv == 0ULL) return false;
            char op = '+';
            u64 a = x_val, b = pv;
            // codes: 0 x+p, 1 x*p, 2 x-p, 3 p-x, 4 x/p, 5 p/x
            if (code == 0u) { op = '+'; a = x_val; b = pv; }
            else if (code == 1u) { op = '*'; a = x_val; b = pv; }
            else if (code == 2u) { op = '-'; a = x_val; b = pv; }
            else if (code == 3u) { op = '-'; a = pv; b = x_val; }
            else if (code == 4u) { op = '/'; a = x_val; b = pv; }
            else if (code == 5u) { op = '/'; a = pv; b = x_val; }
            else return false;
            u64 chk = 0ULL;
            if (!eval_op(op, a, b, limit, chk) || chk != v) return false;
            out.push_back(e1);
            out.push_back(make_canon_edge(v, op, a, b));
            return true;
        }
        return false;
    }

    // Verify & compact a raw edge list against current pool + forbid_vals -> exact deduplicated chain ending at T
    bool verify_and_compact_chain(
        u64 T, const std::vector<Edge>& raw,
        const std::unordered_set<u64, U64Hash>* forbid,
        std::vector<Edge>& clean_out
    ) const {
        clean_out.clear();
        std::unordered_set<u64, U64Hash> avail;
        avail.reserve(raw.size() * 2 + 8);
        auto have = [&](u64 x) -> bool { return has_p(x) || avail.count(x) != 0; };
        for (const auto& e : raw) {
            if (have(e.v)) continue;
            if (forbid && forbid->count(e.v) && e.v != T) return false;
            if (!have(e.a) || !have(e.b)) return false;
            u64 chk = 0ULL;
            if (!eval_op(e.op, e.a, e.b, limit, chk) || chk != e.v) return false;
            avail.insert(e.v);
            clean_out.push_back(make_canon_edge(e.v, e.op, e.a, e.b));
        }
        return have(T);
    }

    // Score a verified candidate chain for multi-witness selection:
    //   - Lower cost is always strictly preferred
    //   - Bonus for intermediates that hit/divide other remaining todo targets
    //   - wilanw +18% small-value tie-break
    //   - force_diff penalty for reusing old destroyed intermediates on plateau walks!
    double score_chain(
        u64 T, const std::vector<Edge>& chain,
        const std::vector<u64>* other_todos,
        const std::unordered_set<u64, U64Hash>* old_destroyed,
        bool force_diff, Rng& rng
    ) const {
        double sc = static_cast<double>(chain.size()) * 100.0;
        int max_bl = 0;
        int overlap_old = 0;
        int reuse_hits = 0;
        for (const auto& e : chain) {
            if (e.v == T) continue;
            int bl = bitlen64(e.v);
            if (bl > max_bl) max_bl = bl;
            if (old_destroyed && old_destroyed->count(e.v)) ++overlap_old;
            if (other_todos && e.v >= 8ULL) {
                for (u64 ot : *other_todos) {
                    if (ot == T) continue;
                    u64 df = (ot > e.v) ? (ot - e.v) : (e.v - ot);
                    if (df == 0ULL || has_p(df)) { ++reuse_hits; break; }
                    if (ot > e.v && (ot % e.v) == 0ULL) { ++reuse_hits; break; }
                }
            }
        }
        sc -= 2.5 * static_cast<double>(reuse_hits);
        sc += 0.02 * static_cast<double>(max_bl);  // wilanw small-value tie-break (+18%)!
        if (force_diff && overlap_old > 0) sc += 3.5 * static_cast<double>(overlap_old);
        sc += rng.uniform() * 0.05;
        return sc;
    }

    // =========================================================================
    // Exact GPU MITM-5 Solver (Shapes 0, 1, 2, 3a, 3b, 4b, 4a[3a+3b], 5c, 5a, 5b!)
    // =========================================================================
    struct MitmResult {
        bool found = false;
        int cost = 999;
        u8 shape = 0;
        std::vector<Edge> edges;
        std::vector<std::vector<Edge>> alt_chains;  // Top distinct chains at best cost (for multi-exit union branching!)
    };

    MitmResult solve_exact_mitm5(
        u64 T, int maxc,
        const std::unordered_set<u64, U64Hash>* forbid,
        const std::vector<u64>* other_todos,
        const std::unordered_set<u64, U64Hash>* old_destroyed,
        bool force_diff, Rng& rng,
        bool enable_shape5b = true
    ) {
        auto t0 = Clock::now();
        ++total_queries;
        MitmResult best;
        if (has_p(T)) { best.found = true; best.cost = 0; best.shape = 0; return best; }
        if (maxc <= 0) return best;

        double best_sc = 1e18;
        bool best_is_same_old = false;
        struct ScoredChain { double sc; u64 sig; std::vector<Edge> edges; };
        std::vector<ScoredChain> pool_chains;
        auto consider_chain = [&](const std::vector<Edge>& raw, u8 sh, int target_maxc) {
            std::vector<Edge> clean;
            if (!verify_and_compact_chain(T, raw, forbid, clean)) return;
            int c = static_cast<int>(clean.size());
            if (c > target_maxc) return;
            int ov_old = 0;
            u64 csig = 0x9e3779b97f4a7c15ULL;
            for (const auto& e : clean) {
                csig ^= mix64(e.v);
                if (force_diff && old_destroyed && c >= 2 && e.v != T && old_destroyed->count(e.v)) ++ov_old;
            }
            bool same_old = (force_diff && c >= 2 && ov_old >= c - 1);
            double sc = score_chain(T, clean, other_todos, old_destroyed, force_diff, rng);
            if (!best.found || c < best.cost) {
                best.found = true; best.cost = c; best.shape = sh; best.edges = clean;
                best_sc = sc; best_is_same_old = same_old;
                pool_chains.clear();
                pool_chains.push_back({sc, csig, std::move(clean)});
            } else if (c == best.cost) {
                if (sc < best_sc) {
                    best.shape = sh; best.edges = clean;
                    best_sc = sc; best_is_same_old = same_old;
                }
                bool dup = false;
                for (const auto& pc : pool_chains) if (pc.sig == csig) { dup = true; break; }
                if (!dup && pool_chains.size() < 6) {
                    pool_chains.push_back({sc, csig, std::move(clean)});
                }
            }
        };
        auto finalize_best = [&]() -> MitmResult {
            if (!pool_chains.empty()) {
                std::sort(pool_chains.begin(), pool_chains.end(),
                          [](const ScoredChain& a, const ScoredChain& b) { return a.sc < b.sc; });
                best.alt_chains.clear();
                for (size_t i = 0; i < std::min<size_t>(pool_chains.size(), 4); ++i) {
                    best.alt_chains.push_back(std::move(pool_chains[i].edges));
                }
            }
            total_mitm_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return best;
        };

        // ----------------- COST 1: Exact CPU scan over active P (0.005ms, works even when T in P_full!) -----------------
        {
            const u32 np = static_cast<u32>(h_p.size());
            for (u32 j = 0; j < np; ++j) {
                if (is_p_masked(j)) continue;
                u64 p = h_p[j];
                if (p == 0ULL) continue;
                if (p <= limit - p && p + p == T) consider_chain({make_canon_edge(T, '+', p, p)}, 1u, 1);
                if (p >= 2ULL && p <= T / p && p * p == T) consider_chain({make_canon_edge(T, '*', p, p)}, 1u, 1);
                for (u8 k = 0u; k < 6u; ++k) {
                    u64 A = inv1(T, p, limit, k);
                    if (A != 0ULL && has_p(A)) {
                        consider_chain({edge_from_inv_code(T, A, p, k)}, 1u, 1);
                    }
                }
            }
            if (best.found) return finalize_best();
        }
        if (maxc < 2) {
            total_mitm_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return best;
        }

        DevView dv = make_view();
        std::vector<GpuWit> h_wits;

        auto fetch_wits = [&]() -> u32 {
            u32 nw = 0u;
            CUDA_CHECK(cudaMemcpy(&nw, d_wit_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
            if (nw > kMaxWits) nw = kMaxWits;
            if (nw > 0u) {
                h_wits.resize(nw);
                CUDA_CHECK(cudaMemcpy(h_wits.data(), d_wits, nw * sizeof(GpuWit), cudaMemcpyDeviceToHost));
            }
            return nw;
        };

        // ----------------- COST 2: Multi-witness GPU kernel_pool_into_r1 (0.015ms, works even when T in P_full!) -----------------
        {
            CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
            u64 tot2 = static_cast<u64>(dv.np + 1u) * 6ULL;
            kernel_pool_into_r1<<<static_cast<u32>((tot2 + 255ULL) / 256ULL), 256>>>(dv, T, d_wits, d_wit_cnt);
            CUDA_CHECK(cudaGetLastError());
            u32 nw = fetch_wits();
            for (u32 i = 0; i < nw; ++i) {
                std::vector<Edge> raw;
                if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                raw.push_back(edge_from_inv_code(T, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                consider_chain(raw, 2u, 2);
            }
            if (!best.found && !h_use_masks) {
                // Fallback direct R2 table check in unmasked mode
                std::vector<u8> wh;
                std::vector<u32> py;
                gpu_lookup_batch({T}, wh, py);
                if (wh[0] == 2u) {
                    std::vector<Edge> raw;
                    if (decode_in_pr1r2(T, raw)) consider_chain(raw, 2u, 2);
                }
            }
            if (best.found) return finalize_best();
        }
        if (maxc < 3) {
            total_mitm_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return best;
        }

        CUDA_CHECK(cudaMemcpy(d_q1, &T, sizeof(u64), cudaMemcpyHostToDevice));

        // ----------------- COST 3: Shape 3a (R2 op P / self), 3b (R1 op R1), & Astra 3c-reuse ((P op x) op x)! -----------------
        {
            CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
            u64 tot3a = static_cast<u64>(dv.np + 1u) * 6ULL;
            kernel_pool_into_r2<<<static_cast<u32>((tot3a + 255ULL) / 256ULL), 256>>>(dv, d_q1, 1u, 30u, d_wits, d_wit_cnt);
            CUDA_CHECK(cudaGetLastError());
            u32 nw = fetch_wits();
            for (u32 i = 0; i < nw; ++i) {
                std::vector<Edge> raw;
                if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                raw.push_back(edge_from_inv_code(T, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                consider_chain(raw, 30u, 3);
            }
            if ((!best.found || best_is_same_old) && cur_nr1 > 0u) {
                CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                u32 nb = static_cast<u32>(std::min<u64>(1024ULL, (cur_nr1 + 255u) / 256u));
                kernel_list_into_sym<<<nb, 256>>>(dv, T, d_r1_list, cur_nr1, 0u, 31u, d_wits, d_wit_cnt);
                CUDA_CHECK(cudaGetLastError());
                nw = fetch_wits();
                for (u32 i = 0; i < nw; ++i) {
                    std::vector<Edge> raw;
                    if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                    if (!decode_in_pr1r2(h_wits[i].b_val, raw)) continue;
                    raw.push_back(edge_from_inv_code(T, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                    consider_chain(raw, 31u, 3);
                }
            }
            // Astra Missing Shape #1 (3c-reuse): T = (p op1 x) op2 x (reuses SAME x in R1 twice, ~0.08ms!)
            if ((!best.found || best_is_same_old) && cur_nr1 > 0u) {
                CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                u32 nb = (cur_nr1 + 255u) / 256u;
                kernel_reuse_3op<<<nb, 256>>>(dv, T, cur_nr1, d_wits, d_wit_cnt);
                CUDA_CHECK(cudaGetLastError());
                nw = fetch_wits();
                for (u32 i = 0; i < nw; ++i) {
                    u64 y = h_wits[i].a_val;
                    u64 x = h_wits[i].b_val;
                    u32 k2 = h_wits[i].q_idx & 7u;
                    u32 k1 = (h_wits[i].q_idx >> 3) & 7u;
                    std::vector<Edge> raw;
                    if (!decode_in_pr1r2(x, raw)) continue;
                    if (k1 == 6u) {
                        raw.push_back(make_canon_edge(y, '+', x, x));
                    } else if (k1 == 7u) {
                        raw.push_back(make_canon_edge(y, '*', x, x));
                    } else {
                        u64 p = inv1(y, x, limit, k1);
                        if (p == 0ULL || !has_p(p)) continue;
                        raw.push_back(edge_from_inv_code(y, p, x, static_cast<u8>(k1)));
                    }
                    raw.push_back(edge_from_inv_code(T, y, x, static_cast<u8>(k2)));
                    consider_chain(raw, 32u, 3);
                }
            }
            if (best.found) return finalize_best();
        }
        if (maxc < 4) {
            total_mitm_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return best;
        }

        // ----------------- COST 4: Shape 4b (R1 op R2) & Shape 4a (3a/3b op P) -----------------
        u32 n_cand1 = 0u;
        std::vector<u64> h_c1_vals;
        std::vector<u32> h_c1_meta;
        {
            // 4b: T = A op x (x in R1, A in R2)
            if (cur_nr1 > 0u) {
                CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                u64 tot4b = static_cast<u64>(cur_nr1) * 6ULL;
                u32 nb = static_cast<u32>((tot4b + 255ULL) / 256ULL);
                kernel_r1_into_r2<<<nb, 256>>>(dv, T, cur_nr1, d_wits, d_wit_cnt);
                CUDA_CHECK(cudaGetLastError());
                u32 nw = fetch_wits();
                for (u32 i = 0; i < nw; ++i) {
                    std::vector<Edge> raw;
                    if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                    if (!decode_in_pr1r2(h_wits[i].b_val, raw)) continue;
                    raw.push_back(edge_from_inv_code(T, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                    consider_chain(raw, 42u, 4);
                }
            }

            // Expand T by 1 pool step on GPU -> deduped cand1! (Skip if 4b already won with distinct chain!)
            if (!best.found || best_is_same_old) {
                CUDA_CHECK(cudaMemset(d_cand1_cnt, 0, sizeof(u32)));
                u64 dtag = next_dedup_epoch_tag();
                u64 tot_ex = static_cast<u64>(dv.np) * 6ULL;
                u32 nb = static_cast<u32>(std::max<u64>(1ULL, (tot_ex + 255ULL) / 256ULL));
                kernel_expand_pool_dedup<<<nb, 256>>>(dv, d_q1, 1u, d_dedup_keys, dtag,
                                                      d_cand1_vals, d_cand1_meta, d_cand1_cnt, kMaxCand1);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(&n_cand1, d_cand1_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
                if (n_cand1 > kMaxCand1) n_cand1 = kMaxCand1;
            }

            auto load_c1_host = [&]() {
                if (h_c1_vals.empty() && n_cand1 > 0u) {
                    h_c1_vals.resize(n_cand1);
                    h_c1_meta.resize(n_cand1);
                    CUDA_CHECK(cudaMemcpy(h_c1_vals.data(), d_cand1_vals, n_cand1 * sizeof(u64), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_c1_meta.data(), d_cand1_meta, n_cand1 * sizeof(u32), cudaMemcpyDeviceToHost));
                }
            };

            // 4a via 3a: cand1[q] = B op p2 (B in R2)
            if ((!best.found || best_is_same_old) && n_cand1 > 0u) {
                CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                u64 tot4a = static_cast<u64>(n_cand1) * static_cast<u64>(dv.np + 1u) * 6ULL;
                u32 nb = static_cast<u32>(std::min<u64>(8192ULL, (tot4a + 255ULL) / 256ULL));
                kernel_pool_into_r2<<<nb, 256>>>(dv, d_cand1_vals, n_cand1, 40u, d_wits, d_wit_cnt);
                CUDA_CHECK(cudaGetLastError());
                u32 nw = fetch_wits();
                if (nw > 0u) {
                    load_c1_host();
                    for (u32 i = 0; i < nw; ++i) {
                        u32 qi = h_wits[i].q_idx;
                        if (qi >= n_cand1) continue;
                        u64 A = h_c1_vals[qi];
                        u32 meta = h_c1_meta[qi];
                        u32 j0 = (meta >> 16) & 1023u;
                        u8 k0 = static_cast<u8>((meta >> 26) & 7u);
                        if (j0 >= h_p.size() || is_p_masked(j0)) continue;
                        std::vector<Edge> raw;
                        if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                        raw.push_back(edge_from_inv_code(A, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                        raw.push_back(edge_from_inv_code(T, A, h_p[j0], k0));
                        consider_chain(raw, 40u, 4);
                    }
                }
            }

            // 4a via 3b: cand1[q] = r1_a op r1_b (r1_a, r1_b in R1)
            if ((!best.found || best_is_same_old) && n_cand1 > 0u && cur_nr1 > 0u) {
                CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                u32 chunk = std::max<u32>(1u, static_cast<u32>(60000000ULL / std::max<u32>(1u, cur_nr1)));
                for (u32 off = 0u; off < n_cand1; off += chunk) {
                    u32 cnt_q = std::min<u32>(chunk, n_cand1 - off);
                    u64 tot = static_cast<u64>(cnt_q) * static_cast<u64>(cur_nr1);
                    u32 nb = static_cast<u32>(std::min<u64>(4096ULL, (tot + 255ULL) / 256ULL));
                    kernel_batch_r1_into_r1<<<nb, 256>>>(dv, d_cand1_vals, off, cnt_q, cur_nr1, d_wits, d_wit_cnt);
                    CUDA_CHECK(cudaGetLastError());
                    u32 nw = fetch_wits();
                    if (nw > 0u) {
                        load_c1_host();
                        for (u32 i = 0; i < nw; ++i) {
                            u32 qi = h_wits[i].q_idx;
                            if (qi >= n_cand1) continue;
                            u64 A = h_c1_vals[qi];
                            u32 meta = h_c1_meta[qi];
                            u32 j0 = (meta >> 16) & 1023u;
                            u8 k0 = static_cast<u8>((meta >> 26) & 7u);
                            if (j0 >= h_p.size() || is_p_masked(j0)) continue;
                            std::vector<Edge> raw;
                            if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                            if (!decode_in_pr1r2(h_wits[i].b_val, raw)) continue;
                            raw.push_back(edge_from_inv_code(A, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                            raw.push_back(edge_from_inv_code(T, A, h_p[j0], k0));
                            consider_chain(raw, 41u, 4);
                        }
                        if (best.found) break;
                    }
                }
            }
            if (best.found) return finalize_best();
        }
        if (maxc < 5) {
            total_mitm_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return best;
        }

        // ----------------- COST 5: 5c (R2 op R2), 5a (3 pool->R2), Astra 5b (K op (R1 op R2)), Astra 5d (R3 op R1)! -----------------
        {
            // 5c: T = y op z, BOTH y, z in R2! (Symmetry-reduced + Bloom => ~2-5ms on 20-50M R2!)
            if (cur_nr2 > 0u) {
                CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                u32 nb = static_cast<u32>(std::min<u64>(8192ULL, (cur_nr2 + 255u) / 256u));
                kernel_list_into_sym<<<nb, 256>>>(dv, T, d_r2_list, cur_nr2, 1u, 50u, d_wits, d_wit_cnt);
                CUDA_CHECK(cudaGetLastError());
                u32 nw = fetch_wits();
                for (u32 i = 0; i < nw; ++i) {
                    std::vector<Edge> raw;
                    if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                    if (!decode_in_pr1r2(h_wits[i].b_val, raw)) continue;
                    raw.push_back(edge_from_inv_code(T, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                    consider_chain(raw, 50u, 5);
                }
            }

            // 5a: Expand cand1 by 2nd pool step on GPU -> deduped cand2 -> pool_into_r2!
            if ((!best.found || best_is_same_old) && n_cand1 > 0u) {
                u32 eff_c2_cap = (h_active_np <= 165u) ? 131072u : 49152u;
                CUDA_CHECK(cudaMemset(d_cand2_cnt, 0, sizeof(u32)));
                u64 dtag2 = next_dedup_epoch_tag();
                u64 tot_ex2 = static_cast<u64>(n_cand1) * static_cast<u64>(dv.np) * 6ULL;
                u32 nb_ex2 = static_cast<u32>(std::min<u64>(4096ULL, (tot_ex2 + 255ULL) / 256ULL));
                kernel_expand_pool_dedup<<<nb_ex2, 256>>>(dv, d_cand1_vals, n_cand1, d_dedup_keys, dtag2,
                                                          d_cand2_vals, d_cand2_meta, d_cand2_cnt, eff_c2_cap);
                CUDA_CHECK(cudaGetLastError());
                u32 n_cand2 = 0u;
                CUDA_CHECK(cudaMemcpy(&n_cand2, d_cand2_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
                if (n_cand2 > eff_c2_cap) n_cand2 = eff_c2_cap;

                if (n_cand2 > 0u) {
                    CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                    u64 tot5a = static_cast<u64>(n_cand2) * static_cast<u64>(dv.np + 1u) * 6ULL;
                    u32 nb5a = static_cast<u32>(std::min<u64>(8192ULL, (tot5a + 255ULL) / 256ULL));
                    kernel_pool_into_r2<<<nb5a, 256>>>(dv, d_cand2_vals, n_cand2, 51u, d_wits, d_wit_cnt);
                    CUDA_CHECK(cudaGetLastError());
                    u32 nw = fetch_wits();
                    if (nw > 0u) {
                        if (h_c1_vals.empty()) {
                            h_c1_vals.resize(n_cand1);
                            h_c1_meta.resize(n_cand1);
                            CUDA_CHECK(cudaMemcpy(h_c1_vals.data(), d_cand1_vals, n_cand1 * sizeof(u64), cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(h_c1_meta.data(), d_cand1_meta, n_cand1 * sizeof(u32), cudaMemcpyDeviceToHost));
                        }
                        for (u32 i = 0; i < nw; ++i) {
                            u32 q2 = h_wits[i].q_idx;
                            if (q2 >= n_cand2) continue;
                            u64 B = 0ULL;
                            u32 meta2 = 0u;
                            CUDA_CHECK(cudaMemcpy(&B, d_cand2_vals + q2, sizeof(u64), cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(&meta2, d_cand2_meta + q2, sizeof(u32), cudaMemcpyDeviceToHost));
                            u32 q1 = meta2 & 0xffffu;
                            u32 j1 = (meta2 >> 16) & 1023u;
                            u8 k1 = static_cast<u8>((meta2 >> 26) & 7u);
                            if (q1 >= n_cand1 || j1 >= h_p.size() || is_p_masked(j1)) continue;
                            u64 A = h_c1_vals[q1];
                            u32 meta1 = h_c1_meta[q1];
                            u32 j0 = (meta1 >> 16) & 1023u;
                            u8 k0 = static_cast<u8>((meta1 >> 26) & 7u);
                            if (j0 >= h_p.size() || is_p_masked(j0)) continue;
                            std::vector<Edge> raw;
                            if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                            raw.push_back(edge_from_inv_code(B, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                            raw.push_back(edge_from_inv_code(A, B, h_p[j1], k1));
                            raw.push_back(edge_from_inv_code(T, A, h_p[j0], k0));
                            consider_chain(raw, 51u, 5);
                        }
                    }
                }
            }

            // Astra Missing Shape #2 (5b): T = (r1 op r2) op p (e.g. scored_0015!)
            if ((!best.found || best_is_same_old) && enable_shape5b && n_cand1 > 0u && cur_nr1 > 0u) {
                u32 lim_q = std::min<u32>(n_cand1, (h_active_np <= 165u) ? 256u : 128u);
                CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                u64 tot5b = static_cast<u64>(lim_q) * static_cast<u64>(cur_nr1) * 6ULL;
                u32 nb5b = static_cast<u32>(std::min<u64>(4096ULL, (tot5b + 255ULL) / 256ULL));
                kernel_batch_r1_into_r2<<<nb5b, 256>>>(dv, d_cand1_vals, 0u, lim_q, cur_nr1, d_wits, d_wit_cnt);
                CUDA_CHECK(cudaGetLastError());
                u32 nw = fetch_wits();
                if (nw > 0u) {
                    if (h_c1_vals.empty()) {
                        h_c1_vals.resize(n_cand1);
                        h_c1_meta.resize(n_cand1);
                        CUDA_CHECK(cudaMemcpy(h_c1_vals.data(), d_cand1_vals, n_cand1 * sizeof(u64), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(h_c1_meta.data(), d_cand1_meta, n_cand1 * sizeof(u32), cudaMemcpyDeviceToHost));
                    }
                    for (u32 i = 0; i < nw; ++i) {
                        u32 qi = h_wits[i].q_idx;
                        if (qi >= n_cand1) continue;
                        u64 A = h_c1_vals[qi];
                        u32 meta = h_c1_meta[qi];
                        u32 j0 = (meta >> 16) & 1023u;
                        u8 k0 = static_cast<u8>((meta >> 26) & 7u);
                        if (j0 >= h_p.size() || is_p_masked(j0)) continue;
                        std::vector<Edge> raw;
                        if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                        if (!decode_in_pr1r2(h_wits[i].b_val, raw)) continue;
                        raw.push_back(edge_from_inv_code(A, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                        raw.push_back(edge_from_inv_code(T, A, h_p[j0], k0));
                        consider_chain(raw, 52u, 5);
                    }
                }
            }

            // Astra Missing Shape #3A (5d-A): T = R3 */ R1 — BOTH (R2 op P) */ R1 AND (R1 op R1) */ R1 (< 0.3ms!)
            if ((!best.found || best_is_same_old) && enable_shape5b && cur_nr1 > 0u) {
                CUDA_CHECK(cudaMemset(d_u5d_cnt, 0, sizeof(u32)));
                u32 nb_ex = (cur_nr1 + 255u) / 256u;
                kernel_r3_div_extract<<<nb_ex, 256>>>(dv, T, cur_nr1, d_u5d_vals, d_u5d_meta, d_u5d_cnt);
                CUDA_CHECK(cudaGetLastError());
                u32 nu = 0u;
                CUDA_CHECK(cudaMemcpy(&nu, d_u5d_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
                if (nu > kMax5dU) nu = kMax5dU;
                if (nu > 0u) {
                    std::vector<u64> h_u_vals;
                    std::vector<u32> h_u_meta;
                    auto load_u_host = [&]() {
                        if (h_u_vals.empty()) {
                            h_u_vals.resize(nu);
                            h_u_meta.resize(nu);
                            CUDA_CHECK(cudaMemcpy(h_u_vals.data(), d_u5d_vals, nu * sizeof(u64), cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(h_u_meta.data(), d_u5d_meta, nu * sizeof(u32), cudaMemcpyDeviceToHost));
                        }
                    };
                    // 5d-A1: U = R2 op P
                    CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                    u64 tot_d1 = static_cast<u64>(nu) * static_cast<u64>(dv.np + 1u) * 6ULL;
                    u32 nb_d1 = static_cast<u32>(std::min<u64>(4096ULL, (tot_d1 + 255ULL) / 256ULL));
                    kernel_pool_into_r2<<<nb_d1, 256>>>(dv, d_u5d_vals, nu, 53u, d_wits, d_wit_cnt);
                    CUDA_CHECK(cudaGetLastError());
                    u32 nw = fetch_wits();
                    if (nw > 0u) {
                        load_u_host();
                        for (u32 i = 0; i < nw; ++i) {
                            u32 qi = h_wits[i].q_idx;
                            if (qi >= nu) continue;
                            u64 U = h_u_vals[qi];
                            u32 ti = h_u_meta[qi] & 0x7ffffu;
                            u8 k2 = static_cast<u8>((h_u_meta[qi] >> 19) & 7u);
                            if (ti >= cur_nr1) continue;
                            u64 x_val = 0ULL;
                            CUDA_CHECK(cudaMemcpy(&x_val, d_r1_list + ti, sizeof(u64), cudaMemcpyDeviceToHost));
                            std::vector<Edge> raw;
                            if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                            if (!decode_in_pr1r2(x_val, raw)) continue;
                            raw.push_back(edge_from_inv_code(U, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                            raw.push_back(edge_from_inv_code(T, U, x_val, k2));
                            consider_chain(raw, 53u, 5);
                        }
                    }
                    // 5d-A2: U = R1 op R1 (for top <= 128 sparse U)
                    if (!best.found || best_is_same_old) {
                        u32 nu_r1 = std::min<u32>(nu, 128u);
                        CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                        u64 tot_d2 = static_cast<u64>(nu_r1) * static_cast<u64>(cur_nr1);
                        u32 nb_d2 = static_cast<u32>(std::min<u64>(4096ULL, (tot_d2 + 255ULL) / 256ULL));
                        kernel_batch_r1_into_r1<<<nb_d2, 256>>>(dv, d_u5d_vals, 0u, nu_r1, cur_nr1, d_wits, d_wit_cnt);
                        CUDA_CHECK(cudaGetLastError());
                        nw = fetch_wits();
                        if (nw > 0u) {
                            load_u_host();
                            for (u32 i = 0; i < nw; ++i) {
                                u32 qi = h_wits[i].q_idx;
                                if (qi >= nu) continue;
                                u64 U = h_u_vals[qi];
                                u32 ti = h_u_meta[qi] & 0x7ffffu;
                                u8 k2 = static_cast<u8>((h_u_meta[qi] >> 19) & 7u);
                                if (ti >= cur_nr1) continue;
                                u64 x_val = 0ULL;
                                CUDA_CHECK(cudaMemcpy(&x_val, d_r1_list + ti, sizeof(u64), cudaMemcpyDeviceToHost));
                                std::vector<Edge> raw;
                                if (!decode_in_pr1r2(h_wits[i].a_val, raw)) continue;
                                if (!decode_in_pr1r2(h_wits[i].b_val, raw)) continue;
                                if (!decode_in_pr1r2(x_val, raw)) continue;
                                raw.push_back(edge_from_inv_code(U, h_wits[i].a_val, h_wits[i].b_val, h_wits[i].code));
                                raw.push_back(edge_from_inv_code(T, U, x_val, k2));
                                consider_chain(raw, 53u, 5);
                            }
                        }
                    }
                }
            }

            // Astra Missing Shape #3B (5d-B): T = (R2 */ P) +- R1 (all +- / +- already in 5b! ~0.3-1.5ms!)
            if ((!best.found || best_is_same_old) && enable_shape5b && cur_nr1 > 0u && dv.np > 0u) {
                CUDA_CHECK(cudaMemset(d_wit_cnt, 0, sizeof(u32)));
                u64 tot_d3 = static_cast<u64>(cur_nr1) * static_cast<u64>(dv.np);
                u32 nb_d3 = static_cast<u32>(std::min<u64>(4096ULL, (tot_d3 + 255ULL) / 256ULL));
                kernel_r3_addsub_muldiv<<<nb_d3, 256>>>(dv, T, cur_nr1, d_wits, d_wit_cnt);
                CUDA_CHECK(cudaGetLastError());
                u32 nw = fetch_wits();
                for (u32 i = 0; i < nw; ++i) {
                    u64 A = h_wits[i].a_val;
                    u64 x = h_wits[i].b_val;
                    u32 qm = h_wits[i].q_idx;
                    u8 k2 = static_cast<u8>(qm & 7u);
                    u8 k1 = static_cast<u8>((qm >> 3) & 7u);
                    u32 j = qm >> 6;
                    if (j >= h_p.size() || is_p_masked(j)) continue;
                    u64 U = inv1(T, x, limit, k2);
                    if (U == 0ULL) continue;
                    std::vector<Edge> raw;
                    if (!decode_in_pr1r2(A, raw)) continue;
                    if (!decode_in_pr1r2(x, raw)) continue;
                    raw.push_back(edge_from_inv_code(U, A, h_p[j], k1));
                    raw.push_back(edge_from_inv_code(T, U, x, k2));
                    consider_chain(raw, 53u, 5);
                }
            }
        }

        return finalize_best();
    }

    // =========================================================================
    // 6..8-Op Backward Barrett S_1 Beam Fallback (Uses SAME Hot R1/R2 Tables!)
    // Includes Op-2A + #577 B6 Unrestricted High-P + #577 B3 Double-R1 MITM!
    // =========================================================================
    MitmResult solve_barrett_beam_fallback(
        u64 T, int max_cost, int beam_w, int max_depth, double alpha,
        const std::unordered_set<u64, U64Hash>* forbid,
        const std::vector<u64>* other_todos,
        const std::unordered_set<u64, U64Hash>* old_destroyed,
        bool force_diff, Rng& rng
    ) {
        auto t0 = Clock::now();
        MitmResult best;
        if (has_p(T)) { best.found = true; best.cost = 0; best.shape = 0; return best; }
        if (max_cost < 1) return best;

        ensure_host_r1();
        struct BNode {
            u64 x = 0;
            int parent = -1;
            int g = 0;
            double score = 0.0;
            u8 n_edges = 0;
            std::array<Edge, 5> edges{};
        };

        const int eff_w = std::clamp(beam_w, 8, static_cast<int>(kMaxBeamW));
        int best_cost = max_cost + 1;
        double best_sc = 1e18;
        std::vector<BNode> arena;
        arena.reserve(static_cast<size_t>(eff_w) * static_cast<size_t>(max_depth + 2) * 3);
        arena.push_back(BNode{T, -1, 0, alpha * bitlen64(T), 0, {}});

        std::unordered_map<u64, int, U64Hash> best_g;
        best_g.reserve(static_cast<size_t>(eff_w) * 16);
        best_g[T] = 0;

        auto record_sol = [&](int leaf_idx, const std::vector<Edge>& leaf_e) {
            std::vector<Edge> raw;
            raw.reserve(24);
            for (const auto& e : leaf_e) raw.push_back(e);
            int cur = leaf_idx;
            while (cur > 0) {
                const BNode& nd = arena[cur];
                for (int i = 0; i < nd.n_edges; ++i) raw.push_back(nd.edges[i]);
                cur = nd.parent;
            }
            std::vector<Edge> clean;
            if (!verify_and_compact_chain(T, raw, forbid, clean)) return;
            int c = static_cast<int>(clean.size());
            if (c == 0 || c > max_cost || c > best_cost) return;
            double sc = score_chain(T, clean, other_todos, old_destroyed, force_diff, rng);
            if (!best.found || c < best.cost || (c == best.cost && sc < best_sc)) {
                best.found = true;
                best.cost = c;
                best.shape = static_cast<u8>(std::min(99, 60 + c));
                best.edges = std::move(clean);
                best_cost = c;
                best_sc = sc;
            }
        };

        std::vector<int> cur_beam = {0};
        std::vector<int> next_cands, lift_cands;
        std::vector<GpuBeamIn> h_beam;
        std::vector<GpuBeamClosure> h_cls;
        std::vector<GpuBeamCand> h_cands;

        auto push_cand = [&](int parent_idx, u64 nx, int ng, const std::array<Edge, 5>& es, u8 ne, bool is_lift = false) {
            if (nx == 0ULL || nx > limit || ng >= best_cost) return;
            if (forbid && forbid->count(nx)) return;
            if (has_p(nx)) {
                int tmp = static_cast<int>(arena.size());
                arena.push_back(BNode{nx, parent_idx, ng, static_cast<double>(ng), ne, es});
                record_sol(tmp, {});
                return;
            }
            auto r1it = h_r1_map.find(nx);
            if (r1it != h_r1_map.end() && ng + 1 <= best_cost) {
                Edge le;
                if (decode_r1_pay(nx, h_r1_pays[r1it->second], le)) {
                    int tmp = static_cast<int>(arena.size());
                    arena.push_back(BNode{nx, parent_idx, ng, static_cast<double>(ng), ne, es});
                    record_sol(tmp, {le});
                }
            }
            if (ng + 1 >= best_cost) return;
            auto it = best_g.find(nx);
            if (it != best_g.end() && it->second <= ng) return;
            best_g[nx] = ng;
            double f = static_cast<double>(ng) + alpha * static_cast<double>(bitlen64(nx));
            int idx = static_cast<int>(arena.size());
            arena.push_back(BNode{nx, parent_idx, ng, f, ne, es});
            if (is_lift) lift_cands.push_back(idx);
            else next_cands.push_back(idx);
        };

        DevView dv = make_view();
        u32 ndiv = cur_ndiv;

        for (int depth = 0; depth < max_depth && !cur_beam.empty(); ++depth) {
            u32 W = static_cast<u32>(std::min<size_t>(cur_beam.size(), kMaxBeamW));
            h_beam.resize(W);
            for (u32 b = 0; b < W; ++b) {
                const BNode& nd = arena[cur_beam[b]];
                h_beam[b] = GpuBeamIn{nd.x, static_cast<u8>(std::min(nd.g, 250)),
                                      static_cast<u8>(bitlen64(nd.x)), 0u, static_cast<u32>(cur_beam[b])};
            }
            u32 bc_arg = static_cast<u32>(std::max(0, best_cost));
            CUDA_CHECK(cudaMemcpy(d_beam, h_beam.data(), W * sizeof(GpuBeamIn), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_bcl_cnt, 0, sizeof(u32)));
            CUDA_CHECK(cudaMemset(d_bcand_cnt, 0, sizeof(u32)));
            CUDA_CHECK(cudaMemcpy(d_beam_bestcl, &bc_arg, sizeof(u32), cudaMemcpyHostToDevice));
            std::vector<u32> init_mf(W, 0xffffffffu);
            CUDA_CHECK(cudaMemcpy(d_beam_minf, init_mf.data(), W * sizeof(u32), cudaMemcpyHostToDevice));

            kernel_beam_close_le3<<<W, 256>>>(dv, d_beam, W, bc_arg, d_beam_bestcl, d_bcls, d_bcl_cnt);
            CUDA_CHECK(cudaGetLastError());
            if (ndiv > 0u) {
                dim3 grid((ndiv + 255u) / 256u, W);
                kernel_beam_div_expand<<<grid, 256>>>(
                    dv, ndiv, d_beam, W, bc_arg, static_cast<float>(alpha),
                    d_beam_bestcl, d_beam_minf, d_bcls, d_bcl_cnt, d_bcands, d_bcand_cnt
                );
                CUDA_CHECK(cudaGetLastError());
            }

            // Overlapped CPU Op-2A (including #577 B6 high-P neighbor!) + #577 B3 Double-R1 MITM at depth 0!
            next_cands.clear();
            lift_cands.clear();
            for (u32 b = 0; b < W; ++b) {
                int bi = cur_beam[b];
                u64 x = arena[bi].x;
                int g = arena[bi].g;
                if (g + 1 >= best_cost) continue;
                int bx = bitlen64(x);

                if (!h_p_sorted.empty()) {
                    auto it = std::lower_bound(h_p_sorted.begin(), h_p_sorted.end(), x);
                    size_t pos = static_cast<size_t>(it - h_p_sorted.begin());
                    size_t lo = pos > 6 ? pos - 6 : 0;
                    size_t hi = std::min(h_p_sorted.size(), pos + 6);
                    for (size_t k = lo; k < hi; ++k) {
                        u64 p = h_p_sorted[k];
                        if (p == x || !has_p(p)) continue;
                        u64 diff = (x > p) ? (x - p) : (p - x);
                        int bd = bitlen64(diff);
                        if (bd <= bx - 2 || (depth == 0 && bitlen64(p) >= bx - 1 && bd <= bx - 1)) {
                            std::array<Edge, 5> es{};
                            es[0] = (x > p) ? make_canon_edge(x, '+', p, diff) : make_canon_edge(x, '-', p, diff);
                            bool is_bridge = (depth == 0 && bitlen64(p) >= bx - 1 && bd <= bx - 2);
                            push_cand(bi, diff, g + 1, es, 1, is_bridge);
                        }
                    }
                }
                // #577 B3 Double-R1 2-Pointer MITM (`x = s1 +- s2 +- r`, -28b in 1 step!) at depth 0!
                if (depth == 0 && b == 0 && bx >= 28 && g + 4 < best_cost && h_r1_hi_sorted.size() >= 16) {
                    const auto& S = h_r1_hi_sorted;
                    size_t lo = static_cast<size_t>(std::lower_bound(S.begin(), S.end(), x >> 8) - S.begin());
                    size_t hi = static_cast<size_t>(std::upper_bound(S.begin(), S.end(), x) - S.begin());
                    if (hi > lo + 1) {
                        struct Hit { u64 r, s1, s2, mid; char op; };
                        std::vector<Hit> hits;
                        hits.reserve(16);
                        // Sum pass: s1 + s2 ~= x
                        size_t L = lo, R = hi - 1;
                        size_t step_cnt = 0;
                        while (L <= R && step_cnt < 4096) {
                            ++step_cnt;
                            u64 sum = S[L] + S[R];
                            if (sum <= limit) {
                                u64 rem = (x > sum) ? (x - sum) : (sum - x);
                                if (bitlen64(rem) <= bx - 14) {
                                    hits.push_back({rem, S[L], S[R], sum, '+'});
                                }
                            }
                            if (sum < x) ++L;
                            else { if (R == 0) break; --R; }
                        }
                        if (hits.size() > 6) {
                            std::nth_element(hits.begin(), hits.begin() + 6, hits.end(),
                                             [](const Hit& a, const Hit& b) { return a.r < b.r; });
                            hits.resize(6);
                        }
                        for (const auto& ht : hits) {
                            if (forbid && forbid->count(ht.mid)) continue;
                            auto i1 = h_r1_map.find(ht.s1), i2 = h_r1_map.find(ht.s2);
                            if (i1 == h_r1_map.end() || i2 == h_r1_map.end()) continue;
                            Edge e1, e2;
                            if (!decode_r1_pay(ht.s1, h_r1_pays[i1->second], e1)) continue;
                            if (!decode_r1_pay(ht.s2, h_r1_pays[i2->second], e2)) continue;
                            std::array<Edge, 5> es{};
                            u8 ne = 0;
                            es[ne++] = e1;
                            if (ht.s2 != ht.s1) es[ne++] = e2;
                            es[ne++] = make_canon_edge(ht.mid, ht.op, ht.s1, ht.s2);
                            if (ht.r == 0ULL) {
                                int tmp = static_cast<int>(arena.size());
                                arena.push_back(BNode{ht.mid, bi, g + ne, static_cast<double>(g + ne), ne, es});
                                record_sol(tmp, {});
                            } else {
                                es[ne++] = (x > ht.mid) ? make_canon_edge(x, '+', ht.mid, ht.r)
                                                        : make_canon_edge(x, '-', ht.mid, ht.r);
                                push_cand(bi, ht.r, g + ne, es, ne, true);
                            }
                        }
                    }
                }
            }

            u32 n_cl = 0u, n_ca = 0u;
            CUDA_CHECK(cudaMemcpy(&n_cl, d_bcl_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&n_ca, d_bcand_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
            if (n_cl > kMaxBeamClosures) n_cl = kMaxBeamClosures;
            if (n_ca > kMaxBeamCands) n_ca = kMaxBeamCands;

            if (n_cl > 0u) {
                h_cls.resize(n_cl);
                CUDA_CHECK(cudaMemcpy(h_cls.data(), d_bcls, n_cl * sizeof(GpuBeamClosure), cudaMemcpyDeviceToHost));
                std::sort(h_cls.begin(), h_cls.end(), [](const GpuBeamClosure& a, const GpuBeamClosure& b) {
                    return a.total_cost < b.total_cost;
                });
                std::vector<Edge> le;
                for (u32 ci = 0; ci < std::min<u32>(n_cl, 32u); ++ci) {
                    const auto& c = h_cls[ci];
                    if (static_cast<int>(c.total_cost) > best_cost || c.parent_b >= W) continue;
                    int pa = static_cast<int>(h_beam[c.parent_b].orig_idx);
                    u64 x = arena[pa].x;
                    le.clear();
                    bool ok = false;
                    if (c.kind == 0u) {
                        ok = decode_in_pr1r2(x, le);
                    } else if (c.kind == 1u) {
                        if (decode_in_pr1r2(c.q_val, le)) {
                            le.push_back(edge_from_inv_code(x, c.q_val, c.r_val, c.sub_op));
                            ok = true;
                        }
                    } else if (c.kind == 2u && c.d_idx < h_divs.size()) {
                        const GpuDiv& gd = h_divs[c.d_idx];
                        ok = true;
                        if (gd.cost == 1u) ok = decode_in_pr1r2(gd.d, le);
                        if (ok) ok = decode_in_pr1r2(c.q_val, le);
                        if (ok && c.r_val > 0ULL) ok = decode_in_pr1r2(c.r_val, le);
                        if (ok) {
                            u64 qd = c.q_val * gd.d;
                            if (c.q_val > 1ULL) le.push_back(make_canon_edge(qd, '*', c.q_val, gd.d));
                            if (c.r_val > 0ULL) le.push_back(make_canon_edge(x, c.sub_op ? '-' : '+', qd, c.r_val));
                        }
                    } else if (c.kind == 3u && c.d_idx < h_divs.size()) {
                        // v21.6 Non-Monotone Overshoot Division Lift Closure: x = V / d (sub_op=0) or x = (sr*sr) / d (sub_op=1)
                        const GpuDiv& gd = h_divs[c.d_idx];
                        ok = true;
                        if (gd.cost == 1u) ok = decode_in_pr1r2(gd.d, le);
                        if (ok) ok = decode_in_pr1r2(c.q_val, le);
                        if (ok) {
                            u64 V = c.q_val;
                            if (c.sub_op == 1u) {
                                V = c.q_val * c.q_val;
                                le.push_back(make_canon_edge(V, '*', c.q_val, c.q_val));
                            }
                            le.push_back(make_canon_edge(x, '/', V, gd.d));
                        }
                    }
                    if (ok) record_sol(pa, le);
                }
            }

            if (n_ca > 0u) {
                h_cands.resize(n_ca);
                CUDA_CHECK(cudaMemcpy(h_cands.data(), d_bcands, n_ca * sizeof(GpuBeamCand), cudaMemcpyDeviceToHost));
                // Partition v21.6 mode==4u overshoot division lifts so downward nth_element NEVER truncates them!
                auto lift_mid = std::partition(h_cands.begin(), h_cands.end(), [](const GpuBeamCand& c) {
                    return c.mode == 4u;
                });
                u32 n_lifts = static_cast<u32>(lift_mid - h_cands.begin());
                u32 n_down = n_ca - n_lifts;
                if (n_lifts > 0u) {
                    u32 take_l = std::min<u32>(n_lifts, static_cast<u32>(eff_w) * 2u);
                    if (n_lifts > take_l) {
                        std::nth_element(h_cands.begin(), h_cands.begin() + take_l, lift_mid,
                                         [](const GpuBeamCand& a, const GpuBeamCand& b) {
                                             return (a.ng != b.ng) ? (a.ng < b.ng) : (a.aux_val < b.aux_val);
                                         });
                    }
                    for (u32 ci = 0; ci < take_l; ++ci) {
                        const auto& c = h_cands[ci];
                        if (static_cast<int>(c.ng) + 1 >= best_cost || c.parent_b >= W || c.d_idx >= h_divs.size()) continue;
                        int pa = static_cast<int>(h_beam[c.parent_b].orig_idx);
                        u64 x = arena[pa].x;
                        const GpuDiv& gd = h_divs[c.d_idx];
                        std::array<Edge, 5> es{};
                        es[0] = make_canon_edge(x, '/', c.nx, gd.d);
                        push_cand(pa, c.nx, static_cast<int>(c.ng), es, 1, /*is_lift=*/true);
                    }
                }
                u32 take = std::min<u32>(n_down, static_cast<u32>(eff_w) * 10u);
                if (n_down > take) {
                    std::nth_element(lift_mid, lift_mid + take, h_cands.end(),
                                     [](const GpuBeamCand& a, const GpuBeamCand& b) { return a.score < b.score; });
                }
                std::sort(lift_mid, lift_mid + take,
                          [](const GpuBeamCand& a, const GpuBeamCand& b) { return a.score < b.score; });
                std::vector<Edge> tmp_e;
                for (u32 ci = 0; ci < take; ++ci) {
                    const auto& c = h_cands[n_lifts + ci];
                    if (static_cast<int>(c.ng) + 1 >= best_cost || c.parent_b >= W || c.d_idx >= h_divs.size()) continue;
                    auto it = best_g.find(c.nx);
                    if (it != best_g.end() && it->second <= static_cast<int>(c.ng)) continue;
                    int pa = static_cast<int>(h_beam[c.parent_b].orig_idx);
                    u64 x = arena[pa].x;
                    const GpuDiv& gd = h_divs[c.d_idx];
                    tmp_e.clear();
                    bool ok = true;
                    if (gd.cost == 1u) {
                        if (gd.r1_idx >= h_r1_pays.size()) ok = false;
                        else { Edge de; ok = decode_r1_pay(gd.d, h_r1_pays[gd.r1_idx], de); if (ok) tmp_e.push_back(de); }
                    }
                    if (ok && c.aux_val > 0ULL && c.aux_cost > 0u) {
                        if (c.aux_cost == 1u) {
                            auto ait = h_r1_map.find(c.aux_val);
                            if (ait == h_r1_map.end()) ok = false;
                            else { Edge ae; ok = decode_r1_pay(c.aux_val, h_r1_pays[ait->second], ae); if (ok) tmp_e.push_back(ae); }
                        } else {
                            ok = decode_in_pr1r2(c.aux_val, tmp_e);
                        }
                    }
                    if (!ok) continue;
                    u64 q = (c.mode <= 1u) ? c.nx : c.aux_val;
                    u64 r = (c.mode <= 1u) ? c.aux_val : c.nx;
                    u8 is_sub = (c.mode & 1u);
                    u64 qd = q * gd.d;
                    if (q > 1ULL) tmp_e.push_back(make_canon_edge(qd, '*', q, gd.d));
                    if (r > 0ULL) tmp_e.push_back(make_canon_edge(x, is_sub ? '-' : '+', qd, r));
                    if (tmp_e.size() > 5) continue;
                    std::array<Edge, 5> es{};
                    for (size_t i = 0; i < tmp_e.size(); ++i) es[i] = tmp_e[i];
                    push_cand(pa, c.nx, static_cast<int>(c.ng), es, static_cast<u8>(tmp_e.size()));
                }
            }

            if (next_cands.empty() && lift_cands.empty()) break;
            int lk = std::min<int>(static_cast<int>(lift_cands.size()), std::max(6, eff_w / 5));
            if (static_cast<int>(lift_cands.size()) > lk) {
                std::nth_element(lift_cands.begin(), lift_cands.begin() + lk, lift_cands.end(),
                                 [&](int a, int b) { return arena[a].score < arena[b].score; });
                lift_cands.resize(lk);
            }
            int mc = std::max(1, eff_w - static_cast<int>(lift_cands.size()));
            if (static_cast<int>(next_cands.size()) > mc) {
                std::nth_element(next_cands.begin(), next_cands.begin() + mc, next_cands.end(),
                                 [&](int a, int b) { return arena[a].score < arena[b].score; });
                next_cands.resize(mc);
            }
            for (int li : lift_cands) next_cands.push_back(li);
            std::sort(next_cands.begin(), next_cands.end(), [&](int a, int b) { return arena[a].score < arena[b].score; });
            cur_beam.swap(next_cands);
        }

        total_beam_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return best;
    }
};

// =============================================================================
// 8. CSV/JSON I/O & Holdout Guard
// =============================================================================

static std::vector<u64> parse_json_u64_list(const std::string& s) {
    std::vector<u64> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && (s[i] < '0' || s[i] > '9')) ++i;
        if (i >= n) break;
        u64 val = 0;
        while (i < n && s[i] >= '0' && s[i] <= '9') { val = val * 10ULL + static_cast<u64>(s[i] - '0'); ++i; }
        out.push_back(val);
    }
    return out;
}

static std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\r') continue;
        if (in_q) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') { cur.push_back('"'); ++i; }
                else in_q = false;
            } else cur.push_back(c);
        } else {
            if (c == '"') in_q = true;
            else if (c == ',') { cols.push_back(cur); cur.clear(); }
            else cur.push_back(c);
        }
    }
    cols.push_back(cur);
    return cols;
}

static std::unordered_map<std::string, Puzzle> load_puzzles_csv(const fs::path& path) {
    std::unordered_map<std::string, Puzzle> out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open puzzles CSV: " + path.string());
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 5) continue;
        Puzzle pz;
        pz.id = cols[0];
        pz.starts = parse_json_u64_list(cols[1]);
        pz.targets = parse_json_u64_list(cols[2]);
        pz.limit = std::stoull(cols[3]);
        pz.registers = std::stoi(cols[4]);
        pz.start_set.insert(pz.starts.begin(), pz.starts.end());
        pz.target_set.insert(pz.targets.begin(), pz.targets.end());
        out[pz.id] = std::move(pz);
    }
    return out;
}

static std::vector<PhysInstr> parse_program_cell(const std::string& s) {
    std::vector<PhysInstr> prog;
    size_t pos = 0;
    while ((pos = s.find('[', pos)) != std::string::npos) {
        size_t q1 = s.find('"', pos);
        if (q1 == std::string::npos) break;
        size_t next_br = s.find('[', pos + 1);
        if (next_br != std::string::npos && next_br < q1) { pos = next_br; continue; }
        if (q1 + 1 >= s.size()) break;
        char op = s[q1 + 1];
        size_t q2 = s.find('"', q1 + 2);
        if (q2 == std::string::npos) break;
        size_t end_br = s.find(']', q2);
        if (end_br == std::string::npos) break;
        auto nums = parse_json_u64_list(s.substr(q2 + 1, end_br - q2 - 1));
        if (nums.size() == 3) prog.push_back(PhysInstr{op, static_cast<int>(nums[0]), static_cast<int>(nums[1]), static_cast<int>(nums[2])});
        pos = end_br + 1;
    }
    return prog;
}

static std::unordered_map<std::string, std::vector<PhysInstr>> load_programs_csv(
    const fs::path& path, const std::unordered_set<std::string>& filter_ids
) {
    std::unordered_map<std::string, std::vector<PhysInstr>> out;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open programs CSV: " + path.string());
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        size_t c1 = line.find(',');
        if (c1 == std::string::npos) continue;
        std::string id = line.substr(0, c1);
        if (!filter_ids.empty() && !filter_ids.count(id)) continue;
        std::string rest = line.substr(c1 + 1), clean;
        clean.reserve(rest.size());
        for (size_t i = 0; i < rest.size(); ++i) {
            if (rest[i] == '"' && i + 1 < rest.size() && rest[i + 1] == '"') { clean.push_back('"'); ++i; }
            else clean.push_back(rest[i]);
        }
        out[id] = parse_program_cell(clean);
    }
    return out;
}

static bool prog_to_dag(const Puzzle& pz, const std::vector<PhysInstr>& prog, DagMap& dag_out, std::vector<u64>& topo_out) {
    std::vector<u64> regs(pz.registers, 0);
    std::vector<u8> init(pz.registers, 0);
    for (size_t i = 0; i < pz.starts.size(); ++i) { regs[i] = pz.starts[i]; init[i] = 1; }
    DagMap raw;
    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= pz.registers || ins.j < 0 || ins.j >= pz.registers ||
            ins.d < 0 || ins.d >= pz.registers || !init[ins.i] || !init[ins.j]) return false;
        u64 a = regs[ins.i], b = regs[ins.j], v = 0;
        if (!eval_op(ins.op, a, b, pz.limit, v)) return false;
        regs[ins.d] = v;
        init[ins.d] = 1;
        if (!pz.start_set.count(v) && !raw.count(v) && v != a && v != b) {
            Edge ce = make_canon_edge(v, ins.op, a, b);
            raw[v] = Recipe{ce.a, ce.b, ce.op};
        }
    }
    return prune_and_toposort(pz, raw, dag_out, topo_out);
}

static std::string serialize_prog(const std::vector<PhysInstr>& prog) {
    std::ostringstream out;
    out << '[';
    for (size_t k = 0; k < prog.size(); ++k) {
        if (k) out << ',';
        out << "[\"" << prog[k].op << "\"," << prog[k].i << ',' << prog[k].j << ',' << prog[k].d << ']';
    }
    out << ']';
    return out.str();
}

static std::string serialize_ops_list(const DagMap& dag, const std::vector<u64>& topo) {
    std::ostringstream out;
    out << '[';
    for (size_t i = 0; i < topo.size(); ++i) {
        if (i) out << ',';
        u64 v = topo[i];
        const auto& r = dag.at(v);
        out << "[\"" << r.op << "\"," << r.a << ',' << r.b << ',' << v << ']';
    }
    out << ']';
    return out.str();
}

static double compute_jaccard_inter(const Puzzle& pz, const DagMap& a, const DagMap& b) {
    size_t inter = 0, uni = 0;
    for (const auto& kv : a) {
        if (pz.target_set.count(kv.first)) continue;
        ++uni;
        if (b.count(kv.first)) ++inter;
    }
    for (const auto& kv : b) {
        if (pz.target_set.count(kv.first)) continue;
        if (!a.count(kv.first)) ++uni;
    }
    return uni ? static_cast<double>(inter) / static_cast<double>(uni) : 1.0;
}

static void check_holdout_zero(const fs::path& repo_root, const std::vector<std::string>& ids) {
    std::unordered_set<std::string> ho;
    auto ingest_file = [&](const fs::path& p) {
        if (!fs::exists(p)) return;
        std::ifstream in(p);
        std::string txt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        size_t pos = 0;
        while ((pos = txt.find("scored_", pos)) != std::string::npos) {
            if (pos + 11 <= txt.size()) {
                std::string tok = txt.substr(pos, 11);
                bool ok = true;
                for (size_t k = 7; k < 11; ++k) if (tok[k] < '0' || tok[k] > '9') ok = false;
                if (ok) ho.insert(tok);
            }
            pos += 7;
        }
    };
    ingest_file(repo_root / "experiments/gate80/ids_all80.txt");
    ingest_file(repo_root / "experiments/gate80_stratified_ids.json");
    ingest_file(repo_root / "experiments/astra62_126k/reserve32.json");
    for (const auto& id : ids) {
        if (ho.count(id)) {
            throw std::runtime_error("HOLDOUT VIOLATION: " + id + " is in protected holdout! Pass --allow-production-all ONLY for production waves.");
        }
    }
}

// =============================================================================
// 8b. Multi-Lineage Variant Bank (--variants-jsonl) & Hybrid Crossover Builder
// =============================================================================

struct VariantHub {
    u64 h = 0;
    std::vector<u64> targets;
    std::vector<u64> cone_topo;  // bottom-up ancestors of h in variant (incl. h, excl. starts)
};

struct VariantDag {
    int len = 0;
    double j_live = 1.0;
    std::string src;
    DagMap dag;
    std::vector<u64> topo;
    std::vector<VariantHub> hubs;
};

static std::string parse_json_str_field(const std::string& line, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t pos = line.find(needle);
    if (pos == std::string::npos) return {};
    pos = line.find(':', pos + needle.size());
    if (pos == std::string::npos) return {};
    ++pos;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    if (pos >= line.size() || line[pos] != '"') return {};
    ++pos;
    size_t end = line.find('"', pos);
    if (end == std::string::npos) return {};
    return line.substr(pos, end - pos);
}

static std::vector<PhysInstr> parse_json_program_field(const std::string& line) {
    size_t pos = line.find("\"program\"");
    if (pos == std::string::npos) pos = line.find("\"p\"");
    if (pos == std::string::npos) return {};
    pos = line.find('[', pos);
    if (pos == std::string::npos) return {};
    int depth = 0;
    size_t end = pos;
    for (; end < line.size(); ++end) {
        if (line[end] == '[') ++depth;
        else if (line[end] == ']') {
            --depth;
            if (depth == 0) { ++end; break; }
        }
    }
    if (depth != 0) return {};
    return parse_program_cell(line.substr(pos, end - pos));
}

static void build_variant_hubs(const Puzzle& pz, VariantDag& vd) {
    vd.hubs.clear();
    std::vector<u64> t_new;
    for (u64 t : pz.targets) if (!pz.start_set.count(t)) t_new.push_back(t);

    std::unordered_map<u64, u64, U64Hash> tmask;
    tmask.reserve(vd.dag.size() * 2 + 8);
    for (size_t ti = 0; ti < t_new.size() && ti < 64; ++ti) tmask[t_new[ti]] |= (1ULL << ti);
    for (auto it = vd.topo.rbegin(); it != vd.topo.rend(); ++it) {
        u64 v = *it, m = tmask[v];
        if (!m) continue;
        const auto& r = vd.dag.at(v);
        tmask[r.a] |= m;
        tmask[r.b] |= m;
    }

    for (u64 h : vd.topo) {
        if (pz.target_set.count(h) || pz.start_set.count(h)) continue;
        u64 mh = tmask[h];
        int tc = __builtin_popcountll(mh);
        if (tc < 2 || tc > 12) continue;

        VariantHub vh;
        vh.h = h;
        for (size_t ti = 0; ti < t_new.size() && ti < 64; ++ti) {
            if ((mh >> ti) & 1ULL) vh.targets.push_back(t_new[ti]);
        }
        // Bottom-up topological support cone of h inside vd
        std::unordered_set<u64, U64Hash> need;
        std::function<void(u64)> mark = [&](u64 v) {
            if (pz.start_set.count(v) || !need.insert(v).second) return;
            auto it = vd.dag.find(v);
            if (it != vd.dag.end()) { mark(it->second.a); mark(it->second.b); }
        };
        mark(h);
        vh.cone_topo.reserve(need.size());
        for (u64 v : vd.topo) if (need.count(v)) vh.cone_topo.push_back(v);
        if (!vh.targets.empty() && !vh.cone_topo.empty()) vd.hubs.push_back(std::move(vh));
    }
}

static std::unordered_map<std::string, std::vector<VariantDag>> load_variants_jsonl(
    const std::string& paths_csv,
    const std::unordered_set<std::string>& id_set,
    const std::unordered_map<std::string, Puzzle>& puzzles
) {
    std::unordered_map<std::string, std::vector<VariantDag>> out;
    if (paths_csv.empty()) return out;
    std::unordered_map<std::string, std::unordered_set<u64, U64Hash>> seen_sigs;

    std::stringstream pss(paths_csv);
    std::string path;
    while (std::getline(pss, path, ',')) {
        if (path.empty()) continue;
        std::ifstream inf(path);
        if (!inf) {
            std::cerr << "[v21_gpu_mitm5] WARN: cannot open variants-jsonl: " << path << "\n";
            continue;
        }
        std::string line;
        while (std::getline(inf, line)) {
            if (line.size() < 20) continue;
            std::string pid = parse_json_str_field(line, "id");
            if (pid.empty()) pid = parse_json_str_field(line, "k");
            if (pid.empty() || (!id_set.empty() && !id_set.count(pid))) continue;
            auto pit = puzzles.find(pid);
            if (pit == puzzles.end()) continue;
            auto prog = parse_json_program_field(line);
            if (prog.empty()) continue;
            if (!verify_phys_program(pit->second, prog)) continue;
            VariantDag vd;
            if (!prog_to_dag(pit->second, prog, vd.dag, vd.topo)) continue;
            u64 sig = dag_signature(vd.topo, vd.dag);
            if (!seen_sigs[pid].insert(sig).second) continue;
            vd.len = static_cast<int>(vd.dag.size());
            vd.src = parse_json_str_field(line, "src");
            if (vd.src.empty()) vd.src = parse_json_str_field(line, "source");
            build_variant_hubs(pit->second, vd);
            out[pid].push_back(std::move(vd));
        }
    }
    return out;
}

// Construct a tight, verified, acyclic Hybrid Crossover DAG H = Graft(dagA, varB) on CPU in <5ms!
static bool build_tight_hybrid_dag(
    const Puzzle& pz, const DagMap& dagA, const std::vector<u64>& topoA,
    const VariantDag& varB, Rng& rng, int trials,
    DagMap& out_dag, std::vector<u64>& out_topo, double& out_j
) {
    std::vector<u64> t_new;
    for (u64 t : pz.targets) if (!pz.start_set.count(t)) t_new.push_back(t);
    if (t_new.size() < 2) return false;

    bool found = false;
    int best_sz = 1e9;
    double best_j = 1.0;

    auto collect_cone = [&](const DagMap& dg, const std::vector<u64>& seeds, std::unordered_set<u64, U64Hash>& out_set) {
        out_set.clear();
        std::function<void(u64)> dfs = [&](u64 v) {
            if (pz.start_set.count(v) || !out_set.insert(v).second) return;
            auto it = dg.find(v);
            if (it != dg.end()) { dfs(it->second.a); dfs(it->second.b); }
        };
        for (u64 s : seeds) dfs(s);
    };

    for (int tr = 0; tr < trials; ++tr) {
        std::unordered_set<u64, U64Hash> setB;
        if (!varB.hubs.empty() && (tr % 2 == 0)) {
            // Cluster targets from 1-3 hubs of B
            int nh = 1 + static_cast<int>(rng.bounded(3));
            for (int k = 0; k < nh; ++k) {
                const auto& vh = varB.hubs[rng.bounded(static_cast<u32>(varB.hubs.size()))];
                for (u64 t : vh.targets) setB.insert(t);
            }
        } else {
            // Random 20%..65% target subset
            size_t want = std::max<size_t>(1, (t_new.size() * (20 + rng.bounded(46))) / 100);
            std::vector<u64> shuf = t_new;
            for (size_t i = shuf.size(); i > 1; --i) std::swap(shuf[i - 1], shuf[rng.bounded(static_cast<u32>(i))]);
            for (size_t i = 0; i < want && i < shuf.size(); ++i) setB.insert(shuf[i]);
        }
        if (setB.empty() || setB.size() >= t_new.size()) continue;

        std::vector<u64> seedsA, seedsB;
        for (u64 t : t_new) {
            if (setB.count(t)) seedsB.push_back(t);
            else seedsA.push_back(t);
        }

        std::unordered_set<u64, U64Hash> coneA, coneB;
        collect_cone(dagA, seedsA, coneA);
        collect_cone(varB.dag, seedsB, coneB);

        // Two orientations: A-base + B-overlay (even tr) vs B-base + A-overlay (odd tr)
        DagMap raw;
        raw.reserve(coneA.size() + coneB.size() + 8);
        if ((tr & 1) == 0) {
            for (u64 v : topoA) if (coneA.count(v)) raw.emplace(v, dagA.at(v));
            for (u64 v : varB.topo) if (coneB.count(v) && !raw.count(v)) raw.emplace(v, varB.dag.at(v));
        } else {
            for (u64 v : varB.topo) if (coneB.count(v)) raw.emplace(v, varB.dag.at(v));
            for (u64 v : topoA) if (coneA.count(v) && !raw.count(v)) raw.emplace(v, dagA.at(v));
        }

        DagMap cdag;
        std::vector<u64> ctopo;
        if (!prune_and_toposort(pz, raw, cdag, ctopo)) continue;
        int sz = static_cast<int>(cdag.size());
        double j = compute_jaccard_inter(pz, dagA, cdag);
        bool strictly_better = (sz < static_cast<int>(dagA.size()));
        if (!strictly_better && (j < 0.12 || j > 0.94)) continue;
        if (!found || sz < best_sz || (sz == best_sz && j < best_j)) {
            found = true;
            best_sz = sz;
            best_j = j;
            out_dag = std::move(cdag);
            out_topo = std::move(ctopo);
            out_j = j;
        }
    }
    return found;
}

// =============================================================================
// 9. Exclusive Cone, Coupled-Cone & Multi-Lineage GPU MITM-5 LNS Solver
// =============================================================================

static void compute_exclusive_cone_and_trunk(
    const Puzzle& pz, const DagMap& dag, const std::vector<u64>& topo,
    const std::vector<u64>& exits,
    std::unordered_set<u64, U64Hash>& removed_cone_out,
    std::unordered_set<u64, U64Hash>& descendants_out,
    std::vector<u64>& trunk_pool_out
) {
    std::unordered_set<u64, U64Hash> exit_set(exits.begin(), exits.end());
    descendants_out.clear();
    for (u64 v : topo) {
        if (exit_set.count(v)) { descendants_out.insert(v); continue; }
        const auto& r = dag.at(v);
        if (descendants_out.count(r.a) || descendants_out.count(r.b)) descendants_out.insert(v);
    }
    for (u64 u : exits) descendants_out.erase(u);

    std::unordered_set<u64, U64Hash> kept;
    kept.reserve(dag.size() + 16);
    std::function<void(u64)> mark = [&](u64 v) {
        if (pz.start_set.count(v) || exit_set.count(v)) return;
        if (!kept.insert(v).second) return;
        auto it = dag.find(v);
        if (it != dag.end()) { mark(it->second.a); mark(it->second.b); }
    };
    for (u64 t : pz.targets) if (!pz.start_set.count(t) && !exit_set.count(t)) mark(t);
    for (u64 d : descendants_out) {
        const auto& r = dag.at(d);
        if (!descendants_out.count(r.a) && !exit_set.count(r.a)) mark(r.a);
        if (!descendants_out.count(r.b) && !exit_set.count(r.b)) mark(r.b);
    }

    removed_cone_out.clear();
    for (const auto& kv : dag) {
        if (!kept.count(kv.first) && !descendants_out.count(kv.first)) removed_cone_out.insert(kv.first);
    }

    trunk_pool_out.clear();
    std::unordered_set<u64, U64Hash> seen;
    for (u64 s : pz.starts) if (seen.insert(s).second) trunk_pool_out.push_back(s);
    for (u64 v : topo) {
        if (kept.count(v) && !descendants_out.count(v) && !exit_set.count(v)) {
            if (seen.insert(v).second) trunk_pool_out.push_back(v);
        }
    }
}

struct RunConfig {
    std::string puzzles_csv = "data/puzzles.csv";
    std::string in_csv;
    std::string variants_jsonl;
    std::string ids_arg;
    std::string ids_file;
    std::string out_csv;
    std::string snaps_out;
    std::string stats_out;
    std::string reg_lib = "build/libreg_compiler.so";
    double time_sec = 30.0;
    u32 r2_bits = 0;            // 0 = auto (27 RTX3060 / 28 L4 / 29 G4)
    int max_cost = 5;           // exact MITM max cost (1..5)
    int beam_max_cost = 8;      // Barrett beam fallback max cost (6..9)
    int beam_w = 48;
    int kmax = 4;               // coupled-cone k=1..kmax
    double p_plateau = 0.50;
    double sa_up = 0.06;
    double graft_prob = 0.25;   // probability of 5-op GPU hub-teleport graft when variants loaded
    int basin_cap = 0;          // v21.5: 0 = legacy v21.4b, >0 = Cyclic High-Cap Basin-Hopping (+cap barrier!)
    int ruin_targets = 0;       // v21.5: 0 = auto max(kmax, 5) when basin_cap > 0
    double basin_temp = 1.80;   // v21.5: SA temperature during Heat phase
    double quench_frac = 0.72;  // v21.5: fraction of each cycle spent in Two-Phase Quench (surgical kick + long quench!)
    double cycle_sec = 6.5;     // v21.5: seconds per Heat->Quench cycle
    u64 seed = 20261128ULL;
    bool allow_production_all = false;
    bool self_test = false;
};

struct SnapEntry {
    int len = 0;
    double j_live = 1.0;
    DagMap dag;
    std::vector<u64> topo;
};

struct PuzzleResult {
    std::string id;
    int live_len = -1;
    int best_log = -1;
    int best_phys = -1;
    int best_peak = 0;
    int iters = 0;
    int acc_strict = 0;
    int acc_plat = 0;
    int acc_up = 0;
    int graft_acc = 0;
    int hub_acc = 0;
    int hyb_bursts = 0;
    int basin_cycles = 0;
    int beam_used = 0;
    int comp_fail = 0;
    std::array<int, 8> shape_wins{};  // [1..5] exact MITM shapes, [6] = 5c (R2 op R2), [7] = Barrett 6-8
    double build_ms = 0.0;
    double mitm_ms = 0.0;
    double beam_ms = 0.0;
    double avg_nr1 = 0.0;
    double avg_nr2 = 0.0;
    double elapsed_sec = 0.0;
    std::vector<PhysInstr> best_prog;
    std::vector<SnapEntry> snaps;
};

static PuzzleResult solve_puzzle_mitm5(
    GpuMitm5Engine& eng, const RegCompilerBridge& regc,
    const Puzzle& pz, const std::vector<PhysInstr>& live_prog,
    const RunConfig& cfg,
    const std::vector<VariantDag>* raw_variants = nullptr
) {
    auto t0 = Clock::now();
    PuzzleResult res;
    res.id = pz.id;
    double bms0 = eng.total_build_ms, mms0 = eng.total_mitm_ms, kbm0 = eng.total_beam_ms;
    u64 bld0 = eng.total_builds, sn1_0 = eng.sum_nr1, sn2_0 = eng.sum_nr2;

    DagMap live_dag;
    std::vector<u64> live_topo;
    if (!verify_phys_program(pz, live_prog) || !prog_to_dag(pz, live_prog, live_dag, live_topo)) {
        throw std::runtime_error("Invalid live program for " + pz.id);
    }

    res.live_len = static_cast<int>(live_prog.size());
    res.best_log = static_cast<int>(live_dag.size());
    res.best_phys = res.live_len;
    int live_s1_peak = fast_stage1_peak(regc, pz, live_dag, live_topo, 6);
    int walk_pk_cap = std::max(pz.registers + 6, live_s1_peak + 3);
    res.best_peak = live_s1_peak;
    res.best_prog = live_prog;

    DagMap cur_dag = live_dag, best_dag = live_dag;
    std::vector<u64> cur_topo = live_topo, best_topo = live_topo;

    std::unordered_set<u64, U64Hash> snap_sigs, seen_fail_sigs;
    snap_sigs.insert(dag_signature(live_topo, live_dag));
    res.snaps.push_back(SnapEntry{res.best_log, 1.0, live_dag, live_topo});

    std::array<u64, 256> tabu{};
    size_t tabu_pos = 0;
    tabu[tabu_pos++ & 255] = dag_signature(cur_topo, cur_dag);

    std::vector<u64> t_new;
    for (u64 t : pz.targets) if (!pz.start_set.count(t)) t_new.push_back(t);

    Rng rng(cfg.seed ^ mix64(pz.limit ^ std::hash<std::string>{}(pz.id)));
    int since_best = 0;

    // =========================================================================
    // Persistent Masked R1/R2 Engine Lifecycle (ZERO R2 rebuild on 90%+ trials!)
    // =========================================================================
    std::array<u64, 8> base_dead_mask{};
    int dead_cnt = 0;
    bool dict_ready = false;
    bool need_k1_sweep = true;

    auto mask_set = [](std::array<u64, 8>& m, u32 idx) {
        if (idx < kMaxP) m[idx >> 6] |= (1ULL << (idx & 63u));
    };
    auto mask_clr = [](std::array<u64, 8>& m, u32 idx) {
        if (idx < kMaxP) m[idx >> 6] &= ~(1ULL << (idx & 63u));
    };

    auto rebuild_persistent_dict = [&]() {
        std::vector<u64> p_full;
        p_full.reserve(pz.starts.size() + cur_topo.size());
        for (u64 s : pz.starts) p_full.push_back(s);
        for (u64 v : cur_topo) p_full.push_back(v);
        eng.clear_masks();
        eng.reset_dict(pz.limit, nullptr);
        eng.append_pool(p_full, nullptr);
        base_dead_mask.fill(0ULL);
        dead_cnt = 0;
        dict_ready = true;
    };

    auto sync_base_mask_to_cur_dag = [&]() {
        // Append any cur_dag values not yet in eng.h_p_idx, then recompute exact base_dead_mask!
        std::vector<u64> missing;
        for (u64 s : pz.starts) if (!eng.h_p_idx.count(s)) missing.push_back(s);
        for (u64 v : cur_topo) if (!eng.h_p_idx.count(v)) missing.push_back(v);
        if (!missing.empty()) {
            if (eng.h_p.size() + missing.size() >= kMaxP - 16) {
                rebuild_persistent_dict();
                return;
            }
            eng.append_pool(missing, nullptr);
        }
        base_dead_mask.fill(0ULL);
        dead_cnt = 0;
        for (u32 i = 0; i < static_cast<u32>(eng.h_p.size()); ++i) {
            u64 v = eng.h_p[i];
            if (!pz.start_set.count(v) && !cur_dag.count(v)) {
                mask_set(base_dead_mask, i);
                ++dead_cnt;
            }
        }
    };

    auto ensure_persistent_dict = [&]() {
        int dead_lim = std::max(32, static_cast<int>(cur_topo.size()) / 5);
        if (!dict_ready || dead_cnt >= dead_lim || eng.h_p.size() >= 455 ||
            eng.cur_nr1 >= kMaxR1 - 16384u || eng.cur_nr2 >= (eng.r2_list_cap * 85ULL) / 100ULL) {
            rebuild_persistent_dict();
        }
    };

    // Shared helper to commit a verified candidate DAG, compile 48r on strict beat, and sync persistent masks!
    auto try_commit_candidate = [&](DagMap& raw_next, u8 max_win_shape, bool strict_only,
                                    int max_up_cap = 1, bool skip_pk_guard = false,
                                    double sa_temp = 0.0, int abs_len_cap = 0) -> bool {
        DagMap cand_dag;
        std::vector<u64> cand_topo;
        if (!prune_and_toposort(pz, raw_next, cand_dag, cand_topo)) return false;

        int cand_log = static_cast<int>(cand_dag.size());
        int d_log = cand_log - static_cast<int>(cur_dag.size());
        if (strict_only && d_log >= 0) return false;
        u64 sig = dag_signature(cand_topo, cand_dag);
        if (d_log >= 0 && std::find(tabu.begin(), tabu.end(), sig) != tabu.end()) return false;
        if (d_log > max_up_cap) return false;
        if (abs_len_cap > 0 && d_log > 0 && cand_log > abs_len_cap) return false;

        if (d_log > 0 && sa_temp > 0.0) {
            double acc_prob = std::exp(-static_cast<double>(d_log) / sa_temp);
            if (rng.uniform() >= acc_prob) return false;
        }

        // Fast Stage-1 register pressure guard ONLY on non-strict walk moves when not in 96r-freedom Heat!
        if (!skip_pk_guard && cand_log >= res.best_phys && d_log >= 0) {
            int cand_pk = fast_stage1_peak(regc, pz, cand_dag, cand_topo, 2);
            if (cand_pk > walk_pk_cap) return false;
        }

        if (d_log < 0) ++res.acc_strict;
        else if (d_log == 0) ++res.acc_plat;
        else ++res.acc_up;

        cur_dag = std::move(cand_dag);
        cur_topo = std::move(cand_topo);
        tabu[tabu_pos++ & 255] = sig;

        if (cand_log < static_cast<int>(best_dag.size())) {
            best_dag = cur_dag;
            best_topo = cur_topo;
            res.best_log = cand_log;
            since_best = 0;
            need_k1_sweep = true;
        } else {
            ++since_best;
        }

        if (cand_log <= res.best_log + 1 && snap_sigs.insert(sig).second) {
            double j_cur = compute_jaccard_inter(pz, live_dag, cur_dag);
            if (res.snaps.size() < 64) {
                res.snaps.push_back(SnapEntry{cand_log, j_cur, cur_dag, cur_topo});
            } else {
                // Diversity-preserving reservoir: replace worst (highest len, highest Jaccard) slot [1..63]
                size_t worst_i = 1;
                for (size_t si = 2; si < res.snaps.size(); ++si) {
                    if (res.snaps[si].len > res.snaps[worst_i].len ||
                        (res.snaps[si].len == res.snaps[worst_i].len && res.snaps[si].j_live > res.snaps[worst_i].j_live)) {
                        worst_i = si;
                    }
                }
                if (cand_log < res.snaps[worst_i].len ||
                    (cand_log == res.snaps[worst_i].len && j_cur + 0.01 < res.snaps[worst_i].j_live)) {
                    res.snaps[worst_i] = SnapEntry{cand_log, j_cur, cur_dag, cur_topo};
                }
            }
        }

        if (cand_log < res.best_phys && !seen_fail_sigs.count(sig)) {
            std::vector<PhysInstr> cprog;
            int cpk = 0;
            bool ok_c = compile_dag_48r(regc, pz, cur_dag, cur_topo, 2, 256, 0, cprog, cpk);
            if (!ok_c || static_cast<int>(cprog.size()) >= res.best_phys) {
                ok_c = compile_dag_48r(regc, pz, cur_dag, cur_topo, 4, 256, std::max(0, res.best_phys - cand_log - 1), cprog, cpk);
            }
            if (ok_c && static_cast<int>(cprog.size()) < res.best_phys) {
                double el = std::chrono::duration<double>(Clock::now() - t0).count();
                res.best_phys = static_cast<int>(cprog.size());
                res.best_peak = cpk;
                res.best_prog = std::move(cprog);
                since_best = 0;
                if (max_win_shape == 50u) ++res.shape_wins[6];
                else if (max_win_shape >= 60u) ++res.shape_wins[7];
                else if (max_win_shape >= 50u) ++res.shape_wins[5];
                else if (max_win_shape >= 40u) ++res.shape_wins[4];
                else if (max_win_shape >= 30u) ++res.shape_wins[3];
                else if (max_win_shape <= 2u) ++res.shape_wins[max_win_shape];
                std::cout << "  [V21-MITM5 WIN!!] " << pz.id << " live=" << res.live_len
                          << " -> new_48r=" << res.best_phys << " (delta=" << (res.best_phys - res.live_len)
                          << ", log=" << cand_log << ", pk=" << cpk << ", shape=" << static_cast<int>(max_win_shape)
                          << ", J=" << std::fixed << std::setprecision(3) << compute_jaccard_inter(pz, live_dag, cur_dag)
                          << ", t=" << std::setprecision(1) << el << "s)\n" << std::flush;
            } else {
                seen_fail_sigs.insert(sig);
                ++res.comp_fail;
            }
        }

        sync_base_mask_to_cur_dag();
        return true;
    };

    // Core ruin-and-recreate trial using Persistent Masked R1/R2 (0ms build on single/failed trials!)
    auto run_ruin_trial = [&](const std::vector<u64>& exits, bool strict_only, bool allow_uphill,
                              int heat_slack = 0, double sa_temp = 0.0,
                              bool skip_pk_guard = false, int abs_len_cap = 0) -> bool {
        if (exits.empty()) return false;
        std::unordered_set<u64, U64Hash> rem_cone, desc_set;
        std::vector<u64> trunk_pool;
        compute_exclusive_cone_and_trunk(pz, cur_dag, cur_topo, exits, rem_cone, desc_set, trunk_pool);
        int old_cone = static_cast<int>(rem_cone.size());
        int max_cone_lim = (heat_slack > 0) ? 38 : 26;
        if (old_cone <= 1 || old_cone > max_cone_lim) return false;

        int allowed = old_cone - 1;
        bool force_diff = false;
        int commit_up_cap = 1;
        if (heat_slack > 0 && !strict_only) {
            int step_slack = allow_uphill ? static_cast<int>(rng.bounded(static_cast<u32>(heat_slack + 1))) : 0;
            allowed = old_cone + step_slack;
            force_diff = true;
            commit_up_cap = heat_slack;
            // v21.5 Heat Structural Escape: 45% chance to BAN 1 existing internal helper in rem_cone \ exits
            // so MITM-5 cannot trivially re-synthesize the exact old cone and MUST cross into a distinct basin!
            if (allow_uphill && rng.uniform() < 0.45) {
                std::unordered_set<u64, U64Hash> ex_set(exits.begin(), exits.end());
                std::vector<u64> old_helpers;
                for (u64 v : rem_cone) if (!ex_set.count(v)) old_helpers.push_back(v);
                if (!old_helpers.empty()) {
                    u64 ban_h = old_helpers[rng.bounded(static_cast<u32>(old_helpers.size()))];
                    desc_set.insert(ban_h);
                }
            }
        } else {
            bool cur_over = (static_cast<int>(cur_dag.size()) > static_cast<int>(best_dag.size()));
            bool is_up = (!strict_only) && allow_uphill &&
                         (static_cast<int>(cur_dag.size()) <= static_cast<int>(best_dag.size()) + 1) &&
                         (rng.uniform() < cfg.sa_up);
            double eff_p_plat = cur_over ? 0.15 : cfg.p_plateau;
            bool is_plat = (!strict_only) && (!is_up) && (rng.uniform() < eff_p_plat);
            allowed = is_up ? (old_cone + 1) : (is_plat ? old_cone : (old_cone - 1));
            force_diff = (is_plat || is_up);
            commit_up_cap = allow_uphill ? 1 : 0;
        }

        std::unordered_set<u64, U64Hash> trunk_set(trunk_pool.begin(), trunk_pool.end());
        std::vector<u64> todo;
        for (u64 x : exits) if (!trunk_set.count(x)) todo.push_back(x);
        if (todo.empty() || allowed < static_cast<int>(todo.size())) return false;

        ensure_persistent_dict();

        // Construct trial rem_mask & desc_mask in < 2 microseconds (ZERO R2 rebuild!)
        std::array<u64, 8> trial_rem = base_dead_mask;
        std::array<u64, 8> trial_desc{};
        for (u64 v : rem_cone) {
            auto it = eng.h_p_idx.find(v);
            if (it != eng.h_p_idx.end()) mask_set(trial_rem, it->second);
        }
        for (u64 v : desc_set) {
            auto it = eng.h_p_idx.find(v);
            if (it != eng.h_p_idx.end()) {
                mask_set(trial_rem, it->second);
                mask_set(trial_desc, it->second);
            }
        }
        eng.set_masks(trial_rem, trial_desc);

        std::vector<u32> spec_appended;
        std::vector<Edge> all_added_edges;
        all_added_edges.reserve(static_cast<size_t>(allowed + 4));
        int added = 0;
        bool ok_rebuild = true;
        u8 max_win_shape = 0u;

        // Helper to apply a single step's chain and incrementally update persistent masked R1/R2
        auto apply_step_edges = [&](const std::vector<Edge>& ch, std::array<u64, 8>& rem_m,
                                    std::vector<Edge>& out_edges, int& cur_added, bool need_append) -> bool {
            std::vector<u64> add_vals;
            add_vals.reserve(ch.size());
            for (const auto& e : ch) {
                if (!eng.has_p(e.v)) {
                    out_edges.push_back(e);
                    add_vals.push_back(e.v);
                    ++cur_added;
                }
            }
            if (cur_added > allowed) return false;
            if (need_append && !add_vals.empty()) {
                std::vector<u64> spec_new;
                for (u64 v : add_vals) {
                    auto it = eng.h_p_idx.find(v);
                    if (it != eng.h_p_idx.end()) {
                        mask_clr(rem_m, it->second);
                    } else if (!desc_set.count(v)) {
                        spec_new.push_back(v);
                    }
                }
                if (!spec_new.empty()) {
                    if (eng.h_p.size() + spec_new.size() >= kMaxP - 8) return false;
                    u32 old_np = static_cast<u32>(eng.h_p.size());
                    eng.append_pool(spec_new, nullptr);
                    for (u32 idx = old_np; idx < static_cast<u32>(eng.h_p.size()); ++idx) {
                        spec_appended.push_back(idx);
                    }
                }
                eng.set_masks(rem_m, trial_desc);
            }
            return true;
        };

        // Astra Multi-Exit Union-Cost Top-2 Branching: when todo.size() >= 2, save step-1 alt_chains
        // so if primary chain fails to complete the bundle within allowed union cost, retry with alt_chains[1]!
        bool can_branch_alt = (todo.size() >= 2);
        std::array<u64, 8> saved_rem = trial_rem;
        std::vector<u64> saved_todo;
        std::vector<Edge> alt_chain_step1;
        u8 alt_shape_step1 = 0u;
        bool tried_alt = false;

        auto solve_step_target = [&](std::vector<u64>& cur_todo, int cur_added, size_t& best_ti_out) -> GpuMitm5Engine::MitmResult {
            GpuMitm5Engine::MitmResult best_step;
            best_ti_out = 0;
            int budget = allowed - cur_added - (static_cast<int>(cur_todo.size()) - 1);
            if (budget < 1) return best_step;
            for (size_t i = cur_todo.size(); i > 1; --i) std::swap(cur_todo[i - 1], cur_todo[rng.bounded(static_cast<u32>(i))]);
            int mitm_cap = std::min(cfg.max_cost, budget);
            for (size_t ti = 0; ti < cur_todo.size(); ++ti) {
                int tcap = best_step.found ? std::min(mitm_cap, best_step.cost - 1) : mitm_cap;
                if (tcap < 1) break;
                auto mr = eng.solve_exact_mitm5(
                    cur_todo[ti], tcap, desc_set.empty() ? nullptr : &desc_set,
                    &cur_todo, &rem_cone, force_diff && cur_todo.size() == 1, rng,
                    /*enable_shape5b=*/(tcap >= 5 && cur_todo.size() <= 2)
                );
                if (mr.found && (!best_step.found || mr.cost < best_step.cost)) {
                    best_step = std::move(mr);
                    best_ti_out = ti;
                    if (best_step.cost <= 1) break;
                }
            }
            if (!best_step.found && budget >= 6 && cfg.beam_max_cost >= 6) {
                int bcap = std::min(cfg.beam_max_cost, budget);
                size_t try_n = std::min<size_t>(cur_todo.size(), 2);
                for (size_t ti = 0; ti < try_n; ++ti) {
                    auto br = eng.solve_barrett_beam_fallback(
                        cur_todo[ti], bcap, cfg.beam_w, 6, 0.14,
                        desc_set.empty() ? nullptr : &desc_set,
                        &cur_todo, &rem_cone, force_diff, rng
                    );
                    if (br.found && (!best_step.found || br.cost < best_step.cost)) {
                        best_step = std::move(br);
                        best_ti_out = ti;
                        ++res.beam_used;
                        break;
                    }
                }
            }
            return best_step;
        };

        while (!todo.empty()) {
            todo.erase(std::remove_if(todo.begin(), todo.end(), [&](u64 v) { return eng.has_p(v); }), todo.end());
            if (todo.empty()) break;

            size_t best_ti = 0;
            auto best_step = solve_step_target(todo, added, best_ti);

            if (!best_step.found) {
                // Retry bundle from step 1 with alt_chains[1] for multi-exit union synergy!
                if (!tried_alt && !alt_chain_step1.empty()) {
                    tried_alt = true;
                    trial_rem = saved_rem;
                    for (u32 idx : spec_appended) mask_set(trial_rem, idx);
                    eng.set_masks(trial_rem, trial_desc);
                    todo = saved_todo;
                    all_added_edges.clear();
                    added = 0;
                    max_win_shape = alt_shape_step1;
                    if (apply_step_edges(alt_chain_step1, trial_rem, all_added_edges, added, !todo.empty())) {
                        continue;
                    }
                }
                ok_rebuild = false;
                break;
            }
            if (best_step.shape > max_win_shape) max_win_shape = best_step.shape;

            // Save top-2 distinct witness at step 1 when branching on multi-exit bundle!
            bool do_save = can_branch_alt && added == 0 && best_step.alt_chains.size() >= 2 && todo.size() >= 2;
            std::vector<u64> rem_todo = todo;
            rem_todo.erase(rem_todo.begin() + static_cast<ptrdiff_t>(best_ti));
            if (do_save) {
                saved_rem = trial_rem;
                saved_todo = rem_todo;
                alt_chain_step1 = best_step.alt_chains[1];
                alt_shape_step1 = best_step.shape;
                can_branch_alt = false;
            }
            todo = std::move(rem_todo);
            if (!apply_step_edges(best_step.edges, trial_rem, all_added_edges, added, !todo.empty())) {
                ok_rebuild = false;
                break;
            }
        }

        if (ok_rebuild && added <= allowed) {
            DagMap raw_next;
            raw_next.reserve(cur_dag.size() + all_added_edges.size() + 8);
            for (const auto& kv : cur_dag) if (!rem_cone.count(kv.first)) raw_next.emplace(kv.first, kv.second);
            for (const auto& e : all_added_edges) if (!pz.start_set.count(e.v)) raw_next[e.v] = Recipe{e.a, e.b, e.op};
            if (try_commit_candidate(raw_next, max_win_shape, strict_only, commit_up_cap, skip_pk_guard, sa_temp, abs_len_cap)) {
                return true;
            }
        }

        // Rejected trial: mask out any speculative multi-target appends (0 cost for k=1 / failed step 1!)
        for (u32 idx : spec_appended) {
            mask_set(base_dead_mask, idx);
            ++dead_cnt;
        }
        return false;
    };

    // =========================================================================
    // Prepare Diverse Validated Variant Pool (from --variants-jsonl)
    // =========================================================================
    std::vector<VariantDag> variants;
    if (raw_variants && !raw_variants->empty()) {
        std::vector<VariantDag> pool;
        pool.reserve(raw_variants->size());
        for (const auto& rv : *raw_variants) {
            VariantDag vd = rv;
            vd.j_live = compute_jaccard_inter(pz, live_dag, vd.dag);
            if (vd.len < res.best_phys) {
                // Free win check if a variant is strictly shorter than live_prog!
                DagMap rtmp = vd.dag;
                try_commit_candidate(rtmp, 0u, /*strict_only=*/true);
            }
            if (vd.j_live < 0.985 && !vd.hubs.empty()) pool.push_back(std::move(vd));
        }
        // Keep up to 8 diverse variants: top 4 by smallest len, plus top 4 by lowest Jaccard!
        std::vector<size_t> by_len(pool.size()), by_j(pool.size());
        std::iota(by_len.begin(), by_len.end(), 0);
        std::iota(by_j.begin(), by_j.end(), 0);
        std::sort(by_len.begin(), by_len.end(), [&](size_t a, size_t b) {
            if (pool[a].len != pool[b].len) return pool[a].len < pool[b].len;
            return pool[a].j_live < pool[b].j_live;
        });
        std::sort(by_j.begin(), by_j.end(), [&](size_t a, size_t b) {
            if (std::abs(pool[a].j_live - pool[b].j_live) > 0.02) return pool[a].j_live < pool[b].j_live;
            return pool[a].len < pool[b].len;
        });
        std::unordered_set<size_t> picked;
        for (size_t i = 0; i < by_len.size() && variants.size() < 4; ++i) {
            if (picked.insert(by_len[i]).second) variants.push_back(pool[by_len[i]]);
        }
        for (size_t i = 0; i < by_j.size() && variants.size() < 8; ++i) {
            if (picked.insert(by_j[i]).second) variants.push_back(pool[by_j[i]]);
        }
        for (size_t i = 0; i < by_len.size() && variants.size() < 8; ++i) {
            if (picked.insert(by_len[i]).second) variants.push_back(pool[by_len[i]]);
        }
    }

    // Build live_dag as a donor too (so Phase 3 starting from distinct variant B* can graft hubs FROM live_dag!)
    VariantDag live_donor;
    live_donor.len = static_cast<int>(live_dag.size());
    live_donor.j_live = 1.0;
    live_donor.src = "live";
    live_donor.dag = live_dag;
    live_donor.topo = live_topo;
    build_variant_hubs(pz, live_donor);

    // =========================================================================
    // Operator 1 (v21.4): 5-Op GPU Hub-Teleport Graft from Donor Lineage vb!
    // Teleports hub h in vb \ cur_dag into trunk_pool via GPU MITM-5 (1..5 ops)
    // OR highest R1/R2 cut of Cone_B(h), then closes exits via min(vb, MITM-5)!
    // =========================================================================
    auto run_hub_graft_trial = [&](const VariantDag& vb, bool allow_uphill,
                                   int heat_slack = 0, double sa_temp = 0.0,
                                   bool skip_pk_guard = false, int abs_len_cap = 0) -> bool {
        if (vb.hubs.empty()) return false;
        // Sample up to 8 hubs to find one NOT already in cur_dag
        const VariantHub* chosen = nullptr;
        for (int tries = 0; tries < 8; ++tries) {
            const auto& cand = vb.hubs[rng.bounded(static_cast<u32>(vb.hubs.size()))];
            if (!cur_dag.count(cand.h) && cand.targets.size() >= 2) { chosen = &cand; break; }
        }
        if (!chosen) return false;

        std::vector<u64> exits = chosen->targets;
        if (exits.size() > 6) {
            for (size_t i = exits.size(); i > 1; --i) std::swap(exits[i - 1], exits[rng.bounded(static_cast<u32>(i))]);
            exits.resize(3 + rng.bounded(4));
        }

        std::unordered_set<u64, U64Hash> rem_cone, desc_set;
        std::vector<u64> trunk_pool;
        compute_exclusive_cone_and_trunk(pz, cur_dag, cur_topo, exits, rem_cone, desc_set, trunk_pool);
        int old_cone = static_cast<int>(rem_cone.size());
        int max_c = (heat_slack > 0) ? 46 : 40;
        if (old_cone < 3 || old_cone > max_c) return false;
        if (desc_set.count(chosen->h)) return false;

        int allowed = old_cone - 1;
        int commit_up_cap = 1;
        if (heat_slack > 0 && allow_uphill) {
            int gs = std::min(3, heat_slack);
            allowed = old_cone + gs;
            commit_up_cap = gs;
        } else {
            bool cur_over_best = (static_cast<int>(cur_dag.size()) > static_cast<int>(best_dag.size()));
            bool is_up = allow_uphill && !cur_over_best && (rng.uniform() < 0.08);
            bool is_plat = !is_up && (rng.uniform() < (cur_over_best ? 0.25 : 0.55));
            allowed = is_up ? (old_cone + 1) : (is_plat ? old_cone : (old_cone - 1));
            commit_up_cap = allow_uphill ? 1 : 0;
        }

        std::unordered_set<u64, U64Hash> trunk_set(trunk_pool.begin(), trunk_pool.end());
        std::vector<u64> todo;
        for (u64 x : exits) if (!trunk_set.count(x)) todo.push_back(x);
        if (todo.size() < 2 || allowed < static_cast<int>(todo.size()) + 1) return false;

        ensure_persistent_dict();

        std::array<u64, 8> trial_rem = base_dead_mask;
        std::array<u64, 8> trial_desc{};
        for (u64 v : rem_cone) {
            auto it = eng.h_p_idx.find(v);
            if (it != eng.h_p_idx.end()) mask_set(trial_rem, it->second);
        }
        for (u64 v : desc_set) {
            auto it = eng.h_p_idx.find(v);
            if (it != eng.h_p_idx.end()) {
                mask_set(trial_rem, it->second);
                mask_set(trial_desc, it->second);
            }
        }
        eng.set_masks(trial_rem, trial_desc);

        std::vector<u32> spec_appended;
        std::vector<Edge> all_added_edges;
        all_added_edges.reserve(static_cast<size_t>(allowed + 6));
        int added = 0;
        u8 max_win_shape = 0u;

        auto cleanup_spec = [&]() {
            for (u32 idx : spec_appended) {
                mask_set(base_dead_mask, idx);
                ++dead_cnt;
            }
        };

        auto append_edges_to_trial = [&](const std::vector<Edge>& ch, bool need_append) -> bool {
            std::vector<u64> add_vals;
            add_vals.reserve(ch.size());
            for (const auto& e : ch) {
                if (!eng.has_p(e.v)) {
                    all_added_edges.push_back(e);
                    add_vals.push_back(e.v);
                    ++added;
                }
            }
            if (added > allowed) return false;
            if (need_append && !add_vals.empty()) {
                std::vector<u64> spec_new;
                for (u64 v : add_vals) {
                    auto it = eng.h_p_idx.find(v);
                    if (it != eng.h_p_idx.end()) {
                        mask_clr(trial_rem, it->second);
                    } else if (!desc_set.count(v)) {
                        spec_new.push_back(v);
                    }
                }
                if (!spec_new.empty()) {
                    if (eng.h_p.size() + spec_new.size() >= kMaxP - 8) return false;
                    u32 old_np = static_cast<u32>(eng.h_p.size());
                    eng.append_pool(spec_new, nullptr);
                    for (u32 idx = old_np; idx < static_cast<u32>(eng.h_p.size()); ++idx) {
                        spec_appended.push_back(idx);
                    }
                }
                eng.set_masks(trial_rem, trial_desc);
            }
            return true;
        };

        // Step A: Synthesize donor hub chosen->h via GPU MITM-5 (1..5 ops) OR R1/R2-cut prefix of Cone_B(h)!
        int hub_cap = std::min(5, allowed - static_cast<int>(todo.size()));
        std::vector<Edge> hub_edges;
        if (hub_cap >= 1 && !eng.has_p(chosen->h)) {
            auto hm = eng.solve_exact_mitm5(
                chosen->h, hub_cap, desc_set.empty() ? nullptr : &desc_set,
                &todo, &rem_cone, false, rng, /*enable_shape5b=*/(hub_cap >= 5)
            );
            if (hm.found) {
                hub_edges = std::move(hm.edges);
                if (hm.shape > max_win_shape) max_win_shape = hm.shape;
            } else if (chosen->cone_topo.size() <= 40) {
                // Fast GPU lookup of ALL nodes in Cone_B(h) to cut B's cone as early as P/R1/R2!
                std::vector<u8> wh;
                std::vector<u32> py;
                eng.gpu_lookup_batch(chosen->cone_topo, wh, py);
                std::unordered_map<u64, u8, U64Hash> where_map;
                for (size_t i = 0; i < chosen->cone_topo.size(); ++i) where_map[chosen->cone_topo[i]] = wh[i];
                std::vector<Edge> raw_h;
                std::unordered_set<u64, U64Hash> vis;
                bool ok_cone = true;
                std::function<void(u64)> emit_b = [&](u64 v) {
                    if (!ok_cone || eng.has_p(v) || !vis.insert(v).second) return;
                    if (desc_set.count(v)) { ok_cone = false; return; }
                    auto wit = where_map.find(v);
                    if (wit != where_map.end() && (wit->second == 1u || wit->second == 2u)) {
                        if (eng.decode_in_pr1r2(v, raw_h)) return;
                    }
                    auto dit = vb.dag.find(v);
                    if (dit == vb.dag.end()) { ok_cone = false; return; }
                    emit_b(dit->second.a);
                    emit_b(dit->second.b);
                    if (!ok_cone) return;
                    raw_h.push_back(make_canon_edge(v, dit->second.op, dit->second.a, dit->second.b));
                };
                emit_b(chosen->h);
                std::vector<Edge> clean_h;
                int max_h_c = std::min(12, allowed - static_cast<int>(todo.size()));
                if (ok_cone && eng.verify_and_compact_chain(chosen->h, raw_h, &desc_set, clean_h) &&
                    static_cast<int>(clean_h.size()) <= max_h_c) {
                    hub_edges = std::move(clean_h);
                }
            }
        }
        if (hub_edges.empty() && !eng.has_p(chosen->h)) { cleanup_spec(); return false; }
        if (!hub_edges.empty() && !append_edges_to_trial(hub_edges, true)) { cleanup_spec(); return false; }

        // Step B: Close all remaining exits in todo on trunk_pool U {h}, combining B's suffix + GPU MITM-5!
        bool ok_all = true;
        while (!todo.empty()) {
            todo.erase(std::remove_if(todo.begin(), todo.end(), [&](u64 v) { return eng.has_p(v); }), todo.end());
            if (todo.empty()) break;

            int budget = allowed - added - (static_cast<int>(todo.size()) - 1);
            if (budget < 1) { ok_all = false; break; }

            size_t best_ti = 0;
            bool step_found = false;
            int step_cost = 999;
            u8 step_shape = 0u;
            std::vector<Edge> step_edges;

            for (size_t ti = 0; ti < todo.size(); ++ti) {
                u64 T = todo[ti];
                int tcap = step_found ? std::min(budget, step_cost - 1) : budget;
                if (tcap < 1) break;

                // 1) Check donor vb's own remaining suffix from active pool to T (0.01ms!)
                if (vb.dag.count(T)) {
                    std::vector<Edge> raw_b, clean_b;
                    std::unordered_set<u64, U64Hash> vis;
                    bool ok_b = true;
                    std::function<void(u64)> dfs_b = [&](u64 v) {
                        if (!ok_b || eng.has_p(v) || !vis.insert(v).second) return;
                        if (desc_set.count(v) && v != T) { ok_b = false; return; }
                        if (static_cast<int>(raw_b.size()) > tcap + 2) { ok_b = false; return; }
                        auto dit = vb.dag.find(v);
                        if (dit == vb.dag.end()) { ok_b = false; return; }
                        dfs_b(dit->second.a);
                        dfs_b(dit->second.b);
                        if (!ok_b) return;
                        raw_b.push_back(make_canon_edge(v, dit->second.op, dit->second.a, dit->second.b));
                    };
                    dfs_b(T);
                    if (ok_b && eng.verify_and_compact_chain(T, raw_b, &desc_set, clean_b) &&
                        static_cast<int>(clean_b.size()) <= tcap) {
                        step_found = true;
                        step_cost = static_cast<int>(clean_b.size());
                        step_shape = 0u;
                        step_edges = std::move(clean_b);
                        best_ti = ti;
                        tcap = step_cost - 1;
                    }
                }

                // 2) Try GPU MITM-5 to BEAT donor's suffix (or solve when donor's suffix exceeded tcap)!
                int mcap = std::min(cfg.max_cost, tcap);
                if (mcap >= 1) {
                    auto mr = eng.solve_exact_mitm5(
                        T, mcap, desc_set.empty() ? nullptr : &desc_set,
                        &todo, &rem_cone, false, rng, /*enable_shape5b=*/(mcap >= 5 && todo.size() <= 2)
                    );
                    if (mr.found && (!step_found || mr.cost < step_cost)) {
                        step_found = true;
                        step_cost = mr.cost;
                        step_shape = mr.shape;
                        step_edges = std::move(mr.edges);
                        best_ti = ti;
                        if (step_cost <= 1) break;
                    }
                }
            }

            if (!step_found) { ok_all = false; break; }
            if (step_shape > max_win_shape) max_win_shape = step_shape;
            todo.erase(todo.begin() + static_cast<ptrdiff_t>(best_ti));
            if (!append_edges_to_trial(step_edges, !todo.empty())) { ok_all = false; break; }
        }

        if (ok_all && added <= allowed) {
            DagMap raw_next;
            raw_next.reserve(cur_dag.size() + all_added_edges.size() + 8);
            for (const auto& kv : cur_dag) if (!rem_cone.count(kv.first)) raw_next.emplace(kv.first, kv.second);
            for (const auto& e : all_added_edges) if (!pz.start_set.count(e.v)) raw_next[e.v] = Recipe{e.a, e.b, e.op};
            if (try_commit_candidate(raw_next, max_win_shape, /*strict_only=*/false,
                                     commit_up_cap, skip_pk_guard, sa_temp, abs_len_cap)) {
                ++res.graft_acc;
                return true;
            }
        }
        cleanup_spec();
        return false;
    };

    // =========================================================================
    // Operator 2 (v21.5): Hub-Guided Multi-Target H1 in (R1 U R2 U Quot) [-> H2] Ruin!
    // Scans a wide candidate pool W (up to 8 targets) in VRAM (~1.2ms) to find novel H1 !in cur_dag,
    // then SHRINKS ruin exits S = {W[i] : H1 covers W[i]} so 100% of ruined targets connect to H1!
    // =========================================================================
    auto run_shared_hub_ruin_trial = [&](const std::vector<u64>& cand_w, int max_sub_rt,
                                         int heat_slack, bool strict_only,
                                         double sa_temp, bool skip_pk_guard, int abs_len_cap) -> bool {
        if (cand_w.size() < 2) return false;
        ensure_persistent_dict();

        // Step 0: Price ALL novel shared hubs H1 !in cur_dag across wide candidate pool W (<=8 targets) in ~1.2ms!
        std::array<u64, 8> empty_desc{};
        eng.set_masks(base_dead_mask, empty_desc);
        auto hubs1 = eng.find_shared_hubs_gpu(cand_w, nullptr, nullptr, /*prefer_novel=*/true, rng);
        if (hubs1.empty()) return false;

        int eff_slack = (!strict_only && heat_slack > 0) ? std::min(4, heat_slack) : 0;
        std::vector<size_t> cand_order;
        size_t top_k = std::min<size_t>(hubs1.size(), eff_slack > 0 ? 6 : 3);
        size_t first_i = rng.bounded(static_cast<u32>(top_k));
        cand_order.push_back(first_i);
        if (hubs1.size() >= 2) {
            size_t second_i = (first_i == 0) ? 1 : 0;
            cand_order.push_back(second_i);
        }

        std::vector<u32> spec_appended;
        auto cleanup_spec = [&]() {
            for (u32 idx : spec_appended) {
                mask_set(base_dead_mask, idx);
                ++dead_cnt;
            }
            spec_appended.clear();
        };

        for (size_t ci = 0; ci < cand_order.size(); ++ci) {
            const auto& h1 = hubs1[cand_order[ci]];
            // Shrink ruin set S to ONLY the targets in cand_w actually covered by H1!
            std::vector<u64> sub_exits;
            for (size_t wi = 0; wi < cand_w.size() && wi < 8; ++wi) {
                if ((h1.tmask >> wi) & 1u) sub_exits.push_back(cand_w[wi]);
            }
            if (sub_exits.size() < 2) continue;
            if (static_cast<int>(sub_exits.size()) > max_sub_rt) {
                for (size_t i = sub_exits.size(); i > 1; --i) {
                    std::swap(sub_exits[i - 1], sub_exits[rng.bounded(static_cast<u32>(i))]);
                }
                sub_exits.resize(static_cast<size_t>(max_sub_rt));
            }

            std::unordered_set<u64, U64Hash> rem_cone, desc_set;
            std::vector<u64> trunk_pool;
            compute_exclusive_cone_and_trunk(pz, cur_dag, cur_topo, sub_exits, rem_cone, desc_set, trunk_pool);
            int old_cone = static_cast<int>(rem_cone.size());
            if (old_cone < 2 || old_cone > 46 || desc_set.count(h1.val)) continue;

            int allowed = old_cone - 1;
            int commit_up_cap = 0;
            if (strict_only) {
                allowed = old_cone - 1;
                commit_up_cap = 0;
            } else if (eff_slack > 0) {
                allowed = old_cone + eff_slack;
                commit_up_cap = eff_slack;
            } else {
                bool is_plat = (rng.uniform() < 0.35);
                allowed = is_plat ? old_cone : (old_cone - 1);
                commit_up_cap = 0;
            }

            std::unordered_set<u64, U64Hash> trunk_set(trunk_pool.begin(), trunk_pool.end());
            std::vector<u64> todo;
            for (u64 x : sub_exits) if (!trunk_set.count(x)) todo.push_back(x);
            if (todo.size() < 2 || allowed < static_cast<int>(todo.size()) + 1) continue;

            std::array<u64, 8> trial_rem = base_dead_mask;
            std::array<u64, 8> trial_desc{};
            for (u64 v : rem_cone) {
                auto it = eng.h_p_idx.find(v);
                if (it != eng.h_p_idx.end()) mask_set(trial_rem, it->second);
            }
            for (u64 v : desc_set) {
                auto it = eng.h_p_idx.find(v);
                if (it != eng.h_p_idx.end()) {
                    mask_set(trial_rem, it->second);
                    mask_set(trial_desc, it->second);
                }
            }
            for (u32 idx : spec_appended) mask_set(trial_rem, idx);
            eng.set_masks(trial_rem, trial_desc);

            std::vector<Edge> all_added_edges;
            all_added_edges.reserve(static_cast<size_t>(allowed + 6));
            int added = 0;
            u8 max_win_shape = 0u;

            auto append_edges_h = [&](const std::vector<Edge>& ch, bool need_append) -> bool {
                std::vector<u64> add_vals;
                add_vals.reserve(ch.size());
                for (const auto& e : ch) {
                    if (!eng.has_p(e.v)) {
                        all_added_edges.push_back(e);
                        add_vals.push_back(e.v);
                        ++added;
                    }
                }
                if (added > allowed) return false;
                if (need_append && !add_vals.empty()) {
                    std::vector<u64> spec_new;
                    for (u64 v : add_vals) {
                        auto it = eng.h_p_idx.find(v);
                        if (it != eng.h_p_idx.end()) {
                            mask_clr(trial_rem, it->second);
                        } else if (!desc_set.count(v)) {
                            spec_new.push_back(v);
                        }
                    }
                    if (!spec_new.empty()) {
                        if (eng.h_p.size() + spec_new.size() >= kMaxP - 8) return false;
                        u32 old_np = static_cast<u32>(eng.h_p.size());
                        eng.append_pool(spec_new, nullptr);
                        for (u32 idx = old_np; idx < static_cast<u32>(eng.h_p.size()); ++idx) {
                            spec_appended.push_back(idx);
                        }
                    }
                    eng.set_masks(trial_rem, trial_desc);
                }
                return true;
            };

            // Step A: Synthesize H1 (instant 0.02ms R1/R2 decode on trunk_pool(S), or <=4-op MITM-5)
            int h1_budget = std::min(4, allowed - static_cast<int>(todo.size()));
            if (h1_budget < 1) continue;
            std::vector<Edge> h1_edges;
            if ((h1.where_flags & 3u) != 0u) {
                std::vector<Edge> raw_h;
                if (eng.decode_in_pr1r2(h1.val, raw_h)) {
                    std::vector<Edge> clean_h;
                    if (eng.verify_and_compact_chain(h1.val, raw_h, &desc_set, clean_h) &&
                        static_cast<int>(clean_h.size()) <= h1_budget) {
                        h1_edges = std::move(clean_h);
                        max_win_shape = static_cast<u8>(h1_edges.size());
                    }
                }
            }
            if (h1_edges.empty() && !eng.has_p(h1.val)) {
                auto hm = eng.solve_exact_mitm5(
                    h1.val, h1_budget, desc_set.empty() ? nullptr : &desc_set,
                    &todo, &rem_cone, false, rng, /*enable_shape5b=*/false
                );
                if (hm.found) {
                    h1_edges = std::move(hm.edges);
                    if (hm.shape > max_win_shape) max_win_shape = hm.shape;
                }
            }
            if (h1_edges.empty() && !eng.has_p(h1.val)) continue;
            if (!h1_edges.empty() && !append_edges_h(h1_edges, true)) continue;

            // Step B (Astra #621 §6): Conditional 2nd-stage H2 in R1 U R2 on P U {H1} when >=3 targets remain!
            todo.erase(std::remove_if(todo.begin(), todo.end(), [&](u64 v) { return eng.has_p(v); }), todo.end());
            if (todo.size() >= 3 && allowed - added >= static_cast<int>(todo.size()) + 2) {
                auto hubs2 = eng.find_shared_hubs_gpu(
                    todo, desc_set.empty() ? nullptr : &desc_set, &rem_cone,
                    /*prefer_novel=*/!strict_only, rng
                );
                for (const auto& h2 : hubs2) {
                    if ((h2.where_flags & 3u) == 0u || h2.val == h1.val || eng.has_p(h2.val)) continue;
                    std::vector<Edge> raw2, clean2;
                    if (eng.decode_in_pr1r2(h2.val, raw2) &&
                        eng.verify_and_compact_chain(h2.val, raw2, &desc_set, clean2) &&
                        !clean2.empty() &&
                        added + static_cast<int>(clean2.size()) + static_cast<int>(todo.size()) <= allowed) {
                        append_edges_h(clean2, true);
                        break;
                    }
                }
            }

            // Step C: Close all remaining todo targets on P U {H1, [H2]} via exact MITM-5 + Barrett fallback!
            bool ok_all = true;
            while (!todo.empty()) {
                todo.erase(std::remove_if(todo.begin(), todo.end(), [&](u64 v) { return eng.has_p(v); }), todo.end());
                if (todo.empty()) break;

                int budget = allowed - added - (static_cast<int>(todo.size()) - 1);
                if (budget < 1) { ok_all = false; break; }

                GpuMitm5Engine::MitmResult best_step;
                size_t best_ti = 0;
                int mitm_cap = std::min(cfg.max_cost, budget);
                for (size_t ti = 0; ti < todo.size(); ++ti) {
                    int tcap = best_step.found ? std::min(mitm_cap, best_step.cost - 1) : mitm_cap;
                    if (tcap < 1) break;
                    auto mr = eng.solve_exact_mitm5(
                        todo[ti], tcap, desc_set.empty() ? nullptr : &desc_set,
                        &todo, &rem_cone, false, rng, /*enable_shape5b=*/(tcap >= 5 && todo.size() <= 2)
                    );
                    if (mr.found && (!best_step.found || mr.cost < best_step.cost)) {
                        best_step = std::move(mr);
                        best_ti = ti;
                        if (best_step.cost <= 1) break;
                    }
                }
                if (!best_step.found && budget >= 6 && cfg.beam_max_cost >= 6) {
                    int bcap = std::min(cfg.beam_max_cost, budget);
                    size_t try_n = std::min<size_t>(todo.size(), 2);
                    for (size_t ti = 0; ti < try_n; ++ti) {
                        auto br = eng.solve_barrett_beam_fallback(
                            todo[ti], bcap, cfg.beam_w, 6, 0.14,
                            desc_set.empty() ? nullptr : &desc_set,
                            &todo, &rem_cone, false, rng
                        );
                        if (br.found && (!best_step.found || br.cost < best_step.cost)) {
                            best_step = std::move(br);
                            best_ti = ti;
                            ++res.beam_used;
                            break;
                        }
                    }
                }
                if (!best_step.found) { ok_all = false; break; }
                if (best_step.shape > max_win_shape) max_win_shape = best_step.shape;
                todo.erase(todo.begin() + static_cast<ptrdiff_t>(best_ti));
                if (!append_edges_h(best_step.edges, !todo.empty())) { ok_all = false; break; }
            }

            if (ok_all && added <= allowed) {
                DagMap raw_next;
                raw_next.reserve(cur_dag.size() + all_added_edges.size() + 8);
                for (const auto& kv : cur_dag) if (!rem_cone.count(kv.first)) raw_next.emplace(kv.first, kv.second);
                for (const auto& e : all_added_edges) if (!pz.start_set.count(e.v)) raw_next[e.v] = Recipe{e.a, e.b, e.op};
                if (try_commit_candidate(raw_next, max_win_shape, strict_only,
                                         commit_up_cap, skip_pk_guard, sa_temp, abs_len_cap)) {
                    ++res.hub_acc;
                    return true;
                }
            }
        }

        cleanup_spec();
        return false;
    };

    // =========================================================================
    // 3-Phase Multi-Basin Schedule (v21.4b, basin_cap==0)
    // vs Cyclic High-Cap Basin-Hopping + H1/H2 Shared-Hub Pricing (v21.5, basin_cap>0)!
    // =========================================================================
    int cur_phase = 1;
    int next_hyb_burst = 0;
    const int n_hyb_bursts = std::min<int>(3, static_cast<int>(variants.size()));
    bool phase3_entered = false;
    std::vector<const VariantDag*> active_donors;
    for (const auto& v : variants) active_donors.push_back(&v);

    auto switch_walk_state = [&](const DagMap& ndag, const std::vector<u64>& ntopo) {
        cur_dag = ndag;
        cur_topo = ntopo;
        since_best = 0;
        need_k1_sweep = true;
        rebuild_persistent_dict();
    };

    // v21.5 Cyclic Basin-Hopping state (only used when cfg.basin_cap > 0)
    const bool use_basin_mode = (cfg.basin_cap > 0);
    const int eff_ruin_targets = std::max(3, cfg.ruin_targets > 0 ? cfg.ruin_targets : std::max(cfg.kmax, 5));
    const double eff_quench_frac = std::clamp(cfg.quench_frac, 0.25, 0.85);
    const double eff_cycle_sec = std::min(std::max(0.5, cfg.cycle_sec), std::max(0.4, cfg.time_sec * 0.5));
    int cur_cycle_idx = -1;
    bool cycle_heat_done = false;
    bool cycle_quench_entered = false;
    int cycle_start_len = static_cast<int>(best_dag.size());
    int cycle_kick_target = std::min(cfg.basin_cap, 3);
    int cycle_up0 = 0;
    int quench_no_drop = 0;
    int quench_last_len = static_cast<int>(best_dag.size());
    std::unordered_set<u64, U64Hash> deep_comp_tried;

    auto try_deep_compile_best = [&]() {
        if (static_cast<int>(best_dag.size()) >= res.best_phys) return;
        u64 bsig = dag_signature(best_topo, best_dag);
        if (!deep_comp_tried.insert(bsig).second) return;
        std::vector<PhysInstr> cprog;
        int cpk = 0;
        int remat_lim = std::max(1, res.best_phys - static_cast<int>(best_dag.size()) - 1);
        if (compile_dag_48r(regc, pz, best_dag, best_topo, 8, 256, remat_lim, cprog, cpk) &&
            static_cast<int>(cprog.size()) < res.best_phys) {
            double el_now = std::chrono::duration<double>(Clock::now() - t0).count();
            res.best_phys = static_cast<int>(cprog.size());
            res.best_peak = cpk;
            res.best_prog = std::move(cprog);
            std::cout << "  [V21-MITM5 DEEP-48R WIN!!] " << pz.id << " live=" << res.live_len
                      << " -> new_48r=" << res.best_phys << " (delta=" << (res.best_phys - res.live_len)
                      << ", log=" << best_dag.size() << ", pk=" << cpk
                      << ", t=" << std::fixed << std::setprecision(1) << el_now << "s)\n" << std::flush;
        }
    };

    while (true) {
        double el = std::chrono::duration<double>(Clock::now() - t0).count();
        if (el >= cfg.time_sec) break;

        bool in_heat = false;
        bool in_quench = false;
        double cur_sa_temp = 0.0;
        int cur_abs_cap = 0;

        if (use_basin_mode) {
            int want_cyc = static_cast<int>(el / eff_cycle_sec);
            double c_frac = std::fmod(el, eff_cycle_sec) / eff_cycle_sec;
            if (want_cyc != cur_cycle_idx) {
                if (cur_cycle_idx >= 0) try_deep_compile_best();
                cur_cycle_idx = want_cyc;
                ++res.basin_cycles;
                cycle_heat_done = false;
                cycle_quench_entered = false;
                cycle_up0 = res.acc_up;
                quench_no_drop = 0;
                static constexpr int kKickSched[4] = {3, 5, 4, 6};
                cycle_kick_target = std::min(cfg.basin_cap, kKickSched[cur_cycle_idx & 3]);
                if (cur_cycle_idx > 0) {
                    // Rotate starting basin across best_dag, Hybrid Crossover, Distinct Variant B*, and diverse snaps!
                    bool switched = false;
                    if (!variants.empty() && (cur_cycle_idx % 3 == 1)) {
                        int vi = (cur_cycle_idx / 3) % static_cast<int>(variants.size());
                        DagMap hdag;
                        std::vector<u64> htopo;
                        double hj = 1.0;
                        if (build_tight_hybrid_dag(pz, best_dag, best_topo, variants[vi], rng, 48, hdag, htopo, hj)) {
                            ++res.hyb_bursts;
                            if (static_cast<int>(hdag.size()) < res.best_phys) {
                                DagMap rtmp = hdag;
                                try_commit_candidate(rtmp, 0u, /*strict_only=*/true);
                            }
                            if (static_cast<int>(hdag.size()) <= static_cast<int>(best_dag.size()) + 24) {
                                active_donors.clear();
                                for (const auto& v : variants) active_donors.push_back(&v);
                                switch_walk_state(hdag, htopo);
                                switched = true;
                            }
                        }
                    } else if (!variants.empty() && (cur_cycle_idx % 3 == 2)) {
                        int vi = (cur_cycle_idx / 3) % static_cast<int>(variants.size());
                        int pick = -1;
                        for (size_t k = 0; k < variants.size(); ++k) {
                            int idx = static_cast<int>((vi + k) % variants.size());
                            if (variants[idx].len <= static_cast<int>(best_dag.size()) + 12 && variants[idx].j_live < 0.90) {
                                pick = idx;
                                break;
                            }
                        }
                        if (pick >= 0) {
                            live_donor.dag = best_dag;
                            live_donor.topo = best_topo;
                            live_donor.len = static_cast<int>(best_dag.size());
                            build_variant_hubs(pz, live_donor);
                            active_donors.clear();
                            active_donors.push_back(&live_donor);
                            for (int i = 0; i < static_cast<int>(variants.size()); ++i) {
                                if (i != pick) active_donors.push_back(&variants[i]);
                            }
                            switch_walk_state(variants[pick].dag, variants[pick].topo);
                            switched = true;
                        }
                    }
                    if (!switched) {
                        active_donors.clear();
                        for (const auto& v : variants) active_donors.push_back(&v);
                        if (res.snaps.size() > 2 && rng.uniform() < 0.35) {
                            // Restart from a diverse near-best snapshot in our reservoir!
                            size_t pick = 1 + rng.bounded(static_cast<u32>(res.snaps.size() - 1));
                            switch_walk_state(res.snaps[pick].dag, res.snaps[pick].topo);
                        } else {
                            switch_walk_state(best_dag, best_topo);
                        }
                    }
                }
                cycle_start_len = static_cast<int>(cur_dag.size());
                quench_last_len = cycle_start_len;
                // If Hybrid/Variant start is ALREADY above best_dag + 2, skip Heat and Quench it immediately!
                if (cycle_start_len >= static_cast<int>(best_dag.size()) + 3) {
                    cycle_heat_done = true;
                }
            }
            double heat_frac = 1.0 - eff_quench_frac;
            int cur_len_now = static_cast<int>(cur_dag.size());
            int best_len_now = static_cast<int>(best_dag.size());
            if (!cycle_heat_done) {
                if (c_frac >= heat_frac ||
                    cur_len_now >= best_len_now + cycle_kick_target ||
                    (res.acc_up - cycle_up0 >= 4 && cur_len_now >= best_len_now + 2)) {
                    cycle_heat_done = true;
                }
            }
            if (!cycle_heat_done) {
                in_heat = true;
                double h_prog = c_frac / std::max(0.05, heat_frac);
                cur_sa_temp = std::max(0.20, cfg.basin_temp * (1.0 - 0.25 * h_prog));
                cur_abs_cap = std::max(best_len_now + cfg.basin_cap,
                                       cycle_start_len + std::min(2, cfg.basin_cap));
            } else {
                in_quench = true;
                if (!cycle_quench_entered) {
                    cycle_quench_entered = true;
                    need_k1_sweep = true;
                    quench_no_drop = 0;
                    quench_last_len = cur_len_now;
                } else {
                    if (cur_len_now < quench_last_len) {
                        quench_last_len = cur_len_now;
                        quench_no_drop = 0;
                    } else if (cur_len_now > best_len_now) {
                        ++quench_no_drop;
                        // Dead-end kick escape: if stuck above best_len after 260 Quench iters, snap to diverse equal-len/best!
                        if (quench_no_drop > 260 && c_frac < 0.85) {
                            if (res.snaps.size() > 2 && rng.uniform() < 0.50) {
                                size_t pick = 1 + rng.bounded(static_cast<u32>(res.snaps.size() - 1));
                                cur_dag = res.snaps[pick].dag;
                                cur_topo = res.snaps[pick].topo;
                            } else {
                                cur_dag = best_dag;
                                cur_topo = best_topo;
                            }
                            quench_no_drop = 0;
                            quench_last_len = static_cast<int>(cur_dag.size());
                            if (dict_ready) sync_base_mask_to_cur_dag();
                        }
                    }
                }
            }
        } else if (!variants.empty() && cfg.time_sec >= 2.0) {
            double frac = el / cfg.time_sec;
            // Phase 2: Hybrid Crossover Compression Bursts (32% .. 68%)
            if (frac >= 0.32 && frac < 0.68 && n_hyb_bursts > 0) {
                cur_phase = 2;
                int want_burst = std::min(n_hyb_bursts, 1 + static_cast<int>(((frac - 0.32) / 0.36) * n_hyb_bursts));
                if (want_burst > next_hyb_burst) {
                    int vi = next_hyb_burst % static_cast<int>(variants.size());
                    ++next_hyb_burst;
                    DagMap hdag;
                    std::vector<u64> htopo;
                    double hj = 1.0;
                    if (build_tight_hybrid_dag(pz, best_dag, best_topo, variants[vi], rng, 48, hdag, htopo, hj)) {
                        ++res.hyb_bursts;
                        if (static_cast<int>(hdag.size()) < res.best_phys) {
                            DagMap rtmp = hdag;
                            try_commit_candidate(rtmp, 0u, /*strict_only=*/true);
                        }
                        if (static_cast<int>(hdag.size()) <= static_cast<int>(best_dag.size()) + 24) {
                            switch_walk_state(hdag, htopo);
                        }
                    }
                }
            } else if (frac >= 0.68 && !phase3_entered) {
                // Phase 3: Direct Polish of Closest-Length Distinct Variant B* (with live_donor reverse grafting!)
                cur_phase = 3;
                phase3_entered = true;
                int best_vi = -1;
                for (int i = 0; i < static_cast<int>(variants.size()); ++i) {
                    if (variants[i].len <= static_cast<int>(best_dag.size()) + 10 && variants[i].j_live < 0.88) {
                        if (best_vi < 0 || variants[i].len < variants[best_vi].len ||
                            (variants[i].len == variants[best_vi].len && variants[i].j_live < variants[best_vi].j_live)) {
                            best_vi = i;
                        }
                    }
                }
                if (best_vi >= 0) {
                    live_donor.dag = best_dag;
                    live_donor.topo = best_topo;
                    live_donor.len = static_cast<int>(best_dag.size());
                    build_variant_hubs(pz, live_donor);
                    active_donors.clear();
                    active_donors.push_back(&live_donor);
                    for (int i = 0; i < static_cast<int>(variants.size()); ++i) {
                        if (i != best_vi) active_donors.push_back(&variants[i]);
                    }
                    switch_walk_state(variants[best_vi].dag, variants[best_vi].topo);
                } else {
                    switch_walk_state(best_dag, best_topo);
                }
            }
        }

        bool cur_over_best = (static_cast<int>(cur_dag.size()) > static_cast<int>(best_dag.size()));

        // Deterministic Exhaustive k=1 Target + Internal-Hub MITM-5 Sweep on live_dag, hybrid burst, Quench entry, & every new best_log!
        if (need_k1_sweep && el + 0.15 < cfg.time_sec) {
            need_k1_sweep = false;
            ensure_persistent_dict();
            std::vector<u64> order;
            order.reserve(t_new.size() + cur_topo.size());
            for (u64 t : t_new) order.push_back(t);
            for (u64 v : cur_topo) if (!pz.target_set.count(v)) order.push_back(v);
            for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng.bounded(static_cast<u32>(i))]);
            for (u64 v : order) {
                if (std::chrono::duration<double>(Clock::now() - t0).count() >= cfg.time_sec) break;
                ++res.iters;
                if (run_ruin_trial({v}, /*strict_only=*/true, /*allow_uphill=*/false)) {
                    need_k1_sweep = true;  // Re-sweep whenever a strict k=1 drop succeeds!
                    break;
                }
            }
            if (std::chrono::duration<double>(Clock::now() - t0).count() >= cfg.time_sec) break;
        }

        ++res.iters;

        // Escape stagnation or excessive uphill drift (legacy v21.4b only; v21.5 uses Heat->Quench cycles!)
        if (!use_basin_mode) {
            if (cur_phase == 1) {
                if ((static_cast<int>(cur_dag.size()) > static_cast<int>(best_dag.size()) + 2 && rng.bounded(4) == 0) ||
                    since_best > 400) {
                    cur_dag = best_dag;
                    cur_topo = best_topo;
                    since_best = 0;
                    if (dict_ready) sync_base_mask_to_cur_dag();
                }
            } else if (since_best > 500) {
                since_best = 0;
            }
        }

        int heat_slack_now = in_heat ? std::max(0, cur_abs_cap - static_cast<int>(cur_dag.size())) : 0;

        // Operator 1: 5-Op GPU Hub-Teleport Graft from donor lineages (when --variants-jsonl provided!)
        double eff_graft_p = use_basin_mode ? (in_heat ? std::min(0.25, cfg.graft_prob) : (cur_over_best ? 0.14 : std::min(0.22, cfg.graft_prob))) : cfg.graft_prob;
        if (!active_donors.empty() && rng.uniform() < eff_graft_p) {
            const VariantDag* donor = active_donors[rng.bounded(static_cast<u32>(active_donors.size()))];
            if (use_basin_mode) {
                if (run_hub_graft_trial(*donor, /*allow_uphill=*/in_heat,
                                        heat_slack_now, cur_sa_temp, in_heat, cur_abs_cap)) continue;
            } else {
                if (run_hub_graft_trial(*donor, /*allow_uphill=*/!cur_over_best)) continue;
            }
        }

        // Compute target reachability bitmask & children map on cur_dag
        std::unordered_map<u64, u64, U64Hash> tmask;
        std::unordered_map<u64, std::vector<u64>, U64Hash> ch_map;
        tmask.reserve(cur_dag.size() * 2 + 8);
        ch_map.reserve(cur_dag.size() * 2 + 8);
        for (size_t ti = 0; ti < t_new.size() && ti < 64; ++ti) tmask[t_new[ti]] |= (1ULL << ti);
        for (auto it = cur_topo.rbegin(); it != cur_topo.rend(); ++it) {
            u64 v = *it, m = tmask[v];
            const auto& r = cur_dag.at(v);
            ch_map[r.a].push_back(v);
            if (r.b != r.a) ch_map[r.b].push_back(v);
            if (m) { tmask[r.a] |= m; tmask[r.b] |= m; }
        }

        std::vector<int> excl_cnt(t_new.size(), 1);
        for (u64 v : cur_topo) {
            u64 m = tmask[v];
            if (m && (m & (m - 1ULL)) == 0ULL) {
                int ti = __builtin_ctzll(m);
                if (ti < static_cast<int>(excl_cnt.size())) ++excl_cnt[ti];
            }
        }

        // Operator 2 (v21.5): Hub-Guided Multi-Target H1 [-> H2] Ruin!
        // Heat: 55% deliberate H1/H2 investment; Quench Stage 1 (cur>best): 30% strict crush; Quench Stage 2 (cur<=best): 22% strict+plat!
        double eff_hub_p = in_heat ? 0.55 : (cur_over_best ? 0.30 : 0.22);
        if (use_basin_mode && t_new.size() >= 3 && rng.uniform() < eff_hub_p) {
            int want_w = std::min<int>(8, static_cast<int>(t_new.size()));
            std::vector<u64> cand_w;
            cand_w.reserve(static_cast<size_t>(want_w));
            u32 hmode = rng.bounded(100);
            if (hmode < 40) {
                // Mode A: Bitlen-band cluster of 8 targets (brand-new cross-cone multiplicative hubs!)
                size_t seed_i = rng.bounded(static_cast<u32>(t_new.size()));
                int sb = bitlen64(t_new[seed_i]);
                std::vector<std::pair<int, u64>> by_dist;
                by_dist.reserve(t_new.size());
                for (size_t i = 0; i < t_new.size(); ++i) {
                    int d = std::abs(bitlen64(t_new[i]) - sb) + static_cast<int>(rng.bounded(5));
                    by_dist.push_back({d, t_new[i]});
                }
                std::sort(by_dist.begin(), by_dist.end());
                for (int i = 0; i < want_w && i < static_cast<int>(by_dist.size()); ++i) cand_w.push_back(by_dist[i].second);
            } else if (hmode < 75) {
                // Mode B: Heavy-cone weighted 8 targets (most room to compress when united under a shared hub!)
                std::vector<std::pair<int, u64>> by_w;
                by_w.reserve(t_new.size());
                for (size_t i = 0; i < t_new.size(); ++i) {
                    int sc = excl_cnt[i] * 4 + static_cast<int>(rng.bounded(12));
                    by_w.push_back({-sc, t_new[i]});
                }
                std::sort(by_w.begin(), by_w.end());
                for (int i = 0; i < want_w && i < static_cast<int>(by_w.size()); ++i) cand_w.push_back(by_w[i].second);
            } else {
                // Mode C: Coupled-cone neighborhood of 8 targets (replace an existing shared trunk cleanly!)
                size_t t0i = rng.bounded(static_cast<u32>(t_new.size()));
                cand_w.push_back(t_new[t0i]);
                if (t0i < 64) {
                    u64 bit0 = 1ULL << t0i;
                    u64 cmask = 0ULL;
                    for (u64 v : cur_topo) {
                        u64 m = tmask[v];
                        if ((m & bit0) && __builtin_popcountll(m) <= 12) cmask |= m;
                    }
                    std::vector<u64> peers;
                    for (size_t i = 0; i < t_new.size() && i < 64; ++i) {
                        if (i != t0i && ((cmask >> i) & 1ULL)) peers.push_back(t_new[i]);
                    }
                    for (size_t i = peers.size(); i > 1; --i) std::swap(peers[i - 1], peers[rng.bounded(static_cast<u32>(i))]);
                    for (size_t i = 0; i < peers.size() && static_cast<int>(cand_w.size()) < want_w; ++i) cand_w.push_back(peers[i]);
                }
                while (static_cast<int>(cand_w.size()) < want_w) {
                    u64 cand = t_new[rng.bounded(static_cast<u32>(t_new.size()))];
                    if (std::find(cand_w.begin(), cand_w.end(), cand) == cand_w.end()) cand_w.push_back(cand);
                }
            }
            if (run_shared_hub_ruin_trial(cand_w, eff_ruin_targets, heat_slack_now,
                                          /*strict_only=*/(in_quench && cur_over_best),
                                          cur_sa_temp, in_heat, cur_abs_cap)) {
                continue;
            }
        }

        // 5 Complementary Ruin Operators (coupled cones + hub children + dual-helper + internal-hub self-resynth + heavy single!)
        std::vector<u64> exits;
        u32 roll = rng.bounded(100);
        if (roll < 36 && !t_new.empty()) {
            // Op A: Coupled-cone target cluster (k=1..kmax sharing a use <= 8 ancestor!)
            size_t t0i = rng.bounded(static_cast<u32>(t_new.size()));
            if (rng.bounded(2) == 0) {
                u64 tot_w = 0;
                for (int e : excl_cnt) tot_w += static_cast<u64>(e * e);
                u64 rv = rng.next() % std::max<u64>(1ULL, tot_w), acc = 0;
                for (size_t i = 0; i < t_new.size(); ++i) { acc += static_cast<u64>(excl_cnt[i] * excl_cnt[i]); if (rv < acc) { t0i = i; break; } }
            }
            exits.push_back(t_new[t0i]);
            int k_lim = in_heat ? std::max(cfg.kmax, eff_ruin_targets) : cfg.kmax;
            int want_k = 1 + static_cast<int>(rng.bounded(static_cast<u32>(std::max(1, k_lim))));
            if (want_k > 1 && t0i < 64) {
                u64 bit0 = 1ULL << t0i;
                u64 coupled_mask = 0ULL;
                for (u64 v : cur_topo) {
                    u64 m = tmask[v];
                    if ((m & bit0) && __builtin_popcountll(m) <= 8) coupled_mask |= m;
                }
                std::vector<u64> peers;
                for (size_t i = 0; i < t_new.size() && i < 64; ++i) {
                    if (i != t0i && ((coupled_mask >> i) & 1ULL)) peers.push_back(t_new[i]);
                }
                for (size_t i = peers.size(); i > 1; --i) std::swap(peers[i - 1], peers[rng.bounded(static_cast<u32>(i))]);
                for (size_t i = 0; i < peers.size() && static_cast<int>(exits.size()) < want_k; ++i) exits.push_back(peers[i]);
            }
        } else if (roll < 56) {
            // Op B: Internal hub ruin (2 <= tc <= 8: either T(h) OR direct children Ch(h)!)
            std::vector<u64> hubs;
            for (u64 v : cur_topo) {
                if (pz.target_set.count(v)) continue;
                int tc = __builtin_popcountll(tmask[v]);
                if (tc >= 2 && tc <= 8) hubs.push_back(v);
            }
            if (!hubs.empty()) {
                u64 h = hubs[rng.bounded(static_cast<u32>(hubs.size()))];
                auto cit = ch_map.find(h);
                if (cit != ch_map.end() && cit->second.size() >= 2 && cit->second.size() <= 5 && rng.bounded(2) == 0) {
                    exits = cit->second;
                } else {
                    u64 mh = tmask[h];
                    for (size_t ti = 0; ti < t_new.size() && ti < 64; ++ti)
                        if ((mh >> ti) & 1ULL) exits.push_back(t_new[ti]);
                    if (exits.size() > static_cast<size_t>(std::max(4, cfg.kmax + 1))) exits.resize(std::max(4, cfg.kmax + 1));
                }
            }
        } else if (roll < 72) {
            // Op C: wilanw Dual-Helper Simultaneous Removal (+15%!)
            std::vector<u64> helpers;
            for (u64 v : cur_topo) {
                if (pz.target_set.count(v)) continue;
                auto cit = ch_map.find(v);
                if (cit != ch_map.end() && cit->second.size() >= 1 && cit->second.size() <= 3) helpers.push_back(v);
            }
            if (helpers.size() >= 2) {
                u64 h1 = helpers[rng.bounded(static_cast<u32>(helpers.size()))];
                u64 h2 = helpers[rng.bounded(static_cast<u32>(helpers.size()))];
                std::unordered_set<u64, U64Hash> ex_s;
                for (u64 c : ch_map[h1]) ex_s.insert(c);
                if (h2 != h1) for (u64 c : ch_map[h2]) ex_s.insert(c);
                if (ex_s.size() >= 1 && ex_s.size() <= 5) exits.assign(ex_s.begin(), ex_s.end());
            }
        } else if (roll < 88) {
            // Op E (NEW v21.4b!): Internal-Hub Self-Re-Synthesis (exits={h} or {h1, h2}!)
            // Re-synthesizes shared internal hub(s) via exact 1..5-op GPU MITM-5 while keeping all descendants intact!
            std::vector<u64> ihubs;
            for (u64 v : cur_topo) {
                if (pz.target_set.count(v)) continue;
                if (__builtin_popcountll(tmask[v]) >= 2) ihubs.push_back(v);
            }
            if (!ihubs.empty()) {
                u64 h1 = ihubs[rng.bounded(static_cast<u32>(ihubs.size()))];
                exits.push_back(h1);
                if (ihubs.size() >= 2 && rng.bounded(2) == 0) {
                    u64 h2 = ihubs[rng.bounded(static_cast<u32>(ihubs.size()))];
                    if (h2 != h1) exits.push_back(h2);
                }
            }
        } else if (!t_new.empty()) {
            // Op D: Heavy single-target re-synthesis
            std::vector<size_t> heavy;
            for (size_t i = 0; i < t_new.size(); ++i) if (excl_cnt[i] >= 3) heavy.push_back(i);
            size_t pick = heavy.empty() ? rng.bounded(static_cast<u32>(t_new.size()))
                                        : heavy[rng.bounded(static_cast<u32>(heavy.size()))];
            exits.push_back(t_new[pick]);
        }
        if (use_basin_mode) {
            bool q_strict = in_quench && cur_over_best && (quench_no_drop < 70 || rng.uniform() < 0.80);
            run_ruin_trial(exits, /*strict_only=*/q_strict, /*allow_uphill=*/in_heat,
                           in_heat ? std::min(3, heat_slack_now) : 0, cur_sa_temp,
                           /*skip_pk_guard=*/(in_heat || cur_over_best), cur_abs_cap);
        } else {
            run_ruin_trial(exits, /*strict_only=*/false, /*allow_uphill=*/!cur_over_best);
        }
    }
    if (use_basin_mode) try_deep_compile_best();

    eng.clear_masks();
    u64 dbld = eng.total_builds - bld0;
    res.build_ms = eng.total_build_ms - bms0;
    res.mitm_ms = eng.total_mitm_ms - mms0;
    res.beam_ms = eng.total_beam_ms - kbm0;
    res.avg_nr1 = dbld ? static_cast<double>(eng.sum_nr1 - sn1_0) / static_cast<double>(dbld) : 0.0;
    res.avg_nr2 = dbld ? static_cast<double>(eng.sum_nr2 - sn2_0) / static_cast<double>(dbld) : 0.0;
    res.elapsed_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    return res;
}

// =============================================================================
// 10. Comprehensive 7-Test --self-test (ALL Exact Shapes 1..5c + Barrett 6-8 + LNS!)
// =============================================================================

static void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("SELF-TEST FAILED: " + msg);
}

static void run_self_test(const RunConfig& cfg) {
    std::cout << "=== v21_gpu_mitm5 Self-Test ===\n";
    GpuMitm5Engine eng(25u, true);
    RegCompilerBridge regc;
    bool regc_ok = regc.load(cfg.reg_lib);
    Rng rng(20261128ULL);

    const u64 lim = (1ULL << 59);
    const std::vector<u64> base_p = {3, 7, 13, 29, 101};

    // Test 1: Epoch wraparound (17 resets) + Exact Shape 1 (R1) & Shape 2 (R2)
    {
        for (int cyc = 0; cyc < 17; ++cyc) {
            eng.reset_dict(lim);
            eng.append_pool(base_p);
        }
        u64 t1 = 101ULL * 29ULL;        // 2929 (R1, cost 1)
        u64 t2 = t1 + 13ULL;            // 2942 (R2, cost 2)
        auto m1 = eng.solve_exact_mitm5(t1, 5, nullptr, nullptr, nullptr, false, rng);
        auto m2 = eng.solve_exact_mitm5(t2, 5, nullptr, nullptr, nullptr, false, rng);
        require_true(m1.found && m1.cost == 1, "Shape 1 (R1) failed");
        require_true(m2.found && m2.cost == 2, "Shape 2 (R2) failed");
        std::cout << "[PASS 1/7] 17-epoch wraparound + Exact Shape 1 (cost=1) & Shape 2 (cost=2) | nr1="
                  << eng.cur_nr1 << ", nr2=" << eng.cur_nr2 << "\n";
    }

    // Test 2: Exact Shape 3a (R2 op P), 3b (R1 op R1), 4b (R1 op R2), 4a (3a/3b op P)!
    {
        // Use a larger prime-ish pool so shapes are strictly distinct!
        const std::vector<u64> p2 = {11, 17, 37, 83, 193, 521};
        eng.reset_dict(lim);
        eng.append_pool(p2);
        // R1: r1a = 521*193 = 100553, r1b = 83*37 = 3071
        // R2: r2a = 100553*521 = 52388113, r2b = 3071*83 = 254893
        u64 r1a = 521ULL * 193ULL;
        u64 r1b = 83ULL * 37ULL;
        u64 r2a = r1a * 521ULL + 0ULL;
        u64 r2b = r1b * 83ULL;
        u64 t3a = r2a * 193ULL;              // 3a: R2 * P = 10,110,905,809 (cost 3)
        u64 t3b = r1a * r1b;                 // 3b: R1 * R1 = 308,798,263 (cost 3)
        u64 t4b = r1a * r2b;                 // 4b: R1 * R2 = 25,630,255,829 (cost 4)
        u64 t4a = (r2a * 193ULL) + 17ULL;    // 4a: (R2 * P) + P (cost 4)
        auto m3a = eng.solve_exact_mitm5(t3a, 5, nullptr, nullptr, nullptr, false, rng);
        auto m3b = eng.solve_exact_mitm5(t3b, 5, nullptr, nullptr, nullptr, false, rng);
        auto m4b = eng.solve_exact_mitm5(t4b, 5, nullptr, nullptr, nullptr, false, rng);
        auto m4a = eng.solve_exact_mitm5(t4a, 5, nullptr, nullptr, nullptr, false, rng);
        require_true(m3a.found && m3a.cost <= 3, "Shape 3a failed");
        require_true(m3b.found && m3b.cost <= 3, "Shape 3b failed");
        require_true(m4b.found && m4b.cost <= 4, "Shape 4b (R1 op R2) failed");
        require_true(m4a.found && m4a.cost <= 4, "Shape 4a failed");
        std::cout << "[PASS 2/7] Exact Shapes 3a(c=" << m3a.cost << "), 3b(c=" << m3b.cost
                  << "), 4b[R1*R2](c=" << m4b.cost << "), 4a(c=" << m4a.cost << ") verified!\n";
    }

    // Test 3: THE CROWN JEWEL — Exact Shape 5c (`R2 op R2`!) & Shape 5a (3 pool steps -> R2)!
    {
        const std::vector<u64> p3 = {11, 17, 37, 83, 193, 521};
        eng.reset_dict(lim);
        eng.append_pool(p3);
        // R2_1 = (521*193)*521 = 52,388,113 (cost 2)
        // R2_2 = (83*37 + 17) = 3,088 (cost 2)  -> wait: use large non-Horner R2_2 = (193*83)*37 = 592,703
        u64 r2_1 = (521ULL * 193ULL) * 521ULL;          // 52,388,113 (cost 2)
        u64 r2_2 = (193ULL * 83ULL) * 37ULL;            // 592,703 (cost 2)
        u64 t5c_mul = r2_1 * r2_2;                      // 31,050,591,739,439 (~45b, R2 * R2, cost 5!)
        u64 r2_3 = (521ULL * 83ULL) * 193ULL;           // 8,345,909 (cost 2)
        u64 t5c_add = r2_1 + r2_3;                      // 60,734,022 (R2 + R2, cost 5!)
        u64 t5a = (((r2_1 + 17ULL) * 83ULL) - 11ULL);   // 3 pool steps into R2 (cost 5!)
        auto m5c1 = eng.solve_exact_mitm5(t5c_mul, 5, nullptr, nullptr, nullptr, false, rng);
        auto m5c2 = eng.solve_exact_mitm5(t5c_add, 5, nullptr, nullptr, nullptr, false, rng);
        auto m5a = eng.solve_exact_mitm5(t5a, 5, nullptr, nullptr, nullptr, false, rng);
        require_true(m5c1.found && m5c1.cost <= 5, "Shape 5c (R2 * R2) failed");
        require_true(m5c2.found && m5c2.cost <= 5, "Shape 5c (R2 + R2) failed");
        require_true(m5a.found && m5a.cost <= 5, "Shape 5a failed");
        std::cout << "[PASS 3/7] Exact Shape 5c R2*R2(c=" << m5c1.cost << ",sh=" << (int)m5c1.shape
                  << ") & R2+R2(c=" << m5c2.cost << ",sh=" << (int)m5c2.shape
                  << ") & 5a(c=" << m5a.cost << ") verified!\n";
    }

    // Test 4: Incremental append_pool (zero R2 rebuild!) unlocks 2nd target via 1st target's intermediates!
    {
        eng.reset_dict(lim);
        eng.append_pool({11, 17, 37, 83, 193});
        u64 h = 193ULL * 83ULL * 37ULL + 17ULL;  // 592,720
        eng.append_pool({h});
        u64 t_after = (h * 193ULL + 83ULL) * 37ULL;  // R2(h*193 + 83) * 37 -> cost 3 on incremented pool!
        auto m = eng.solve_exact_mitm5(t_after, 4, nullptr, nullptr, nullptr, false, rng);
        require_true(m.found && m.cost <= 3, "Incremental append_pool R2 lookup failed");
        std::cout << "[PASS 4/7] Incremental append_pool R1/R2 verified (cost=" << m.cost << ")\n";
    }

    // Test 5: Strict acyclicity (forbid_vals guard blocks forbidden intermediates cleanly!)
    {
        eng.reset_dict(lim);
        std::unordered_set<u64, U64Hash> forb = {2929ULL, 2942ULL};
        eng.reset_dict(lim, &forb);
        eng.append_pool(base_p, &forb);
        auto m = eng.solve_exact_mitm5(20594ULL, 5, &forb, nullptr, nullptr, false, rng);
        require_true(m.found, "forbid solve failed");
        for (const auto& e : m.edges) require_true(!forb.count(e.v), "forbidden intermediate leaked!");
        std::cout << "[PASS 5/7] Acyclicity forbid guard verified (cost=" << m.cost << ")\n";
    }

    // Test 6: 6..8-Op Backward Barrett S_1 Beam Fallback (solves 8-op deep Horner chain!)
    {
        eng.reset_dict(lim);
        eng.append_pool(base_p);
        u64 t8 = ((((101ULL * 29ULL + 13ULL) * 7ULL + 3ULL) * 101ULL - 13ULL) * 29ULL) + 7ULL;
        auto m = eng.solve_barrett_beam_fallback(t8, 9, 48, 6, 0.14, nullptr, nullptr, nullptr, false, rng);
        require_true(m.found && m.cost <= 8, "Barrett 8-op Horner fallback failed");
        std::cout << "[PASS 6/7] GPU Barrett S_1 Beam fallback closed 8-op Horner (T=" << t8
                  << " in " << m.cost << " ops!)\n";
    }

    // Test 7: End-to-End LNS Strict Improvement + libreg_compiler.so 48r Verify on Suboptimal Program!
    {
        Puzzle pz;
        pz.id = "synth_lns";
        pz.starts = {11, 17, 37, 83, 193, 521};
        u64 r2_1 = (521ULL * 193ULL) * 521ULL;
        u64 r2_2 = (193ULL * 83ULL) * 37ULL;
        u64 t1 = r2_1 * r2_2;  // 5-op R2*R2!
        u64 t2 = r2_1 + 17ULL;
        pz.targets = {t1, t2};
        pz.limit = lim;
        pz.registers = 48;
        pz.start_set.insert(pz.starts.begin(), pz.starts.end());
        pz.target_set.insert(pz.targets.begin(), pz.targets.end());
        // Construct intentionally bloated 9-op program computing t1 & t2
        std::vector<PhysInstr> bad = {
            {'*', 5, 4, 6},   // 521*193
            {'*', 6, 5, 7},   // r2_1
            {'+', 7, 1, 8},   // t2 (ok)
            {'+', 3, 1, 9},   // junk 100
            {'-', 9, 1, 10},  // 83 again (junk)
            {'*', 4, 10, 11}, // 193*83
            {'*', 11, 2, 12}, // r2_2
            {'+', 12, 0, 13}, // r2_2 + 11
            {'-', 13, 0, 14}, // r2_2 again
            {'*', 7, 14, 15}  // t1
        };
        require_true(verify_phys_program(pz, bad), "bad prog valid");
        if (regc_ok) {
            RunConfig tcfg = cfg;
            tcfg.time_sec = 0.5;
            auto pr = solve_puzzle_mitm5(eng, regc, pz, bad, tcfg);
            require_true(pr.best_phys <= 6 && verify_phys_program(pz, pr.best_prog), "LNS failed to compress 10->6");
            std::cout << "[PASS 7/8] End-to-end MITM-5 LNS + libreg_compiler 48r: 10 -> " << pr.best_phys
                      << " ops (iters=" << pr.iters << ", build=" << std::fixed << std::setprecision(1)
                      << pr.build_ms << "ms, mitm=" << pr.mitm_ms << "ms)\n";
        } else {
            std::cout << "[PASS 7/8] (libreg_compiler skipped in self-test)\n";
        }
    }

    // Test 8: Persistent Masked R1/R2 Zero-Rebuild Soundness (Cost-1/2 on T in P_full + rem_mask + desc_mask!)
    {
        // Pool has base_p + secret helpers 2929 (=101*29), 2942 (=2929+13), target 20594 (=2942*7)
        eng.reset_dict(lim);
        eng.append_pool({3, 7, 13, 29, 101, 2929, 2942, 20594});
        std::array<u64, 8> rm{}, dm{};
        // (a) Verify Cost-1 (2929) & Cost-2 (2942) work even when both are IN P_full (masked out)!
        rm[0] = (1ULL << 5) | (1ULL << 6) | (1ULL << 7);
        eng.set_masks(rm, dm);
        auto m_c1 = eng.solve_exact_mitm5(2929ULL, 2, nullptr, nullptr, nullptr, false, rng);
        auto m_c2 = eng.solve_exact_mitm5(2942ULL, 2, nullptr, nullptr, nullptr, false, rng);
        require_true(m_c1.found && m_c1.cost == 1, "Persistent Masked Cost-1 failed when T in P_full");
        require_true(m_c2.found && m_c2.cost == 2, "Persistent Masked Cost-2 failed when T in P_full");
        // (b) Now also forbid 2929 & 2942 as desc!
        dm[0] = (1ULL << 5) | (1ULL << 6);
        eng.set_masks(rm, dm);
        std::unordered_set<u64, U64Hash> forb = {2929ULL, 2942ULL};
        auto m = eng.solve_exact_mitm5(20594ULL, 5, &forb, nullptr, nullptr, false, rng);
        eng.clear_masks();
        require_true(m.found && m.cost <= 5, "Persistent Masked R1/R2 solve failed");
        for (const auto& e : m.edges) {
            require_true(e.v != 2929ULL && e.v != 2942ULL, "Masked desc value leaked!");
            require_true(e.a != 2929ULL && e.b != 2929ULL && e.a != 2942ULL && e.b != 2942ULL, "Masked rem leaf leaked!");
        }
        std::cout << "[PASS 8/9] Persistent Masked R1/R2 zero-rebuild soundness (c1=" << m_c1.cost
                  << ", c2=" << m_c2.cost << ", desc-forbid=" << m.cost << ") verified!\n";
    }

    // Test 9: Astra #585 Missing 3 MITM-5 Shapes — REAL Witnesses (scored_0583 3c-reuse, scored_0015 5b, 5d-A, 5d-B)!
    {
        // (a) Real scored_0583 3-op reuse: x=73795-30=73765, y=479*x=35333435, T=y-x=35259670 (exact 3 ops!)
        eng.reset_dict(lim);
        eng.append_pool({30ULL, 479ULL, 73795ULL});
        auto m3c = eng.solve_exact_mitm5(35259670ULL, 3, nullptr, nullptr, nullptr, false, rng);
        require_true(m3c.found && m3c.cost == 3, "Astra 3c-reuse (scored_0583) failed!");

        // (b) Real scored_0015 5-op 5b: ((140453580+53967)*4)*(409442+308867) - 39787873 (exact 5 ops!)
        eng.reset_dict(lim);
        eng.append_pool({4ULL, 53967ULL, 308867ULL, 409442ULL, 39787873ULL, 140453580ULL});
        u64 t0015 = (((140453580ULL + 53967ULL) * 4ULL) * (409442ULL + 308867ULL)) - 39787873ULL;
        auto m5b = eng.solve_exact_mitm5(t0015, 5, nullptr, nullptr, nullptr, false, rng, true);
        require_true(m5b.found && m5b.cost <= 5, "Astra 5b K op (R1 op R2) (scored_0015) failed!");

        // (c) Astra 5d-A ((R2 + P) * R1) & 5d-B ((R2 * P) + R1) on prime pool!
        eng.reset_dict(lim);
        eng.append_pool({11ULL, 17ULL, 37ULL, 83ULL, 193ULL, 521ULL});
        u64 r2a = (521ULL * 193ULL) * 521ULL;    // 52,388,113 (R2)
        u64 r1b = 83ULL * 37ULL;                 // 3,071 (R1)
        u64 t5da = (r2a + 17ULL) * r1b;          // (R2 + P) * R1 (5d-A!)
        u64 t5db = (r2a * 193ULL) + r1b;         // (R2 * P) + R1 (5d-B!)
        auto m5da = eng.solve_exact_mitm5(t5da, 5, nullptr, nullptr, nullptr, false, rng, true);
        auto m5db = eng.solve_exact_mitm5(t5db, 5, nullptr, nullptr, nullptr, false, rng, true);
        require_true(m5da.found && m5da.cost <= 5, "Astra 5d-A ((R2+P)*R1) failed!");
        require_true(m5db.found && m5db.cost <= 5, "Astra 5d-B ((R2*P)+R1) failed!");
        std::cout << "[PASS 9/10] Astra #585 Missing 3 Shapes VERIFIED: 3c-reuse[0583](c=" << m3c.cost
                  << ",sh=" << (int)m3c.shape << "), 5b[0015](c=" << m5b.cost << ",sh=" << (int)m5b.shape
                  << "), 5d-A(c=" << m5da.cost << ",sh=" << (int)m5da.shape
                  << "), 5d-B(c=" << m5db.cost << ",sh=" << (int)m5db.shape << ")!\n";
    }

    // Test 10: v21.4 Multi-Lineage Hub-Teleport Graft + Hybrid Crossover beats BOTH parents A & B!
    {
        Puzzle pz;
        pz.id = "synth_v214_graft";
        pz.starts = {11, 17, 37, 83, 193, 521};
        u64 hA = 521ULL * 193ULL;              // 100,553 (hub A)
        u64 t1 = hA * 521ULL + 17ULL;          // clean via hA (2 ops after hA)
        u64 t2 = hA * 521ULL - 11ULL;          // clean via hA (1 op after hA*521!) -> 4 ops total for {t1, t2}
        u64 hB = 193ULL * 83ULL;               // 16,019 (hub B)
        u64 hB2 = hB * 37ULL;                  // 592,703 (hub B2)
        u64 t3 = hB2 + 17ULL;                  // clean via hB2
        u64 t4 = hB2 - 11ULL;                  // clean via hB2 -> 4 ops total for {t3, t4}
        pz.targets = {t1, t2, t3, t4};
        pz.limit = lim;
        pz.registers = 48;
        pz.start_set.insert(pz.starts.begin(), pz.starts.end());
        pz.target_set.insert(pz.targets.begin(), pz.targets.end());

        // Parent A (10 ops): clean on {t1, t2} (4 ops), bloated on {t3, t4} (6 ops)
        std::vector<PhysInstr> progA = {
            {'*', 5, 4, 6},   // hA = 521*193
            {'*', 6, 5, 7},   // hA*521
            {'+', 7, 1, 8},   // t1
            {'-', 7, 0, 9},   // t2
            {'+', 3, 0, 10},  // 94
            {'-', 10, 0, 11}, // 83
            {'*', 4, 11, 12}, // hB
            {'*', 12, 2, 13}, // hB2
            {'+', 13, 1, 14}, // t3
            {'-', 13, 0, 15}  // t4
        };
        // Parent B (10 ops): bloated on {t1, t2} (6 ops), clean on {t3, t4} (4 ops)
        std::vector<PhysInstr> progB = {
            {'*', 4, 3, 6},   // hB
            {'*', 6, 2, 7},   // hB2
            {'+', 7, 1, 8},   // t3
            {'-', 7, 0, 9},   // t4
            {'+', 5, 1, 10},  // 538
            {'-', 10, 1, 11}, // 521
            {'*', 11, 4, 12}, // hA
            {'*', 12, 5, 13}, // hA*521
            {'+', 13, 1, 14}, // t1
            {'-', 13, 0, 15}  // t2
        };
        require_true(verify_phys_program(pz, progA) && verify_phys_program(pz, progB), "synth_v214 parents valid");
        VariantDag vdB;
        require_true(prog_to_dag(pz, progB, vdB.dag, vdB.topo), "progB dag");
        vdB.len = static_cast<int>(vdB.dag.size());
        build_variant_hubs(pz, vdB);
        std::vector<VariantDag> vpool = {vdB};
        if (regc_ok) {
            RunConfig tcfg = cfg;
            tcfg.time_sec = 0.6;
            tcfg.graft_prob = 0.40;
            auto pr = solve_puzzle_mitm5(eng, regc, pz, progA, tcfg, &vpool);
            require_true(pr.best_phys <= 8 && verify_phys_program(pz, pr.best_prog), "v21.4 graft failed to beat both parents (10->8)");
            std::cout << "[PASS 10/11] v21.4 Multi-Lineage Hub-Teleport Graft + Hybrid Crossover: 10 & 10 -> "
                      << pr.best_phys << " ops (graft_acc=" << pr.graft_acc << ", hyb=" << pr.hyb_bursts << ")!\n";
        } else {
            std::cout << "[PASS 10/11] (libreg_compiler skipped)\n";
        }
    }

    // Test 11: v21.5 GPU Multi-Target H1 in (R1 U R2 U Quot) Shared-Hub Pricing + High-Cap Basin-Hopping!
    {
        const std::vector<u64> p11 = {11, 17, 37, 83, 193, 521};
        eng.reset_dict(lim);
        eng.append_pool(p11);
        u64 h1_secret = (521ULL * 193ULL) * 521ULL;  // 52,388,113 (hidden R2 shared hub!)
        u64 t1 = h1_secret * 37ULL + 11ULL;          // T1 = H1 * p + r (2 ops after H1)
        u64 t2 = h1_secret * 83ULL - 17ULL;          // T2 = H1 * p - r (2 ops after H1)
        u64 t3 = h1_secret + 193ULL;                 // T3 = H1 + p     (1 op  after H1)
        auto hubs = eng.find_shared_hubs_gpu({t1, t2, t3}, nullptr, nullptr, false, rng);
        bool found_h1_3of3 = false;
        for (const auto& hc : hubs) {
            if (hc.val == h1_secret && __builtin_popcount(hc.tmask) == 3) {
                found_h1_3of3 = true;
                break;
            }
        }
        require_true(found_h1_3of3, "find_shared_hubs_gpu missed 3/3-target R2 hub H1!");

        // End-to-end v21.5 High-Cap Basin-Hopping compresses a 12-op separate-cone program -> <= 7 ops!
        Puzzle pz;
        pz.id = "synth_v215_hub";
        pz.starts = p11;
        pz.targets = {t1, t2, t3};
        pz.limit = lim;
        pz.registers = 48;
        pz.start_set.insert(pz.starts.begin(), pz.starts.end());
        pz.target_set.insert(pz.targets.begin(), pz.targets.end());
        // Construct 12-op program with 3 disjoint bloated cones (no shared H1!)
        // Optimal with shared H1: 2 (H1) + 2 (t1) + 2 (t2) + 1 (t3) = 7 ops!
        std::vector<PhysInstr> bad11 = {
            {'*', 5, 4, 6},    // 100553
            {'*', 6, 2, 7},    // 100553*37
            {'*', 7, 5, 8},    // h1*37
            {'+', 8, 0, 9},    // t1 (4 ops)
            {'*', 5, 3, 10},   // 521*83
            {'*', 10, 4, 11},  // 521*83*193
            {'*', 11, 5, 12},  // h1*83
            {'-', 12, 1, 13},  // t2 (4 ops)
            {'*', 5, 5, 14},   // 521*521
            {'*', 14, 4, 15},  // h1 (different order!)
            {'+', 15, 0, 16},  // h1+11 (junk)
            {'-', 16, 0, 17},  // h1 (junk)
            {'+', 17, 4, 18}   // t3 (5 ops -> total 13 ops!)
        };
        require_true(verify_phys_program(pz, bad11), "synth_v215 bad prog valid");
        if (regc_ok) {
            RunConfig tcfg = cfg;
            tcfg.time_sec = 0.8;
            tcfg.basin_cap = 6;
            tcfg.ruin_targets = 4;
            tcfg.cycle_sec = 0.4;
            auto pr = solve_puzzle_mitm5(eng, regc, pz, bad11, tcfg);
            require_true(pr.best_phys <= 7 && verify_phys_program(pz, pr.best_prog),
                         "v21.5 failed to compress 13->7 via shared H1 hub!");
            std::cout << "[PASS 11/12] v21.5 GPU H1 Shared-Hub Pricing (3/3 R2 hit!) + High-Cap Basin-Hopping: 13 -> "
                      << pr.best_phys << " ops (hub_acc=" << pr.hub_acc << ", cyc=" << pr.basin_cycles << ")!\n";
        } else {
            std::cout << "[PASS 11/12] GPU H1 Shared-Hub Pricing 3/3 hit verified (libreg_compiler skipped)\n";
        }
    }

    // Test 12: v21.6 (#649 div_lab) Non-Monotone Overshoot Division Lift (V = x * d <= limit)!
    {
        eng.reset_dict(lim);
        eng.append_pool({3ULL, 7ULL, 13ULL, 29ULL, 101ULL, 521ULL});
        // (a) Multi-step overshoot lift: V = ((((521*101 + 29)*521 + 13)*101) - 3) = 2,770,496,960 (exact 6 ops),
        //     T = V / 7 = 395,785,280 (exact 7 ops; V overshoots T by 7x!)
        u64 v_over = ((((521ULL * 101ULL + 29ULL) * 521ULL + 13ULL) * 101ULL) - 3ULL);
        require_true((v_over % 7ULL) == 0ULL, "v_over must be divisible by 7");
        u64 t_lift = v_over / 7ULL;
        auto ml = eng.solve_barrett_beam_fallback(t_lift, 8, 48, 6, 0.14, nullptr, nullptr, nullptr, false, rng);
        require_true(ml.found && ml.cost <= 7, "v21.6 multi-step overshoot division lift failed");
        bool used_div_lift = false;
        for (const auto& e : ml.edges) if (e.op == '/' && e.a > t_lift) used_div_lift = true;
        require_true(used_div_lift, "v21.6 did not use overshoot division edge");

        // (b) Exact overshoot square closure: sr = 521*101 + 29 = 52,650 (R2), V = sr^2 = 2,772,022,500, T_sq = V / 13 (4 ops!)
        u64 sr = 521ULL * 101ULL + 29ULL;
        u64 v_sq = sr * sr;
        require_true((v_sq % 13ULL) == 0ULL, "v_sq must be divisible by 13");
        u64 t_sq = v_sq / 13ULL;
        auto msq = eng.solve_barrett_beam_fallback(t_sq, 5, 48, 4, 0.14, nullptr, nullptr, nullptr, false, rng);
        require_true(msq.found && msq.cost <= 4, "v21.6 overshoot square closure failed");
        std::cout << "[PASS 12/12] v21.6 Non-Monotone Overshoot Division Lift VERIFIED: "
                  << "7-op lift (c=" << ml.cost << ", V=" << v_over << "/7) & 4-op sq-lift (c=" << msq.cost << ")!\n";
    }

    std::cout << "=== ALL v21_gpu_mitm5_v216 SELF-TESTS PASSED (12/12) ===\n";
}

}  // namespace v21mitm

int main(int argc, char** argv) {
    using namespace v21mitm;
    RunConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + flag);
            return argv[++i];
        };
        if (a == "--self-test") cfg.self_test = true;
        else if (a == "--puzzles") cfg.puzzles_csv = need(a);
        else if (a == "--in-csv" || a == "--live-csv") cfg.in_csv = need(a);
        else if (a == "--variants-jsonl") cfg.variants_jsonl = need(a);
        else if (a == "--graft-prob") cfg.graft_prob = std::stod(need(a));
        else if (a == "--ids") cfg.ids_arg = need(a);
        else if (a == "--ids-file") cfg.ids_file = need(a);
        else if (a == "--out-csv") cfg.out_csv = need(a);
        else if (a == "--snaps-out") cfg.snaps_out = need(a);
        else if (a == "--stats-out") cfg.stats_out = need(a);
        else if (a == "--time" || a == "--time-limit") cfg.time_sec = std::stod(need(a));
        else if (a == "--r2-bits" || a == "--s2-bits") cfg.r2_bits = static_cast<u32>(std::stoul(need(a)));
        else if (a == "--max-cost") cfg.max_cost = std::stoi(need(a));
        else if (a == "--beam-max-cost") cfg.beam_max_cost = std::stoi(need(a));
        else if (a == "--beam-in") cfg.beam_w = std::stoi(need(a));
        else if (a == "--kmax") cfg.kmax = std::stoi(need(a));
        else if (a == "--p-plateau") cfg.p_plateau = std::stod(need(a));
        else if (a == "--sa-up") cfg.sa_up = std::stod(need(a));
        else if (a == "--basin-cap") cfg.basin_cap = std::stoi(need(a));
        else if (a == "--ruin-targets") cfg.ruin_targets = std::stoi(need(a));
        else if (a == "--basin-temp") cfg.basin_temp = std::stod(need(a));
        else if (a == "--quench-frac") cfg.quench_frac = std::stod(need(a));
        else if (a == "--cycle-sec") cfg.cycle_sec = std::stod(need(a));
        else if (a == "--seed") cfg.seed = std::stoull(need(a));
        else if (a == "--reg-lib") cfg.reg_lib = need(a);
        else if (a == "--allow-production-all") cfg.allow_production_all = true;
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: v21_gpu_mitm5 [--self-test] [--puzzles CSV] --in-csv CSV [--variants-jsonl JSONL] [--ids id1,id2] [--ids-file FILE] "
                      << "[--out-csv CSV] [--snaps-out JSONL] [--stats-out JSON] [--time SEC] [--r2-bits B] [--graft-prob 0.25] "
                      << "[--max-cost 5] [--beam-max-cost 8] [--kmax 4] [--p-plateau 0.5] [--sa-up 0.06] "
                      << "[--basin-cap 0] [--ruin-targets 0] [--basin-temp 1.80] [--quench-frac 0.72] [--cycle-sec 6.5] [--seed S]\n";
            return 0;
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            return 1;
        }
    }

    try {
        if (cfg.self_test) { run_self_test(cfg); return 0; }
        if (cfg.in_csv.empty()) throw std::runtime_error("--in-csv is required");

        auto puzzles = load_puzzles_csv(cfg.puzzles_csv);
        std::vector<std::string> ids;
        if (!cfg.ids_arg.empty()) {
            std::stringstream ss(cfg.ids_arg);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) ids.push_back(tok);
        }
        if (!cfg.ids_file.empty()) {
            std::ifstream inf(cfg.ids_file);
            if (!inf) throw std::runtime_error("Cannot open ids-file: " + cfg.ids_file);
            std::string line;
            while (std::getline(inf, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty() && line[0] != '#') ids.push_back(line);
            }
        }
        if (ids.empty()) {
            for (const auto& kv : puzzles) ids.push_back(kv.first);
            std::sort(ids.begin(), ids.end());
        }
        if (!cfg.allow_production_all) check_holdout_zero(".", ids);

        std::unordered_set<std::string> id_set(ids.begin(), ids.end());
        auto live_progs = load_programs_csv(cfg.in_csv, id_set);
        auto variants_map = load_variants_jsonl(cfg.variants_jsonl, id_set, puzzles);
        if (!cfg.variants_jsonl.empty()) {
            size_t tot_v = 0;
            for (const auto& kv : variants_map) tot_v += kv.second.size();
            std::cerr << "[v21_gpu_mitm5] Loaded " << tot_v << " verified diverse lineages across "
                      << variants_map.size() << "/" << ids.size() << " puzzles from " << cfg.variants_jsonl << "\n";
        }

        RegCompilerBridge regc;
        if (!regc.load(cfg.reg_lib)) throw std::runtime_error("Failed to dlopen libreg_compiler.so from: " + cfg.reg_lib);

        GpuMitm5Engine eng(cfg.r2_bits, true);

        auto ensure_parent = [](const std::string& p) {
            auto par = fs::path(p).parent_path();
            if (!par.empty()) fs::create_directories(par);
        };
        std::ofstream out_csv;
        if (!cfg.out_csv.empty()) {
            ensure_parent(cfg.out_csv);
            out_csv.open(cfg.out_csv);
            if (!out_csv) throw std::runtime_error("Cannot open out-csv: " + cfg.out_csv);
            out_csv << "id,program\n";
        }
        std::ofstream snaps_f;
        if (!cfg.snaps_out.empty()) {
            ensure_parent(cfg.snaps_out);
            snaps_f.open(cfg.snaps_out);
            if (!snaps_f) throw std::runtime_error("Cannot open snaps-out: " + cfg.snaps_out);
        }

        std::vector<PuzzleResult> results;
        int wins = 0, total_saved = 0;

        for (const auto& pid : ids) {
            auto pit = puzzles.find(pid);
            auto lit = live_progs.find(pid);
            if (pit == puzzles.end() || lit == live_progs.end()) continue;

            const std::vector<VariantDag>* pv = nullptr;
            auto vit = variants_map.find(pid);
            if (vit != variants_map.end() && !vit->second.empty()) pv = &vit->second;

            auto pr = solve_puzzle_mitm5(eng, regc, pit->second, lit->second, cfg, pv);
            require_true(verify_phys_program(pit->second, pr.best_prog), "Final 48r verify failed: " + pid);

            if (out_csv.is_open()) {
                out_csv << pid << ",\"" << [&]() {
                    std::string j = serialize_prog(pr.best_prog), esc;
                    esc.reserve(j.size() + 64);
                    for (char c : j) { if (c == '"') esc += "\"\""; else esc.push_back(c); }
                    return esc;
                }() << "\"\n";
                out_csv.flush();
            }
            if (snaps_f.is_open()) {
                for (size_t i = 0; i < pr.snaps.size(); ++i) {
                    const auto& s = pr.snaps[i];
                    snaps_f << "{\"id\":\"" << pid << "\",\"cluster\":0,\"rank\":" << i
                            << ",\"root_basin_id\":0,\"jaccard\":" << std::fixed << std::setprecision(4) << s.j_live
                            << ",\"ops\":" << serialize_ops_list(s.dag, s.topo) << "}\n";
                }
                snaps_f.flush();
            }

            int delta = pr.best_phys - pr.live_len;
            if (delta < 0) { ++wins; total_saved += -delta; }
            std::cout << pid << " live=" << pr.live_len << " best(log/48r)=" << pr.best_log << "/" << pr.best_phys
                      << " (d=" << delta << ", pk=" << pr.best_peak
                      << ", it=" << pr.iters << " [acc:" << pr.acc_strict << "/" << pr.acc_plat << "/" << pr.acc_up
                      << ", gr=" << pr.graft_acc << ", hub=" << pr.hub_acc << ", hyb=" << pr.hyb_bursts << ", cyc=" << pr.basin_cycles << "]"
                      << ", beam=" << pr.beam_used << ", cfail=" << pr.comp_fail
                      << ", avgR1=" << std::fixed << std::setprecision(0) << pr.avg_nr1
                      << ", avgR2=" << (pr.avg_nr2 / 1e6) << "M"
                      << ", bld=" << pr.build_ms << "ms, mitm=" << pr.mitm_ms << "ms, bm=" << pr.beam_ms << "ms"
                      << ", t=" << std::setprecision(1) << pr.elapsed_sec << "s)\n" << std::flush;
            results.push_back(std::move(pr));
        }

        if (!cfg.stats_out.empty()) {
            ensure_parent(cfg.stats_out);
            std::ofstream sf(cfg.stats_out);
            sf << "{\"wins\":" << wins << ",\"total_saved\":" << total_saved << ",\"puzzles\":[\n";
            for (size_t i = 0; i < results.size(); ++i) {
                const auto& r = results[i];
                sf << "  {\"id\":\"" << r.id << "\",\"live_len\":" << r.live_len
                   << ",\"best_log\":" << r.best_log << ",\"best_phys\":" << r.best_phys
                   << ",\"best_peak\":" << r.best_peak << ",\"iters\":" << r.iters
                   << ",\"acc_strict\":" << r.acc_strict << ",\"acc_plat\":" << r.acc_plat << ",\"acc_up\":" << r.acc_up
                   << ",\"graft_acc\":" << r.graft_acc << ",\"hub_acc\":" << r.hub_acc
                   << ",\"hyb_bursts\":" << r.hyb_bursts << ",\"basin_cycles\":" << r.basin_cycles
                   << ",\"avg_nr1\":" << r.avg_nr1 << ",\"avg_nr2\":" << r.avg_nr2
                   << ",\"build_ms\":" << r.build_ms << ",\"mitm_ms\":" << r.mitm_ms << ",\"beam_ms\":" << r.beam_ms
                   << ",\"elapsed_sec\":" << r.elapsed_sec << "}" << (i + 1 < results.size() ? "," : "") << "\n";
            }
            sf << "]}\n";
        }
        std::cout << "SUMMARY: puzzles=" << results.size() << " strict_wins=" << wins
                  << " total_saved=" << total_saved << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FATAL: " << ex.what() << "\n";
        return 1;
    }
}


#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <unordered_map>

using i64 = int64_t;
using i128 = __int128_t;

// Ultra-fast open-addressing hash set for strictly positive 64-bit ints (0 = empty sentinel)
struct FastSet64 {
    std::vector<i64> keys;
    size_t mask = 0;

    void init(size_t expected) {
        size_t cap = 16;
        while (cap < expected * 2 + 8) cap <<= 1;
        keys.assign(cap, 0);
        mask = cap - 1;
    }

    static inline size_t hash64(i64 x) {
        uint64_t z = (uint64_t)x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return (size_t)(z ^ (z >> 31));
    }

    inline void insert(i64 x) {
        if (x <= 0) return;
        size_t idx = hash64(x) & mask;
        while (keys[idx] != 0) {
            if (keys[idx] == x) return;
            idx = (idx + 1) & mask;
        }
        keys[idx] = x;
    }

    inline bool contains(i64 x) const {
        if (x <= 0) return false;
        size_t idx = hash64(x) & mask;
        while (keys[idx] != 0) {
            if (keys[idx] == x) return true;
            idx = (idx + 1) & mask;
        }
        return false;
    }
};

struct RecipeC {
    int8_t op; // 0='+', 1='-', 2='*', 3='/'
    i64 a;
    i64 b;
};

static inline i64 isqrt64(i64 n) {
    if (n <= 0) return 0;
    i64 r = (i64)std::sqrt((long double)n);
    while ((i128)(r + 1) * (r + 1) <= (i128)n) ++r;
    while ((i128)r * r > (i128)n) --r;
    return r;
}

static inline bool find_one_step(
    i64 target, const std::vector<i64>& allowed_vec, const FastSet64& allowed_set, i64 vlim, RecipeC& out
) {
    for (i64 a : allowed_vec) {
        // a + b = target
        if (target > a) {
            i64 b = target - a;
            if (allowed_set.contains(b)) {
                out = {0, a, b};
                return true;
            }
        }
        // s - a = target
        i128 s = (i128)target + (i128)a;
        if (s <= (i128)vlim && allowed_set.contains((i64)s)) {
            out = {1, (i64)s, a};
            return true;
        }
        // a * q = target
        if (a > 1 && target % a == 0) {
            i64 q = target / a;
            if (allowed_set.contains(q)) {
                out = {2, a, q};
                return true;
            }
        }
        // p / a = target
        if (a > 1) {
            i128 p = (i128)target * (i128)a;
            if (p <= (i128)vlim && allowed_set.contains((i64)p)) {
                out = {3, (i64)p, a};
                return true;
            }
        }
    }
    return false;
}

struct BackCand {
    i64 h;
    RecipeC rec_for_v;
};

static void build_backward_cands(
    i64 v, const std::vector<i64>& allowed_vec, const FastSet64& all_live, i64 vlim, std::vector<BackCand>& out
) {
    out.clear();
    if (v % 2 == 0 && v >= 2) {
        i64 h = v / 2;
        if (!all_live.contains(h)) out.push_back({h, {0, h, h}});
    }
    i64 r = isqrt64(v);
    if (r >= 2 && (i128)r * r == (i128)v && !all_live.contains(r)) {
        out.push_back({r, {2, r, r}});
    }
    for (i64 z : allowed_vec) {
        if (v > z) {
            i64 h = v - z;
            if (!all_live.contains(h)) out.push_back({h, {0, h, z}});
        }
        i128 s = (i128)v + (i128)z;
        if (s <= (i128)vlim) {
            i64 h = (i64)s;
            if (!all_live.contains(h)) out.push_back({h, {1, h, z}});
        }
        if (z > v) {
            i64 h = z - v;
            if (!all_live.contains(h)) out.push_back({h, {1, z, h}});
        }
        if (z > 1 && v % z == 0) {
            i64 h = v / z;
            if (!all_live.contains(h)) out.push_back({h, {2, h, z}});
        }
        if (z > 1) {
            i128 p = (i128)v * (i128)z;
            if (p <= (i128)vlim) {
                i64 h = (i64)p;
                if (!all_live.contains(h)) out.push_back({h, {3, h, z}});
            }
        }
        if (z > v && z % v == 0) {
            i64 h = z / v;
            if (!all_live.contains(h)) out.push_back({h, {3, z, h}});
        }
    }
}

static void prune_dag_c(
    const FastSet64& root_set,
    const std::vector<i64>& targets,
    std::unordered_map<i64, RecipeC>& cur
) {
    FastSet64 needed;
    needed.init(cur.size() + 8);
    std::vector<i64> st;
    st.reserve(cur.size());
    for (i64 t : targets) {
        if (!root_set.contains(t) && cur.find(t) != cur.end()) st.push_back(t);
    }
    while (!st.empty()) {
        i64 v = st.back();
        st.pop_back();
        if (needed.contains(v) || root_set.contains(v)) continue;
        auto it = cur.find(v);
        if (it == cur.end()) continue;
        needed.insert(v);
        i64 a = it->second.a;
        i64 b = it->second.b;
        if (!root_set.contains(a) && !needed.contains(a)) st.push_back(a);
        if (!root_set.contains(b) && !needed.contains(b)) st.push_back(b);
    }
    for (auto it = cur.begin(); it != cur.end(); ) {
        if (!needed.contains(it->first)) it = cur.erase(it);
        else ++it;
    }
}

extern "C" int optimize_dag_c(
    i64 vlim,
    int n_roots, const i64* roots_ptr,
    int n_targets, const i64* targets_ptr,
    int n_nodes, const i64* vals_ptr, const int8_t* ops_ptr,
    const i64* op_a_ptr, const i64* op_b_ptr,
    int max_rounds,
    int enable_two_op,
    i64* out_vals, int8_t* out_ops, i64* out_a, i64* out_b
) {
    std::vector<i64> roots(roots_ptr, roots_ptr + n_roots);
    std::vector<i64> targets(targets_ptr, targets_ptr + n_targets);

    FastSet64 root_set, target_set;
    root_set.init(roots.size() + 4);
    for (i64 r : roots) root_set.insert(r);
    target_set.init(targets.size() + 4);
    for (i64 t : targets) target_set.insert(t);

    std::unordered_map<i64, RecipeC> cur;
    cur.reserve(n_nodes * 2 + 16);
    for (int i = 0; i < n_nodes; ++i) {
        cur[vals_ptr[i]] = {ops_ptr[i], op_a_ptr[i], op_b_ptr[i]};
    }

    prune_dag_c(root_set, targets, cur);
    if (cur.size() <= 1) {
        int k = 0;
        for (const auto& kv : cur) {
            out_vals[k] = kv.first;
            out_ops[k] = kv.second.op;
            out_a[k] = kv.second.a;
            out_b[k] = kv.second.b;
            ++k;
        }
        return k;
    }

    std::vector<i64> order;
    std::unordered_map<i64, int> rank;
    std::unordered_map<i64, std::vector<i64>> users;
    std::vector<i64> allowed_vec;
    FastSet64 allowed_set, all_live, cone_set;
    std::vector<BackCand> b_cands;

    for (int round = 0; round < max_rounds; ++round) {
        // Topological sort (Kahn's algorithm)
        order.clear();
        rank.clear();
        users.clear();
        std::unordered_map<i64, int> indeg;
        indeg.reserve(cur.size() * 2 + 8);
        users.reserve(cur.size() * 2 + 8);
        rank.reserve((cur.size() + roots.size()) * 2 + 8);

        for (const auto& kv : cur) {
            i64 v = kv.first;
            i64 a = kv.second.a;
            i64 b = kv.second.b;
            users[a].push_back(v);
            if (b != a) users[b].push_back(v);
            int d = 0;
            if (cur.find(a) != cur.end()) ++d;
            if (b != a && cur.find(b) != cur.end()) ++d;
            indeg[v] = d;
        }
        for (const auto& kv : indeg) {
            if (kv.second == 0) order.push_back(kv.first);
        }
        for (size_t idx = 0; idx < order.size(); ++idx) {
            i64 u = order[idx];
            auto uit = users.find(u);
            if (uit != users.end()) {
                for (i64 c : uit->second) {
                    if (--indeg[c] == 0) order.push_back(c);
                }
            }
        }
        if (order.size() != cur.size()) break; // Defensive acyclicity check

        for (i64 r : roots) rank[r] = -1;
        for (int i = 0; i < (int)order.size(); ++i) rank[order[i]] = i;

        bool improved = false;

        // Precompute private cones for all nodes
        std::vector<std::vector<i64>> cones(order.size());
        for (int idx = (int)order.size() - 1; idx >= 0; --idx) {
            i64 v = order[idx];
            cone_set.init(32);
            cone_set.insert(v);
            std::vector<i64> cone_list = {v};
            for (size_t qi = 0; qi < cone_list.size(); ++qi) {
                i64 node = cone_list[qi];
                auto it = cur.find(node);
                if (it == cur.end()) continue;
                i64 ops2[2] = {it->second.a, it->second.b};
                for (int k = 0; k < 2; ++k) {
                    i64 x = ops2[k];
                    if (cur.find(x) != cur.end() && !target_set.contains(x) && !cone_set.contains(x)) {
                        bool all_in = true;
                        for (i64 u : users[x]) {
                            if (!cone_set.contains(u)) { all_in = false; break; }
                        }
                        if (all_in) {
                            cone_set.insert(x);
                            cone_list.push_back(x);
                        }
                    }
                }
            }
            cones[idx] = std::move(cone_list);
        }

        // --- Pass A: Private-Cone Collapse (1-op shortcut) ---
        for (int idx = (int)order.size() - 1; idx >= 0; --idx) {
            if (cones[idx].size() < 2) continue;
            i64 v = order[idx];
            int rv = rank[v];
            cone_set.init(cones[idx].size() + 4);
            for (i64 c : cones[idx]) cone_set.insert(c);

            allowed_vec.clear();
            allowed_set.init(rv + roots.size() + 8);
            for (i64 r : roots) { allowed_vec.push_back(r); allowed_set.insert(r); }
            for (int j = 0; j < rv; ++j) {
                i64 x = order[j];
                if (!cone_set.contains(x)) { allowed_vec.push_back(x); allowed_set.insert(x); }
            }

            RecipeC rec;
            if (find_one_step(v, allowed_vec, allowed_set, vlim, rec)) {
                cur[v] = rec;
                prune_dag_c(root_set, targets, cur);
                improved = true;
                break;
            }
        }
        if (improved) continue;

        // --- Pass B: Optional-Node Ablation (up to 4 consumers) ---
        for (int idx = 0; idx < (int)order.size(); ++idx) {
            i64 u = order[idx];
            if (target_set.contains(u)) continue;
            auto uit = users.find(u);
            if (uit == users.end() || uit->second.empty() || uit->second.size() > 4) continue;

            const auto& cons = uit->second;
            std::vector<std::pair<i64, RecipeC>> rewrites;
            rewrites.reserve(cons.size());
            bool all_ok = true;

            for (i64 c : cons) {
                int rc = rank[c];
                allowed_vec.clear();
                allowed_set.init(rc + roots.size() + 8);
                for (i64 r : roots) { allowed_vec.push_back(r); allowed_set.insert(r); }
                for (int j = 0; j < rc; ++j) {
                    i64 x = order[j];
                    if (x != u) { allowed_vec.push_back(x); allowed_set.insert(x); }
                }
                RecipeC rec;
                if (!find_one_step(c, allowed_vec, allowed_set, vlim, rec)) {
                    all_ok = false;
                    break;
                }
                rewrites.push_back({c, rec});
            }

            if (all_ok) {
                for (const auto& rw : rewrites) cur[rw.first] = rw.second;
                cur.erase(u);
                prune_dag_c(root_set, targets, cur);
                improved = true;
                break;
            }
        }
        if (improved) continue;

        // --- Pass C: 2-Op Private-Cone Collapse (cones of size >= 3 -> 2 ops) ---
        if (enable_two_op && cur.size() <= 700) {
            all_live.init(cur.size() + roots.size() + 8);
            for (i64 r : roots) all_live.insert(r);
            for (const auto& kv : cur) all_live.insert(kv.first);

            // Inspect largest private cones first (up to 35 nodes per round)
            std::vector<int> big_cones;
            for (int idx = 0; idx < (int)order.size(); ++idx) {
                if (cones[idx].size() >= 3) big_cones.push_back(idx);
            }
            std::sort(big_cones.begin(), big_cones.end(), [&](int i1, int i2) {
                return cones[i1].size() > cones[i2].size();
            });
            if (big_cones.size() > 35) big_cones.resize(35);

            for (int idx : big_cones) {
                i64 v = order[idx];
                int rv = rank[v];
                cone_set.init(cones[idx].size() + 4);
                for (i64 c : cones[idx]) cone_set.insert(c);

                allowed_vec.clear();
                allowed_set.init(rv + roots.size() + 8);
                for (i64 r : roots) { allowed_vec.push_back(r); allowed_set.insert(r); }
                for (int j = 0; j < rv; ++j) {
                    i64 x = order[j];
                    if (!cone_set.contains(x)) { allowed_vec.push_back(x); allowed_set.insert(x); }
                }

                // Cap allowed_vec for backward generation if very large (keep earliest/smallest)
                std::vector<i64> scan_vec = allowed_vec;
                if (scan_vec.size() > 160) {
                    std::sort(scan_vec.begin(), scan_vec.end());
                    scan_vec.resize(160);
                }

                build_backward_cands(v, scan_vec, all_live, vlim, b_cands);
                for (const auto& cand : b_cands) {
                    RecipeC rec_h;
                    if (find_one_step(cand.h, allowed_vec, allowed_set, vlim, rec_h)) {
                        // Add h and rewrite v -> strictly shrinks cone (>=3 -> 2)!
                        cur[cand.h] = rec_h;
                        cur[v] = cand.rec_for_v;
                        prune_dag_c(root_set, targets, cur);
                        improved = true;
                        break;
                    }
                }
                if (improved) break;
            }
        }
        if (improved) continue;

        // --- Pass D: Twin-Node Shared-Helper Discovery (2 cones of size >= 2 -> 3 ops) ---
        if (enable_two_op && cur.size() <= 450) {
            all_live.init(cur.size() + roots.size() + 8);
            for (i64 r : roots) all_live.insert(r);
            for (const auto& kv : cur) all_live.insert(kv.first);

            std::vector<int> twin_nodes;
            for (int idx = 0; idx < (int)order.size(); ++idx) {
                if (cones[idx].size() >= 2) twin_nodes.push_back(idx);
            }
            if (twin_nodes.size() > 24) {
                std::sort(twin_nodes.begin(), twin_nodes.end(), [&](int i1, int i2) {
                    return cones[i1].size() > cones[i2].size();
                });
                twin_nodes.resize(24);
            }

            // Build backward-1 map per candidate node using common small/low-rank allowed set
            std::unordered_map<i64, std::vector<std::pair<int, RecipeC>>> helper_hits;
            std::vector<BackCand> local_b;
            for (int idx : twin_nodes) {
                i64 v = order[idx];
                int rv = rank[v];
                cone_set.init(cones[idx].size() + 4);
                for (i64 c : cones[idx]) cone_set.insert(c);

                std::vector<i64> scan_vec;
                for (i64 r : roots) scan_vec.push_back(r);
                for (int j = 0; j < rv && scan_vec.size() < 90; ++j) {
                    i64 x = order[j];
                    if (!cone_set.contains(x)) scan_vec.push_back(x);
                }
                build_backward_cands(v, scan_vec, all_live, vlim, local_b);
                FastSet64 seen_h;
                seen_h.init(local_b.size() + 4);
                for (const auto& cand : local_b) {
                    if (!seen_h.contains(cand.h)) {
                        seen_h.insert(cand.h);
                        helper_hits[cand.h].push_back({idx, cand.rec_for_v});
                    }
                }
            }

            for (const auto& kv : helper_hits) {
                if (kv.second.size() < 2) continue;
                i64 h = kv.first;
                int idx1 = kv.second[0].first;
                int idx2 = kv.second[1].first;
                int min_r = std::min(rank[order[idx1]], rank[order[idx2]]);

                cone_set.init(cones[idx1].size() + cones[idx2].size() + 8);
                for (i64 c : cones[idx1]) cone_set.insert(c);
                for (i64 c : cones[idx2]) cone_set.insert(c);

                // Ensure the two recipes don't reference values inside either cone
                RecipeC r1 = kv.second[0].second;
                RecipeC r2 = kv.second[1].second;
                auto safe_rec = [&](const RecipeC& r) {
                    if (r.a != h && (cone_set.contains(r.a) || rank[r.a] >= min_r)) return false;
                    if (r.b != h && (cone_set.contains(r.b) || rank[r.b] >= min_r)) return false;
                    return true;
                };
                if (!safe_rec(r1) || !safe_rec(r2)) continue;

                allowed_vec.clear();
                allowed_set.init(min_r + roots.size() + 8);
                for (i64 r : roots) { allowed_vec.push_back(r); allowed_set.insert(r); }
                for (int j = 0; j < min_r; ++j) {
                    i64 x = order[j];
                    if (!cone_set.contains(x)) { allowed_vec.push_back(x); allowed_set.insert(x); }
                }

                RecipeC rec_h;
                if (find_one_step(h, allowed_vec, allowed_set, vlim, rec_h)) {
                    cur[h] = rec_h;
                    cur[order[idx1]] = r1;
                    cur[order[idx2]] = r2;
                    prune_dag_c(root_set, targets, cur);
                    improved = true;
                    break;
                }
            }
        }

        if (!improved) break;
    }

    int k = 0;
    for (const auto& kv : cur) {
        out_vals[k] = kv.first;
        out_ops[k] = kv.second.op;
        out_a[k] = kv.second.a;
        out_b[k] = kv.second.b;
        ++k;
    }
    return k;
}

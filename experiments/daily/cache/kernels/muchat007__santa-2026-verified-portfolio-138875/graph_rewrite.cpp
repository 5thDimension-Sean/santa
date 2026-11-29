// SPDX-License-Identifier: Apache-2.0
// Search exact arithmetic identities across a whole calculator program.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using Value = int64_t;
struct Rule { char op; int first, second; };
struct Node { Value value; Rule rule; };
using Graph = std::vector<Node>;
using Clock = std::chrono::steady_clock;
constexpr Rule seed_rule{0, -1, -1};

template<class Offer>
void arithmetic(Value left, Value right, Value limit, int a, int b, Offer offer) {
    if (left + right <= limit) offer(left + right, Rule{'+', a, b});
    if (left <= limit / right) offer(left * right, Rule{'*', a, b});
    if (left < right) { std::swap(left, right); std::swap(a, b); }
    if (left != right) offer(left - right, Rule{'-', a, b});
    if (left % right == 0) offer(left / right, Rule{'/', a, b});
}

template<class Offer>
void inverse(Value t, Value a, Value limit, Offer offer) {
    if (a < t) offer(t - a, '+', false);
    if (a > t) offer(a - t, '-', false);
    if (t + a <= limit) offer(t + a, '-', true);
    if (t % a == 0) offer(t / a, '*', false);
    if (a % t == 0) offer(a / t, '/', false);
    if (t <= limit / a) offer(t * a, '/', true);
}

Value apply(Rule rule, Value a, Value b) {
    switch (rule.op) {
        case '+': return a + b;
        case '-': return a - b;
        case '*': return a * b;
        default: return a / b;
    }
}

struct Tape {
    std::vector<std::array<int, 4>> instructions;
    bool valid = false;
};

Tape compile(const Graph& g, const std::vector<int>& roots, int seeds, int schedule) {
    const int n = g.size();
    std::vector<int> indegree(n), uses(n), position(n, -1), location(n, -1);
    std::vector<std::vector<int>> consumers(n);
    std::vector<int> stack = roots;
    int live_writes = 0;
    for (size_t i = 0; i < stack.size(); ++i) {
        const int node = stack[i];
        if (position[node] != -1) continue;
        position[node] = node;
        const auto rule = g[node].rule;
        if (!rule.op) continue;
        ++live_writes;
        for (int operand : {rule.first, rule.second}) {
            if (operand >= seeds) {
                ++indegree[node];
                consumers[operand].push_back(node);
            }
            ++uses[operand];
            stack.push_back(operand);
        }
    }
    if (schedule != 0) {
        std::vector<bool> visited(n);
        int priority = 0;
        auto assign = [&](auto&& self, int node) -> void {
            if (visited[node]) return;
            visited[node] = true;
            const auto rule = g[node].rule;
            if (rule.op) {
                self(self, schedule % 2 ? rule.first : rule.second);
                self(self, schedule % 2 ? rule.second : rule.first);
            }
            position[node] = priority++;
        };
        for (size_t i = 0; i < roots.size(); ++i)
            assign(assign, roots[schedule < 3 ? i : roots.size() - 1 - i]);
    }
    using Entry = std::pair<int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> ready;
    uint64_t occupied = 0;
    for (int i = 0; i < seeds; ++i)
        if (uses[i]) { location[i] = i; occupied |= uint64_t{1} << i; }
    for (int i = seeds; i < n; ++i)
        if (position[i] >= 0 && !indegree[i]) ready.emplace(position[i], i);
    Tape result;
    while (!ready.empty()) {
        const auto [priority, node] = ready.top(); ready.pop();
        const auto rule = g[node].rule;
        const int left = location[rule.first], right = location[rule.second];
        if (left < 0 || right < 0) return {};
        if (!--uses[rule.first]) occupied &= ~(uint64_t{1} << left);
        if (!--uses[rule.second]) occupied &= ~(uint64_t{1} << right);
        const uint64_t vacant = ~occupied & ((uint64_t{1} << 48) - 1);
        if (!vacant) return {};
        const int target = __builtin_ctzll(vacant);
        result.instructions.push_back({rule.op, left, right, target});
        location[node] = target;
        if (uses[node]) occupied |= uint64_t{1} << target;
        for (int consumer : consumers[node])
            if (!--indegree[consumer]) ready.emplace(position[consumer], consumer);
    }
    result.valid = int(result.instructions.size()) == live_writes;
    return result;
}

struct Option { Rule rule; Value value; };
struct Entry { std::array<Rule, 4> rules; int count = 0; };
using Closure = std::unordered_map<Value, Entry>;

class Search {
    Graph graph;
    std::vector<int> roots;
    Value limit;
    int seeds;
    Clock::time_point deadline;
    Tape best;
    Graph neutral;
    uint64_t neutral_rank = 0;
    uint64_t salt;
    int neutral_rounds;

    bool expired() const { return Clock::now() >= deadline; }

    void attempt(int root, Rule rule, const std::vector<Option>& extra, size_t max_cost,
                 int other = -1, Rule other_rule = seed_rule) {
        Graph trial = graph;
        trial[root].rule = rule;
        if (other >= 0) trial[other].rule = other_rule;
        for (auto option : extra) trial.push_back({option.value, option.rule});
        std::vector<bool> live(trial.size());
        int writes = 0;
        auto count = [&](auto&& self, int node) -> void {
            if (live[node]) return;
            live[node] = true;
            const auto r = trial[node].rule;
            if (!r.op) return;
            ++writes;
            self(self, r.first);
            self(self, r.second);
        };
        for (int goal : roots) count(count, goal);
        const bool cheaper = size_t(writes) <= max_cost;
        if (!cheaper) {
            if (!neutral_rounds || extra.empty() || size_t(writes) != best.instructions.size()) return;
            uint64_t rank = uint64_t(trial[root].value) ^ salt;
            for (auto helper : extra)
                rank ^= uint64_t(helper.value) + 0x9e3779b97f4a7c15ULL + (rank << 6) + (rank >> 2);
            rank ^= rank >> 30;
            rank *= 0xbf58476d1ce4e5b9ULL;
            rank ^= rank >> 27;
            if (rank <= neutral_rank) return;
            for (int schedule = 0; schedule < 5; ++schedule) {
                auto tape = compile(trial, roots, seeds, schedule);
                if (tape.valid && tape.instructions.size() == best.instructions.size()) {
                    neutral_rank = rank;
                    neutral = std::move(trial);
                    return;
                }
            }
            return;
        }
        for (int schedule = 0; schedule < 5; ++schedule) {
            auto tape = compile(trial, roots, seeds, schedule);
            if (!tape.valid) continue;
            if (tape.instructions.size() <= max_cost && tape.instructions.size() < best.instructions.size()) {
                best = std::move(tape);
                graph = std::move(trial);
            }
            return;
        }
    }

    bool round(int wide_roots) {
        const int n = graph.size();
        std::vector<int> uses(n);
        std::vector<std::vector<int>> consumers(n);
        std::vector<bool> live(n);
        std::vector<int> stack = roots, nodes;
        for (size_t j = 0; j < stack.size(); ++j) {
            int i = stack[j];
            if (live[i]) continue;
            live[i] = true;
            nodes.push_back(i);
            auto rule = graph[i].rule;
            if (!rule.op) continue;
            for (int a : {rule.first, rule.second}) {
                ++uses[a]; consumers[a].push_back(i); stack.push_back(a);
            }
        }
        for (int target : roots) ++uses[target];
        std::sort(nodes.begin(), nodes.end());
        std::unordered_map<Value, int> known;
        for (int i : nodes) known.emplace(graph[i].value, i);
        Closure closure;
        closure.reserve(nodes.size() * nodes.size());
        for (int i : nodes) for (int j : nodes) {
            if (j > i) break;
            arithmetic(graph[i].value, graph[j].value, limit, i, j, [&](Value value, Rule rule) {
                if (value == graph[i].value || value == graph[j].value) return;
                auto& entry = closure[value];
                if (entry.count < int(entry.rules.size())) entry.rules[entry.count++] = rule;
            });
        }
        // Rank work by the number of private parent writes that might disappear.
        std::vector<std::pair<int, int>> ordered;
        for (int i : nodes) {
            if (i < seeds) continue;
            auto counts = uses;
            std::vector<int> pending{graph[i].rule.first, graph[i].rule.second};
            int gain = 0;
            for (size_t j = 0; j < pending.size(); ++j) {
                int a = pending[j];
                if (--counts[a] || a < seeds) continue;
                ++gain;
                pending.push_back(graph[a].rule.first);
                pending.push_back(graph[a].rule.second);
            }
            if (gain) ordered.emplace_back(-gain, i);
        }
        std::sort(ordered.begin(), ordered.end());
        int wide = 0;
        struct SharedUse { int root, anchor; Rule rule; };
        std::unordered_map<Value, std::vector<SharedUse>> shared;
        for (auto work : ordered) {
            const auto [cost, root] = work;
            if (expired()) return false;
            std::vector<bool> blocked(n);
            std::vector<int> pending{root};
            blocked[root] = true;
            for (size_t j = 0; j < pending.size(); ++j) for (int x : consumers[pending[j]]) {
                if (blocked[x]) continue;
                blocked[x] = true; pending.push_back(x);
            }
            const Value target = graph[root].value;
            const auto starting_cost = best.instructions.size();
            const auto incumbent = graph[root].rule;
            const auto offer = [&](int a, int b, char op, bool flip, const std::vector<Option>& extra) {
                if (flip) std::swap(a, b);
                if (extra.empty() && (op == incumbent.op && a == incumbent.first && b == incumbent.second)) return;
                attempt(root, Rule{op, a, b}, extra, starting_cost - 1);
            };
            const auto allowed = [&](Value value, std::array<Rule, 4>& candidates) {
                auto found = closure.find(value);
                if (found == closure.end()) return 0;
                int count = 0;
                for (int j = 0; j < found->second.count; ++j) {
                    auto rule = found->second.rules[j];
                    if (!blocked[rule.first] && !blocked[rule.second]) candidates[count++] = rule;
                }
                return count;
            };
            for (int a : nodes) {
                if (blocked[a]) continue;
                const auto value = graph[a].value;
                inverse(target, value, limit, [&](Value b, char op, bool flip) {
                    if (best.instructions.size() < starting_cost) return;
                    auto other = known.find(b);
                    if (other != known.end() && !blocked[other->second]) {
                        offer(a, other->second, op, flip, {});
                    } else if (b != target && b != value && other == known.end()) {
                        std::array<Rule, 4> options;
                        int count = allowed(b, options);
                        if (cost < -1) {
                            for (int j = 0; j < count && best.instructions.size() == starting_cost; ++j)
                                offer(a, n, op, flip, {{options[j], b}});
                        }
                        if (!count || best.instructions.size() < starting_cost) return;
                        const Rule use = flip ? Rule{op, n, a} : Rule{op, a, n};
                        auto& seen = shared[b];
                        for (auto previous : seen) {
                            if (previous.root == root || blocked[previous.root] || blocked[previous.anchor]) continue;
                            // Scheduling rejects a cycle involving the second root.
                            for (int j = 0; j < count && best.instructions.size() == starting_cost; ++j)
                                attempt(root, use, {{options[j], b}}, starting_cost - 1, previous.root, previous.rule);
                        }
                        if (seen.size() < 8 && best.instructions.size() == starting_cost)
                            seen.push_back({root, a, use});
                    }
                });
                if (best.instructions.size() < starting_cost) return true;
            }
            if (cost >= -2 || wide++ >= wide_roots) continue;
            for (const auto& item : closure) {
                const Value a = item.first;
                if (a == target || known.count(a)) continue;
                inverse(target, a, limit, [&](Value b, char op, bool flip) {
                    if (b == target || b < a || known.count(b) || best.instructions.size() < starting_cost) return;
                    std::array<Rule, 4> left, right;
                    int nl = allowed(a, left), nr = allowed(b, right);
                    for (int i = 0; i < nl && best.instructions.size() == starting_cost; ++i) {
                        if (a == b) {
                            offer(n, n, op, flip, {{left[i], a}});
                            continue;
                        }
                        for (int j = 0; j < nr && best.instructions.size() == starting_cost; ++j)
                            offer(n, n + 1, op, flip, {{left[i], a}, {right[j], b}});
                    }
                });
                if (best.instructions.size() < starting_cost) return true;
            }
            if (cost >= -3) continue;
            // t = q*m +/- r. Search for a two-write q using the exact
            // complement of a resident value and a one-write intermediate.
            for (int m : nodes) {
                const Value multiplier = graph[m].value;
                if (blocked[m] || multiplier < 2 || multiplier > target / 2) continue;
                for (int r : nodes) {
                    if (blocked[r]) continue;
                    const Value residue = graph[r].value;
                    for (char sign : {'+', '-'}) {
                        const Value product = sign == '+' ? target - residue : target + residue;
                        if (product <= 0 || product > limit || product % multiplier) continue;
                        const Value q = product / multiplier;
                        if (q == target || q == product || known.count(q) || closure.count(q)) continue;
                        for (int a : nodes) {
                            if (blocked[a]) continue;
                            inverse(q, graph[a].value, limit, [&](Value b, char op, bool flip) {
                                if (best.instructions.size() < starting_cost || b == target ||
                                    b == product || b == q || known.count(b)) return;
                                std::array<Rule, 4> options;
                                int count = allowed(b, options);
                                const Rule q_rule = flip ? Rule{op, n, a} : Rule{op, a, n};
                                for (int j = 0; j < count && best.instructions.size() == starting_cost; ++j)
                                    offer(n + 2, r, sign, false, {{options[j], b}, {q_rule, q},
                                          {Rule{'*', n + 1, m}, product}});
                            });
                            if (best.instructions.size() < starting_cost) return true;
                        }
                    }
                }
                if (expired()) return false;
            }
        }
        return false;
    }

public:
    Search(Graph initial, std::vector<int> goals, Value cap, int nseed, Tape incumbent,
           int ms, int walks, uint64_t seed)
        : graph(std::move(initial)), roots(std::move(goals)), limit(cap), seeds(nseed),
          deadline(Clock::now() + std::chrono::milliseconds(ms)), best(std::move(incumbent)),
          salt(seed), neutral_rounds(walks) {}

    Tape run(int wide_roots) {
        for (int schedule = 0; schedule < 5; ++schedule) {
            auto compiled = compile(graph, roots, seeds, schedule);
            if (compiled.valid && compiled.instructions.size() < best.instructions.size()) best = std::move(compiled);
        }
        while (!expired()) {
            neutral.clear();
            neutral_rank = 0;
            if (round(wide_roots)) continue;
            if (neutral.empty() || !neutral_rounds) break;
            graph = std::move(neutral);
            salt = salt * 0x9e3779b97f4a7c15ULL + 1;
            --neutral_rounds;
        }
        return best;
    }
};

int main(int argc, char** argv) {
    const int milliseconds = argc > 1 ? std::stoi(argv[1]) : 100;
    const int wide_roots = argc > 2 ? std::stoi(argv[2]) : 32;
    const int walks = argc > 3 ? std::stoi(argv[3]) : 0;
    const uint64_t seed = argc > 4 ? std::stoull(argv[4]) : 1;
    std::string id;
    Value limit;
    int seeds, num_targets;
    while (std::cin >> id >> limit >> seeds >> num_targets) {
        Graph graph;
        std::unordered_map<Value, int> first;
        std::array<int, 48> bank{};
        for (int i = 0; i < seeds; ++i) {
            Value value; std::cin >> value;
            bank[i] = i;
            first.emplace(value, i);
            graph.push_back({value, seed_rule});
        }
        std::vector<Value> targets(num_targets);
        for (auto& value : targets) std::cin >> value;
        int length; std::cin >> length;
        Tape original;
        for (int i = 0; i < length; ++i) {
            char op; int a, b, dest;
            std::cin >> op >> a >> b >> dest;
            original.instructions.push_back({op, a, b, dest});
            const Rule rule{op, bank[a], bank[b]};
            const Value value = apply(rule, graph[rule.first].value, graph[rule.second].value);
            auto [found, inserted] = first.emplace(value, graph.size());
            if (inserted) graph.push_back({value, rule});
            bank[dest] = found->second;
        }
        std::vector<int> roots;
        for (Value t : targets) roots.push_back(first.at(t));
        auto result = Search(std::move(graph), std::move(roots), limit, seeds,
                             std::move(original), milliseconds, walks, seed).run(wide_roots);
        std::cout << id << " [";
        for (size_t i = 0; i < result.instructions.size(); ++i) {
            auto [op, a, b, dest] = result.instructions[i];
            if (i) std::cout << ',';
            std::cout << "[\"" << char(op) << "\"," << a << ',' << b << ',' << dest << ']';
        }
        std::cout << "]\n" << std::flush;
    }
}

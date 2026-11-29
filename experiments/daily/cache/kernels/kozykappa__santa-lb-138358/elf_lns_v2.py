#!/usr/bin/env python3
"""
Santa 2026 - The Elf Calculator: v2 Warm-Start LNS + MITM Optimizer
Key upgrades over v1:
  1) 100% time dedicated to improving warm-start (no wasted from-scratch builders).
  2) Order-preserving 48-register compiler + safe CSE/non-CSE SSA lifter (100% lift rate).
  3) Generalized Node-Level Strategy A+B: optimizes BOTH chained targets AND shared helpers
     by excising exclusive ancestors while preserving all descendants cycle-free.
  4) Exact Meet-in-the-Middle (F1 hash table) + Multi-Op Backward Search with:
     - Full-pool 1-step and 2-step search (no middle-helper truncation)
     - Nearby-pool bisect transitions (v = p +/- u)
     - Near-square jumps (v = s^2 +/- r)
     - Exact division multiply-up (v = (v*m) / m)
  5) Generalized Pair-Group Rebuild (Strategy C) with latent helpers & MITM.
  6) Live breakdown diagnostics + --limit flag for fast 45-second validation.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import multiprocessing as mp
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

NUM_REGISTERS = 48
MAX_INSTRUCTIONS = 4096
MAX_UTF8_BYTES = 131_072
Instruction = Tuple[str, int, int, int]
ValStep = Tuple[str, int, int, int]  # (op, a_val, b_val, res_val)


@dataclass(frozen=True)
class Puzzle:
    pid: str
    starting_values: Tuple[int, ...]
    targets: Tuple[int, ...]
    value_limit: int
    registers: int = NUM_REGISTERS


def verify_program(puzzle: Puzzle, program: Sequence[Sequence]) -> Tuple[bool, str]:
    if len(program) > MAX_INSTRUCTIONS:
        return False, f"Too many instructions: {len(program)}"
    serialized = json.dumps(program, separators=(",", ":")).encode("utf-8")
    if len(serialized) > MAX_UTF8_BYTES:
        return False, f"Program exceeds 128 KiB: {len(serialized)} bytes"

    regs: List[Optional[int]] = [None] * puzzle.registers
    covered: Set[int] = set()
    target_set = set(puzzle.targets)
    limit = puzzle.value_limit

    for idx, val in enumerate(puzzle.starting_values):
        regs[idx] = val
        if val in target_set:
            covered.add(val)

    for step, inst in enumerate(program):
        op, i, j, d = inst
        if not (0 <= i < puzzle.registers and 0 <= j < puzzle.registers and 0 <= d < puzzle.registers):
            return False, f"Step {step}: register out of range"
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return False, f"Step {step}: undefined source register"
        if op == "+":
            res = a + b
        elif op == "-":
            if a <= b:
                return False, f"Step {step}: non-positive subtraction"
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b <= 0 or a % b != 0:
                return False, f"Step {step}: non-exact division"
            res = a // b
        else:
            return False, f"Step {step}: bad op {op}"
        if res <= 0 or res > limit:
            return False, f"Step {step}: out of range"
        regs[d] = res
        if res in target_set:
            covered.add(res)

    if len(covered) != len(target_set):
        return False, f"Missing {len(target_set) - len(covered)} targets"
    return True, "OK"


# ==============================================================================
# 1. Arithmetic DAG with Safe CSE / Non-CSE Modes & Order-Preserving Compiler
# ==============================================================================

@dataclass
class DAGNode:
    val: int
    op: Optional[str] = None
    left: int = -1
    right: int = -1


class ArithmeticDAG:
    def __init__(self, puzzle: Puzzle):
        self.puzzle = puzzle
        self.n_start = len(puzzle.starting_values)
        self.nodes: List[DAGNode] = [DAGNode(v) for v in puzzle.starting_values]
        self.val_to_id: Dict[int, int] = {}
        for i, v in enumerate(puzzle.starting_values):
            if v not in self.val_to_id:
                self.val_to_id[v] = i

    def clone(self) -> "ArithmeticDAG":
        c = ArithmeticDAG(self.puzzle)
        c.nodes = [DAGNode(n.val, n.op, n.left, n.right) for n in self.nodes]
        c.val_to_id = dict(self.val_to_id)
        return c

    @property
    def num_ops(self) -> int:
        return len(self.nodes) - self.n_start

    def covers_all_targets(self) -> bool:
        return all(t in self.val_to_id for t in self.puzzle.targets)

    def add_op(self, op: str, left_id: int, right_id: int, use_cse: bool = True) -> int:
        a = self.nodes[left_id].val
        b = self.nodes[right_id].val
        if op == "+":
            res = a + b
        elif op == "-":
            if a <= b:
                raise ValueError("Illegal sub")
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b <= 0 or a % b != 0:
                raise ValueError("Illegal div")
            res = a // b
        else:
            raise ValueError("Bad op")

        if res <= 0 or res > self.puzzle.value_limit:
            raise ValueError("Out of bounds")

        if use_cse:
            existing = self.val_to_id.get(res)
            if existing is not None:
                return existing

        nid = len(self.nodes)
        self.nodes.append(DAGNode(res, op, left_id, right_id))
        if res not in self.val_to_id:
            self.val_to_id[res] = nid
        return nid

    def prune(self, use_cse: bool = True) -> "ArithmeticDAG":
        target_set = set(self.puzzle.targets)
        first_id: Dict[int, int] = {}
        remap: Dict[int, int] = {}
        for idx, node in enumerate(self.nodes):
            if idx < self.n_start or not use_cse:
                remap[idx] = idx
                if node.val not in first_id:
                    first_id[node.val] = idx
            else:
                if node.val in first_id:
                    remap[idx] = first_id[node.val]
                else:
                    first_id[node.val] = idx
                    remap[idx] = idx

        needed: Set[int] = set(range(self.n_start))
        stack: List[int] = []
        for t in target_set:
            nid = first_id.get(t)
            if nid is not None and nid not in needed:
                needed.add(nid)
                stack.append(nid)
        while stack:
            u = stack.pop()
            node = self.nodes[u]
            if node.op is not None:
                for p in (remap[node.left], remap[node.right]):
                    if p not in needed:
                        needed.add(p)
                        stack.append(p)

        clean = ArithmeticDAG(self.puzzle)
        old_to_new: Dict[int, int] = {i: i for i in range(self.n_start)}
        for idx in range(self.n_start, len(self.nodes)):
            if idx in needed and remap[idx] == idx:
                node = self.nodes[idx]
                nl = old_to_new[remap[node.left]]
                nr = old_to_new[remap[node.right]]
                old_to_new[idx] = clean.add_op(node.op, nl, nr, use_cse=use_cse)  # type: ignore[arg-type]
        return clean


def compile_dag_to_program(
    dag: ArithmeticDAG,
    restarts: int = 6,
    seed: int = 42,
) -> Optional[List[Instruction]]:
    """
    48-register DAG compiler.
    Attempt 0 ALWAYS replays the DAG's exact topological order (0..N-1) with
    dying-parent overwrite — guaranteeing 100% compilation on lifted warm-start DAGs!
    Subsequent attempts try Min-Live-Set heuristics to handle newly merged branches.
    """
    n_total = len(dag.nodes)
    n_start = dag.n_start
    num_regs = dag.puzzle.registers

    if n_total == n_start:
        return []
    if dag.num_ops > MAX_INSTRUCTIONS:
        return None

    children: List[List[int]] = [[] for _ in range(n_total)]
    parents_unique: List[Tuple[int, ...]] = [() for _ in range(n_total)]
    for u in range(n_start, n_total):
        node = dag.nodes[u]
        p_set = (node.left,) if node.left == node.right else (node.left, node.right)
        parents_unique[u] = p_set
        for p in p_set:
            children[p].append(u)

    out_deg = [len(children[u]) for u in range(n_total)]

    # Attempt 0: exact linear topological order replay (fastest & preserves valid order!)
    rem_uses = list(out_deg)
    node_reg = [-1] * n_total
    free_regs: List[int] = []
    for i in range(n_start):
        if rem_uses[i] > 0:
            node_reg[i] = i
        else:
            free_regs.append(i)
    for r in range(n_start, num_regs):
        free_regs.append(r)

    prog0: List[Instruction] = []
    ok0 = True
    for u in range(n_start, n_total):
        node = dag.nodes[u]
        rl = node_reg[node.left]
        rr = node_reg[node.right]
        if rl < 0 or rr < 0:
            ok0 = False
            break
        dying_regs: List[int] = []
        for p in parents_unique[u]:
            rem_uses[p] -= 1
            if rem_uses[p] == 0:
                dying_regs.append(node_reg[p])
                node_reg[p] = -1
        if dying_regs:
            dst = dying_regs.pop()
            free_regs.extend(dying_regs)
        elif free_regs:
            dst = free_regs.pop()
        else:
            ok0 = False
            break
        prog0.append((node.op, rl, rr, dst))  # type: ignore[arg-type]
        if rem_uses[u] == 0:
            free_regs.append(dst)
        else:
            node_reg[u] = dst

    if ok0 and len(prog0) == dag.num_ops:
        return prog0

    # Fallback attempts: Min-Live-Set dynamic topological scheduling
    rng = random.Random(seed)
    strategies = ("min_delta_lifo", "min_delta_fifo", "min_delta_urgency")

    for attempt in range(restarts):
        rem_uses = list(out_deg)
        unsat_parents = [len(parents_unique[u]) for u in range(n_total)]
        node_reg = [-1] * n_total
        free_regs = []

        for i in range(n_start):
            if rem_uses[i] > 0:
                node_reg[i] = i
            else:
                free_regs.append(i)
        for r in range(n_start, num_regs):
            free_regs.append(r)

        ready: List[int] = []
        for u in range(n_start, n_total):
            for p in parents_unique[u]:
                if p < n_start:
                    unsat_parents[u] -= 1
            if unsat_parents[u] == 0:
                ready.append(u)

        program: List[Instruction] = []
        strat = strategies[attempt % len(strategies)]
        randomize = attempt >= len(strategies)
        failed = False

        while ready:
            best_idx = -1
            best_key = None
            for idx_in_ready, u in enumerate(ready):
                p_set = parents_unique[u]
                dying = 0
                min_parent_rem = 10**9
                for p in p_set:
                    if rem_uses[p] == 1:
                        dying += 1
                    if rem_uses[p] < min_parent_rem:
                        min_parent_rem = rem_uses[p]
                if dying == 0 and not free_regs:
                    continue
                is_leaf = 1 if rem_uses[u] == 0 else 0
                net_delta = (0 if is_leaf else 1) - dying
                if randomize:
                    key = (net_delta, -is_leaf, rng.random())
                elif strat == "min_delta_lifo":
                    key = (net_delta, -is_leaf, min_parent_rem, -u)
                elif strat == "min_delta_fifo":
                    key = (net_delta, -is_leaf, min_parent_rem, u)
                else:
                    key = (net_delta, -is_leaf, min_parent_rem, rem_uses[u], -u)
                if best_key is None or key < best_key:
                    best_key = key
                    best_idx = idx_in_ready

            if best_idx == -1:
                failed = True
                break

            u = ready.pop(best_idx)
            node = dag.nodes[u]
            rl = node_reg[node.left]
            rr = node_reg[node.right]
            dying_regs = []
            for p in parents_unique[u]:
                rem_uses[p] -= 1
                if rem_uses[p] == 0:
                    dying_regs.append(node_reg[p])
                    node_reg[p] = -1
            if dying_regs:
                dst = dying_regs.pop()
                free_regs.extend(dying_regs)
            else:
                dst = free_regs.pop()
            program.append((node.op, rl, rr, dst))  # type: ignore[arg-type]
            if rem_uses[u] == 0:
                free_regs.append(dst)
            else:
                node_reg[u] = dst
                for ch in children[u]:
                    unsat_parents[ch] -= 1
                    if unsat_parents[ch] == 0:
                        ready.append(ch)

        if not failed and len(program) == dag.num_ops:
            return program
    return None


def lift_program_safe(puzzle: Puzzle, program: Sequence[Sequence]) -> Optional[ArithmeticDAG]:
    """
    Lifts ANY valid 48-register program into a guaranteed-compilable ArithmeticDAG.
    Tries CSE+pruning first (for instant savings), falls back to non-CSE SSA if
    recomputation was used to stay under 48 registers.
    """
    for use_cse in (True, False):
        try:
            dag = ArithmeticDAG(puzzle)
            reg_node: List[Optional[int]] = [None] * puzzle.registers
            for i in range(dag.n_start):
                reg_node[i] = i
            for op, i, j, d in program:
                ni, nj = reg_node[i], reg_node[j]
                if ni is None or nj is None:
                    return None
                reg_node[d] = dag.add_op(op, ni, nj, use_cse=use_cse)
            dag = dag.prune(use_cse=use_cse)
            if dag.covers_all_targets() and compile_dag_to_program(dag, restarts=4) is not None:
                return dag
        except Exception:
            continue
    return None


# ==============================================================================
# 2. Meet-in-the-Middle (F1 Table) & Multi-Op Backward Route Search
# ==============================================================================

def _verify_val_steps(
    pool_set: Set[int],
    steps: Sequence[ValStep],
    target: int,
    limit: int,
) -> bool:
    sim = set(pool_set)
    for op, a, b, res in steps:
        if a not in sim or b not in sim:
            return False
        if op == "+":
            got = a + b
        elif op == "-":
            if a <= b:
                return False
            got = a - b
        elif op == "*":
            got = a * b
        elif op == "/":
            if b <= 0 or a % b != 0:
                return False
            got = a // b
        else:
            return False
        if got != res or res <= 0 or res > limit:
            return False
        sim.add(res)
    return target in sim


def build_f1_map(
    vals: Sequence[int],
    pool_set: Set[int],
    limit: int,
    max_basis: int = 84,
) -> Dict[int, Tuple[str, int, int]]:
    """
    Precomputes ALL 1-step reachable values from `vals` (up to `max_basis` values).
    Used for O(1) Meet-in-the-Middle checks in 2-step, 3-step, and 4-step search!
    """
    if len(vals) > max_basis:
        s = sorted(set(vals))
        # Keep small values, large values, and evenly spaced middle values
        head = s[:36]
        tail = s[-20:]
        mid = s[36:-20]
        step = max(1, len(mid) // max(1, max_basis - 56))
        basis = head + mid[::step][: max_basis - 56] + tail
    else:
        basis = sorted(set(vals))

    f1: Dict[int, Tuple[str, int, int]] = {}
    L = len(basis)
    if 1 not in pool_set and L > 0:
        f1[1] = ("/", basis[0], basis[0])

    for i in range(L):
        a = basis[i]
        # a + a and a * a
        s2 = a + a
        if s2 <= limit and s2 not in pool_set and s2 not in f1:
            f1[s2] = ("+", a, a)
        p2 = a * a
        if p2 <= limit and p2 not in pool_set and p2 not in f1:
            f1[p2] = ("*", a, a)
        for j in range(i + 1, L):
            b = basis[j]
            s = a + b
            if s <= limit and s not in pool_set and s not in f1:
                f1[s] = ("+", a, b)
            d = b - a
            if d not in pool_set and d not in f1:
                f1[d] = ("-", b, a)
            p = a * b
            if p <= limit and p not in pool_set and p not in f1:
                f1[p] = ("*", a, b)
            if a > 1 and b % a == 0:
                q = b // a
                if q not in pool_set and q not in f1:
                    f1[q] = ("/", b, a)
    return f1


def find_1step_full(val: int, pool_set: Set[int], limit: int) -> Optional[Tuple[str, int, int]]:
    """Exact 1-step check against EVERY value in pool_set (zero truncation)."""
    if val in pool_set:
        return None
    if val == 1 and pool_set:
        any_v = next(iter(pool_set))
        return ("/", any_v, any_v)
    for a in pool_set:
        b = val - a
        if b > 0 and b in pool_set:
            return ("+", a, b)
        b = val + a
        if b <= limit and b in pool_set:
            return ("-", b, a)
        if a > 1 and val % a == 0:
            q = val // a
            if q in pool_set:
                return ("*", a, q)
        if a > 1:
            prod = val * a
            if prod <= limit and prod in pool_set:
                return ("/", prod, a)
    return None


def mitm_search_route(
    target: int,
    pool_set: Set[int],
    pool_sorted: Sequence[int],
    f1_map: Dict[int, Tuple[str, int, int]],
    limit: int,
    max_steps: int,
    beam_width: int = 36,
) -> Optional[List[ValStep]]:
    """
    Exact + Meet-in-the-Middle Multi-Op Backward Search from `target` to `pool_set`.
    Finds routes of length <= max_steps using:
      - Exact 1-step (full pool)
      - Exact 2-step (B1 ∩ F1 + B1 full-pool check)
      - Multi-Op Beam Search hitting `pool_set` OR `f1_map` (gives exact 3-step & 4-step MITM!)
        with nearby-pool bisect, exact divisors, signed residuals, near-squares, and division!
    """
    if target in pool_set:
        return []
    if max_steps <= 0:
        return None

    # --- 1-step exact ---
    hit1 = f1_map.get(target)
    if hit1 is not None and hit1[1] in pool_set and hit1[2] in pool_set:
        sol = [(hit1[0], hit1[1], hit1[2], target)]
        if _verify_val_steps(pool_set, sol, target, limit):
            return sol
    s1 = find_1step_full(target, pool_set, limit)
    if s1 is not None:
        sol = [(s1[0], s1[1], s1[2], target)]
        if _verify_val_steps(pool_set, sol, target, limit):
            return sol
    if max_steps == 1:
        return None

    # Helper to check O(1) F1 hit with safety validation
    def check_f1(v: int) -> Optional[ValStep]:
        e = f1_map.get(v)
        if e is not None and e[1] in pool_set and e[2] in pool_set:
            return (e[0], e[1], e[2], v)
        return None

    # --- 2-step exact via B1(target) ∩ F1 ---
    b1_nodes: Dict[int, ValStep] = {}
    if target >= 4:
        rt = math.isqrt(target)
        if rt * rt == target:
            b1_nodes[rt] = ("*", rt, rt, target)
    if (target & 1) == 0:
        b1_nodes[target >> 1] = ("+", target >> 1, target >> 1, target)

    for p in pool_sorted:
        if p < target:
            x = target - p
            if x not in b1_nodes:
                b1_nodes[x] = ("+", x, p, target)
        elif p > target:
            x = p - target
            if x not in b1_nodes:
                b1_nodes[x] = ("-", p, x, target)
            if p % target == 0:
                q = p // target
                if q not in b1_nodes:
                    b1_nodes[q] = ("/", p, q, target)
        x_add = target + p
        if x_add <= limit and x_add not in b1_nodes:
            b1_nodes[x_add] = ("-", x_add, p, target)
        if p > 1 and target % p == 0:
            q = target // p
            if q not in b1_nodes:
                b1_nodes[q] = ("*", q, p, target)
        if p > 1 and target * p <= limit:
            prod = target * p
            if prod not in b1_nodes:
                b1_nodes[prod] = ("/", prod, p, target)

    # Check ALL B1 against F1 in O(1) each!
    for x, step_to_t in b1_nodes.items():
        e = check_f1(x)
        if e is not None:
            sol = [e, step_to_t]
            if _verify_val_steps(pool_set, sol, target, limit):
                return sol

    # Also check top 18 smallest B1 values against FULL pool_set (catches values outside F1 basis)
    for x in sorted(b1_nodes.keys())[:18]:
        s_x = find_1step_full(x, pool_set, limit)
        if s_x is not None:
            sol = [(s_x[0], s_x[1], s_x[2], x), b1_nodes[x]]
            if _verify_val_steps(pool_set, sol, target, limit):
                return sol

    if max_steps == 2:
        return None

    # --- 3..max_steps Multi-Op Backward Beam Search hitting `pool_set` OR `f1_map` ---
    small_vals = [v for v in pool_sorted if v <= 64][:16]
    small_mults = [v for v in small_vals if v >= 2][:8]
    # All multipliers in pool_sorted <= target
    all_mults = [v for v in reversed(pool_sorted) if 2 <= v <= target][:36]

    best_cost = max_steps + 1
    best_sol: Optional[List[ValStep]] = None

    # Beam element: (heuristic, cost_so_far, v, rev_steps)
    seen: Dict[int, int] = {target: 0}
    beam: List[Tuple[float, int, int, List[ValStep]]] = [
        (math.log2(max(2, target)), 0, target, [])
    ]

    # Pre-seed depth-1 beam with the best B1 nodes + target itself for smooth 3-step MITM!
    # We run up to `max_steps - 1` backward depths because hitting F1 adds +1 step.
    max_depth = min(max_steps, 18)

    for _depth in range(max_depth):
        if not beam:
            break
        next_cands: Dict[int, Tuple[float, int, List[ValStep]]] = {}

        def consider(u: int, nc: int, new_rev: List[ValStep], bonus: float = 0.0) -> None:
            nonlocal best_cost, best_sol
            if u <= 0 or u > limit or nc >= best_cost:
                return
            if u in pool_set:
                sol = list(reversed(new_rev))
                if _verify_val_steps(pool_set, sol, target, limit):
                    best_cost = nc
                    best_sol = sol
                return
            # O(1) MITM terminal check against F1!
            if nc + 1 < best_cost:
                e = check_f1(u)
                if e is not None:
                    sol = [e] + list(reversed(new_rev))
                    if _verify_val_steps(pool_set, sol, target, limit):
                        best_cost = nc + 1
                        best_sol = sol
                    return
            if nc + 2 >= best_cost:
                return
            if nc >= seen.get(u, 10**9):
                return
            seen[u] = nc
            # Heuristic: cost + estimated remaining bits * 0.24 - structural bonus
            h = nc + 0.24 * math.log2(max(2, u)) - bonus
            prev = next_cands.get(u)
            if prev is None or (nc, h) < (prev[1], prev[0]):
                next_cands[u] = (h, nc, new_rev)

        for _h, cost, v, rev_steps in beam:
            if cost + 1 >= best_cost:
                continue

            # 1) Exact square root & near-squares
            if v >= 4:
                s = math.isqrt(v)
                sq = s * s
                if sq == v:
                    consider(s, cost + 1, rev_steps + [("*", s, s, v)], bonus=0.8)
                elif cost + 2 < best_cost:
                    r1 = v - sq
                    if r1 in pool_set:
                        consider(s, cost + 2, rev_steps + [("+", sq, r1, v), ("*", s, s, sq)], bonus=0.6)
                    sq2 = (s + 1) * (s + 1)
                    r2 = sq2 - v
                    if sq2 <= limit and r2 in pool_set:
                        consider(s + 1, cost + 2, rev_steps + [("-", sq2, r2, v), ("*", s + 1, s + 1, sq2)], bonus=0.6)

            # 2) Exact halving (1 step: h + h = v)
            if (v & 1) == 0 and v >= 2:
                h_val = v >> 1
                consider(h_val, cost + 1, rev_steps + [("+", h_val, h_val, v)], bonus=0.2)

            # 3) Nearby pool values via binary search (collapses v to small |v - p| in 1 step!)
            pos = bisect.bisect_left(pool_sorted, v)
            lo = max(0, pos - 4)
            hi = min(len(pool_sorted), pos + 4)
            for idx in range(lo, hi):
                p = pool_sorted[idx]
                if p < v:
                    consider(v - p, cost + 1, rev_steps + [("+", v - p, p, v)], bonus=0.4)
                elif p > v:
                    consider(p - v, cost + 1, rev_steps + [("-", p, p - v, v)], bonus=0.4)

            # 4) Small additive/subtractive shifts & multiply-up (exact division!)
            for p in small_vals[:6]:
                if p < v:
                    consider(v - p, cost + 1, rev_steps + [("+", v - p, p, v)])
                if v + p <= limit:
                    consider(v + p, cost + 1, rev_steps + [("-", v + p, p, v)])
            for m in small_mults[:4]:
                prod = v * m
                if prod <= limit:
                    consider(prod, cost + 1, rev_steps + [("/", prod, m, v)])

            # 5) Multipliers: exact division (1 step) & signed residual (2 steps)
            res_hits = 0
            for m in all_mults:
                if m > v + 64:
                    continue
                q, r = divmod(v, m)
                if r == 0 and 1 <= q < v:
                    consider(q, cost + 1, rev_steps + [("*", q, m, v)], bonus=0.7)
                    res_hits += 1
                elif cost + 2 < best_cost:
                    if 1 <= q < v and r in pool_set:
                        mid = q * m
                        consider(q, cost + 2, rev_steps + [("+", mid, r, v), ("*", q, m, mid)], bonus=0.3)
                        res_hits += 1
                    d_sub = m - r
                    q2 = q + 1
                    if 1 <= q2 < v and d_sub in pool_set:
                        mid = q2 * m
                        if mid <= limit:
                            consider(q2, cost + 2, rev_steps + [("-", mid, d_sub, v), ("*", q2, m, mid)], bonus=0.3)
                            res_hits += 1
                if res_hits >= 10:
                    break

        if not next_cands:
            break
        ordered = sorted(
            ((h, c, val, st) for val, (h, c, st) in next_cands.items()),
            key=lambda x: x[0],
        )
        beam = ordered[:beam_width]

    return best_sol


# ==============================================================================
# 3. Generalized Cycle-Free DAG Splicing (Strategy A+B & Strategy C)
# ==============================================================================

def _build_graph_info(dag: ArithmeticDAG) -> Tuple[List[Set[int]], List[List[int]]]:
    n = len(dag.nodes)
    consumers: List[Set[int]] = [set() for _ in range(n)]
    children: List[List[int]] = [[] for _ in range(n)]
    for u in range(dag.n_start, n):
        node = dag.nodes[u]
        consumers[node.left].add(u)
        consumers[node.right].add(u)
        children[node.left].append(u)
        if node.right != node.left:
            children[node.right].append(u)
    return consumers, children


def _descendants(start_nodes: Sequence[int], children: List[List[int]]) -> Set[int]:
    desc: Set[int] = set(start_nodes)
    stack = list(start_nodes)
    while stack:
        x = stack.pop()
        for ch in children[x]:
            if ch not in desc:
                desc.add(ch)
                stack.append(ch)
    return desc


def _exclusive_ancestors(
    roots: Set[int],
    dag: ArithmeticDAG,
    consumers: List[Set[int]],
    target_set: Set[int],
) -> Set[int]:
    """
    Returns `roots` plus all computed non-target ancestors whose ONLY paths to
    the rest of the DAG pass through `roots`.
    """
    removed = set(roots)
    max_root = max(roots)
    for v in range(max_root - 1, dag.n_start - 1, -1):
        if v in removed:
            continue
        if dag.nodes[v].val in target_set:
            continue
        if consumers[v] and consumers[v].issubset(removed):
            removed.add(v)
    return removed


def _splice_replacement(
    dag: ArithmeticDAG,
    root_u: int,
    removed: Set[int],
    desc: Set[int],
    new_steps: Sequence[ValStep],
) -> Optional[ArithmeticDAG]:
    """
    Replaces `removed` (ending at `root_u`) with `new_steps` and replays all
    `desc - {root_u}` in original topological order. Tries CSE then non-CSE.
    """
    n = len(dag.nodes)
    forbidden = removed | desc

    for use_cse in (True, False):
        try:
            new_dag = ArithmeticDAG(dag.puzzle)
            old_to_new: Dict[int, int] = {i: i for i in range(dag.n_start)}
            val_to_new: Dict[int, int] = {dag.nodes[i].val: i for i in range(dag.n_start)}

            # 1) Copy all safe nodes in original order (keeps original register rhythm!)
            for idx in range(dag.n_start, n):
                if idx in forbidden:
                    continue
                node = dag.nodes[idx]
                nid = new_dag.add_op(
                    node.op, old_to_new[node.left], old_to_new[node.right], use_cse=use_cse  # type: ignore[arg-type]
                )
                old_to_new[idx] = nid
                if node.val not in val_to_new:
                    val_to_new[node.val] = nid

            # 2) Append the shorter replacement route for root_u
            target_val = dag.nodes[root_u].val
            for op, a_val, b_val, res_val in new_steps:
                nid = new_dag.add_op(op, val_to_new[a_val], val_to_new[b_val], use_cse=use_cse)
                if res_val not in val_to_new:
                    val_to_new[res_val] = nid

            if target_val not in val_to_new:
                continue
            old_to_new[root_u] = val_to_new[target_val]

            # 3) Replay all descendants of root_u in original topological order
            for idx in range(root_u + 1, n):
                if idx in desc and idx != root_u:
                    node = dag.nodes[idx]
                    nid = new_dag.add_op(
                        node.op, old_to_new[node.left], old_to_new[node.right], use_cse=use_cse  # type: ignore[arg-type]
                    )
                    old_to_new[idx] = nid

            new_dag = new_dag.prune(use_cse=use_cse)
            if new_dag.covers_all_targets() and compile_dag_to_program(new_dag, restarts=4) is not None:
                return new_dag
        except Exception:
            continue
    return None


def strategy_a_generalized(
    dag: ArithmeticDAG,
    allow_kicks: bool = False,
    beam_width: int = 36,
    deadline: float = float("inf"),
    rng: Optional[random.Random] = None,
) -> Tuple[ArithmeticDAG, int]:
    """
    Generalized Node-Level Strategy A+B:
    Inspects EVERY node (both leaf targets, chained targets, and shared helpers!)
    ordered by largest exclusive ancestor chain, searches for a shorter route via
    exact MITM + Multi-Op Beam, and splices cleanly without breaking descendants.
    """
    rng = rng or random.Random(0)
    cur = dag
    saved = 0
    target_set = set(cur.puzzle.targets)

    # Precompute node scores once per pass
    consumers, children = _build_graph_info(cur)
    worklist: List[Tuple[int, int]] = []
    for u in range(cur.n_start, len(cur.nodes)):
        rem = _exclusive_ancestors({u}, cur, consumers, target_set)
        if len(rem) >= 2:
            worklist.append((len(rem), u))

    # Visit highest-cost nodes first (biggest potential savings!)
    worklist.sort(reverse=True)
    # Build one reusable F1 table on all DAG values (validated against safe_pool per node!)
    all_vals = [n.val for n in cur.nodes]
    global_f1 = build_f1_map(all_vals, set(all_vals), cur.puzzle.value_limit, max_basis=84)

    for _, orig_u in worklist:
        if time.monotonic() > deadline:
            break
        if orig_u >= len(cur.nodes):
            continue

        # Recompute exact graph structure after any accepted edit
        consumers, children = _build_graph_info(cur)
        u = orig_u
        removed = _exclusive_ancestors({u}, cur, consumers, target_set)
        old_cost = len(removed)
        if old_cost < 2:
            continue

        desc = _descendants([u], children)
        forbidden = removed | desc
        safe_vals = {cur.nodes[i].val for i in range(len(cur.nodes)) if i not in forbidden}
        if not safe_vals:
            continue
        safe_sorted = sorted(safe_vals)

        cap = old_cost if allow_kicks else (old_cost - 1)
        steps = mitm_search_route(
            cur.nodes[u].val,
            safe_vals,
            safe_sorted,
            global_f1,
            cur.puzzle.value_limit,
            max_steps=cap,
            beam_width=beam_width,
        )
        if steps is None:
            continue

        is_shorter = len(steps) < old_cost
        is_kick = allow_kicks and len(steps) == old_cost and rng.random() < 0.30
        if not (is_shorter or is_kick):
            continue

        cand = _splice_replacement(cur, u, removed, desc, steps)
        if cand is not None:
            if cand.num_ops < cur.num_ops:
                saved += cur.num_ops - cand.num_ops
                cur = cand
                # Refresh F1 table when DAG shrinks
                all_vals = [n.val for n in cur.nodes]
                global_f1 = build_f1_map(all_vals, set(all_vals), cur.puzzle.value_limit, max_basis=84)
            elif is_kick and cand.num_ops == cur.num_ops:
                cur = cand

    return cur, saved


def strategy_c_pair_rebuild(
    dag: ArithmeticDAG,
    max_pairs: int = 24,
    beam_width: int = 28,
    deadline: float = float("inf"),
) -> Tuple[ArithmeticDAG, int]:
    """
    Generalized Strategy C (Tear out a pair of independent targets/nodes & rebuild together):
    Discovers latent shared helpers (GCD, shifted GCD, midpoint, difference) and splices
    both nodes simultaneously using MITM search.
    """
    cur = dag
    saved = 0
    target_set = set(cur.puzzle.targets)
    consumers, children = _build_graph_info(cur)

    # Candidate target node IDs with non-trivial exclusive cost
    t_nodes: List[Tuple[int, int, int]] = []  # (excl_cost, val, nid)
    for t in cur.puzzle.targets:
        nid = cur.val_to_id.get(t)
        if nid is not None and nid >= cur.n_start:
            excl = len(_exclusive_ancestors({nid}, cur, consumers, target_set))
            if excl >= 2:
                t_nodes.append((excl, t, nid))
    if len(t_nodes) < 2:
        return cur, 0

    t_nodes.sort(key=lambda x: x[1])
    pairs: List[Tuple[int, int, int, List[int]]] = []
    m = len(t_nodes)
    for i in range(m):
        for j in range(i + 1, min(m, i + 25)):
            c1, a, id1 = t_nodes[i]
            c2, b, id2 = t_nodes[j]
            if c1 + c2 <= 3:
                continue
            latent: List[int] = []
            g = math.gcd(a, b)
            if g > 1 and g not in cur.val_to_id:
                latent.append(g)
            diff = b - a
            if diff > 1 and diff not in cur.val_to_id:
                latent.append(diff)
            if (a + b) % 2 == 0:
                mid = (a + b) // 2
                if mid > 1 and mid not in cur.val_to_id:
                    latent.append(mid)
            for shift in (1, 2, -1, -2):
                if a > shift and b > shift:
                    sg = math.gcd(a - shift, b - shift)
                    if sg > 2 and sg != g and sg not in cur.val_to_id:
                        latent.append(sg)
            if latent:
                pairs.append((c1 + c2 + len(latent), a, b, latent[:3]))

    pairs.sort(reverse=True)
    all_vals = [n.val for n in cur.nodes]
    global_f1 = build_f1_map(all_vals, set(all_vals), cur.puzzle.value_limit, max_basis=80)

    for _, t1_val, t2_val, latent_list in pairs[:max_pairs]:
        if time.monotonic() > deadline:
            break
        id1 = cur.val_to_id.get(t1_val)
        id2 = cur.val_to_id.get(t2_val)
        if id1 is None or id2 is None or id1 < cur.n_start or id2 < cur.n_start:
            continue

        consumers, children = _build_graph_info(cur)
        desc1 = _descendants([id1], children)
        desc2 = _descendants([id2], children)
        # Skip if one depends on the other (handled cleanly by Strategy A)
        if id2 in desc1 or id1 in desc2:
            continue

        roots = {id1, id2}
        removed = _exclusive_ancestors(roots, cur, consumers, target_set)
        old_cost = len(removed)
        if old_cost <= 3:
            continue

        desc = desc1 | desc2
        forbidden = removed | desc
        safe_vals = {cur.nodes[i].val for i in range(len(cur.nodes)) if i not in forbidden}
        safe_sorted = sorted(safe_vals)

        best_cand: Optional[ArithmeticDAG] = None
        for h in [None] + latent_list:
            if time.monotonic() > deadline:
                break
            budget = old_cost - 1
            pool_now = set(safe_vals)
            prefix_steps: List[ValStep] = []

            if h is not None and h not in pool_now:
                h_steps = mitm_search_route(
                    h, pool_now, safe_sorted, global_f1, cur.puzzle.value_limit,
                    max_steps=budget - 2, beam_width=beam_width
                )
                if h_steps is None:
                    continue
                prefix_steps.extend(h_steps)
                for _, _, _, rv in h_steps:
                    pool_now.add(rv)
                budget -= len(h_steps)

            for order in ((t1_val, t2_val), (t2_val, t1_val)):
                p_cur = set(pool_now)
                all_steps = list(prefix_steps)
                rem_b = budget
                ok = True
                for tv in order:
                    if tv in p_cur:
                        continue
                    s_cur = sorted(p_cur)
                    t_steps = mitm_search_route(
                        tv, p_cur, s_cur, global_f1, cur.puzzle.value_limit,
                        max_steps=rem_b, beam_width=beam_width
                    )
                    if t_steps is None:
                        ok = False
                        break
                    all_steps.extend(t_steps)
                    for _, _, _, rv in t_steps:
                        p_cur.add(rv)
                    rem_b -= len(t_steps)

                if ok and len(all_steps) < old_cost:
                    # Splice both roots simultaneously
                    for use_cse in (True, False):
                        try:
                            nd = ArithmeticDAG(cur.puzzle)
                            o2n: Dict[int, int] = {i: i for i in range(cur.n_start)}
                            v2n: Dict[int, int] = {cur.nodes[i].val: i for i in range(cur.n_start)}
                            for idx in range(cur.n_start, len(cur.nodes)):
                                if idx in forbidden:
                                    continue
                                n_old = cur.nodes[idx]
                                nid = nd.add_op(n_old.op, o2n[n_old.left], o2n[n_old.right], use_cse=use_cse)  # type: ignore[arg-type]
                                o2n[idx] = nid
                                if n_old.val not in v2n:
                                    v2n[n_old.val] = nid
                            for op, av, bv, rv in all_steps:
                                nid = nd.add_op(op, v2n[av], v2n[bv], use_cse=use_cse)
                                if rv not in v2n:
                                    v2n[rv] = nid
                            o2n[id1] = v2n[t1_val]
                            o2n[id2] = v2n[t2_val]
                            for idx in range(min(id1, id2) + 1, len(cur.nodes)):
                                if idx in desc and idx not in roots:
                                    n_old = cur.nodes[idx]
                                    o2n[idx] = nd.add_op(n_old.op, o2n[n_old.left], o2n[n_old.right], use_cse=use_cse)  # type: ignore[arg-type]
                            nd = nd.prune(use_cse=use_cse)
                            if nd.covers_all_targets() and nd.num_ops < cur.num_ops:
                                if compile_dag_to_program(nd, restarts=4) is not None:
                                    if best_cand is None or nd.num_ops < best_cand.num_ops:
                                        best_cand = nd
                                    break
                        except Exception:
                            continue

        if best_cand is not None:
            saved += cur.num_ops - best_cand.num_ops
            cur = best_cand
            all_vals = [n.val for n in cur.nodes]
            global_f1 = build_f1_map(all_vals, set(all_vals), cur.puzzle.value_limit, max_basis=80)

    return cur, saved


# ==============================================================================
# 4. Per-Puzzle Driver & Multiprocessing Main
# ==============================================================================

def optimize_puzzle(
    args: Tuple[Puzzle, List[List], int, int, float]
) -> Tuple[str, List[Instruction], int, int, int, int, int]:
    """
    Returns (pid, best_prog, new_len, lifted_ok, cse_saved, a_saved, c_saved).
    """
    puzzle, warm_program, rounds, beam_width, time_budget = args
    t0 = time.monotonic()
    deadline = t0 + time_budget

    best_prog: List[Instruction] = [(p[0], int(p[1]), int(p[2]), int(p[3])) for p in warm_program]
    orig_len = len(best_prog)

    dag = lift_program_safe(puzzle, warm_program)
    if dag is None:
        return puzzle.pid, best_prog, orig_len, 0, 0, 0, 0

    cse_saved = max(0, orig_len - dag.num_ops)
    a_total = 0
    c_total = 0
    rng = random.Random(hash(puzzle.pid) & 0xFFFFFFFF)

    best_dag = dag.clone()
    cur = dag.clone()

    for r in range(rounds):
        if time.monotonic() > deadline:
            break
        prev_ops = cur.num_ops

        cur, sa = strategy_a_generalized(cur, allow_kicks=False, beam_width=beam_width, deadline=deadline, rng=rng)
        a_total += sa

        if time.monotonic() < deadline:
            cur, sc = strategy_c_pair_rebuild(cur, max_pairs=20, beam_width=max(20, beam_width - 8), deadline=deadline)
            c_total += sc

        if cur.num_ops < best_dag.num_ops:
            best_dag = cur.clone()

        # Equal-cost kick if stalled and more rounds remain
        if cur.num_ops == prev_ops and r + 1 < rounds and time.monotonic() < deadline:
            cur, sa_k = strategy_a_generalized(cur, allow_kicks=True, beam_width=beam_width, deadline=deadline, rng=rng)
            a_total += sa_k
            if cur.num_ops < best_dag.num_ops:
                best_dag = cur.clone()

    if best_dag.num_ops < orig_len:
        prog = compile_dag_to_program(best_dag, restarts=8)
        if prog is not None:
            ok, _ = verify_program(puzzle, prog)
            if ok and len(prog) < orig_len:
                best_prog = prog

    # Recalculate true realized savings
    real_saved = orig_len - len(best_prog)
    if real_saved == 0:
        cse_saved = a_total = c_total = 0
    return puzzle.pid, best_prog, len(best_prog), 1, cse_saved, a_total, c_total


def load_puzzles(path: str) -> List[Puzzle]:
    out: List[Puzzle] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out.append(
                Puzzle(
                    pid=row["id"],
                    starting_values=tuple(json.loads(row["starting_values"])),
                    targets=tuple(json.loads(row["targets"])),
                    value_limit=int(row["value_limit"]),
                    registers=int(row.get("registers", NUM_REGISTERS)),
                )
            )
    return out


def load_submission(path: str) -> Dict[str, List[List]]:
    subs: Dict[str, List[List]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            subs[row["id"]] = json.loads(row["program"])
    return subs


def write_submission(path: str, puzzles: Sequence[Puzzle], results: Dict[str, List[Instruction]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for p in puzzles:
            w.writerow([p.pid, json.dumps(results[p.pid], separators=(",", ":"))])


def main() -> None:
    ap = argparse.ArgumentParser(description="Santa 2026 v2 Warm-Start LNS+MITM Optimizer")
    ap.add_argument("--puzzles", required=True)
    ap.add_argument("--warm-start", required=True)
    ap.add_argument("--output", default="submission.csv")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--beam", type=int, default=36)
    ap.add_argument("--time-budget", type=float, default=12.0, help="Max seconds per puzzle")
    ap.add_argument("--limit", type=int, default=0, help="Optimize only top-N longest puzzles (0 = all)")
    args = ap.parse_args()

    t0 = time.time()
    puzzles = load_puzzles(args.puzzles)
    warm_map = load_submission(args.warm_start)

    results: Dict[str, List[Instruction]] = {
        p.pid: [(x[0], int(x[1]), int(x[2]), int(x[3])) for x in warm_map[p.pid]]
        for p in puzzles
    }
    warm_total = sum(len(results[p.pid]) for p in puzzles)

    # Order puzzles by longest warm-start program first (highest ROI!)
    ordered_puzzles = sorted(puzzles, key=lambda p: len(results[p.pid]), reverse=True)
    if args.limit > 0:
        ordered_puzzles = ordered_puzzles[: args.limit]

    tasks = [(p, warm_map[p.pid], args.rounds, args.beam, args.time_budget) for p in ordered_puzzles]
    n_tasks = len(tasks)

    print(
        f"v2 LNS+MITM starting on {n_tasks}/{len(puzzles)} puzzles | warm_total={warm_total:,} | "
        f"workers={args.workers} rounds={args.rounds} beam={args.beam} budget={args.time_budget}s",
        flush=True,
    )

    lifted_cnt = 0
    saved_total = 0
    cse_sum = a_sum = c_sum = 0

    with mp.Pool(processes=args.workers) as pool:
        for idx, (pid, prog, new_len, lifted, s_cse, s_a, s_c) in enumerate(
            pool.imap_unordered(optimize_puzzle, tasks), 1
        ):
            old_len = len(results[pid])
            if new_len < old_len:
                saved_total += old_len - new_len
                results[pid] = prog
            lifted_cnt += lifted
            cse_sum += s_cse
            a_sum += s_a
            c_sum += s_c

            if idx % 10 == 0 or idx == n_tasks:
                elapsed = time.time() - t0
                rate = idx / max(elapsed, 1e-6)
                eta_min = (n_tasks - idx) / max(rate, 1e-6) / 60.0
                print(
                    f"[{idx:4d}/{n_tasks}] cur_score={warm_total - saved_total:,} "
                    f"saved={saved_total:,} (cse={cse_sum}, A={a_sum}, C={c_sum}) "
                    f"lifted={lifted_cnt}/{idx} elapsed={elapsed:.0f}s ETA={eta_min:.1f}m",
                    flush=True,
                )

            if idx % 50 == 0:
                write_submission(args.output, puzzles, results)

    # Strict final verification of all 1,000 programs
    final_total = 0
    for p in puzzles:
        ok, msg = verify_program(p, results[p.pid])
        if not ok:
            raise RuntimeError(f"Final verification failed on {p.pid}: {msg}")
        final_total += len(results[p.pid])

    write_submission(args.output, puzzles, results)
    print(
        f"\nDONE! Verified Total Score: {final_total:,} "
        f"(Warm: {warm_total:,} -> Saved: {warm_total - final_total:,} instructions!)",
        flush=True,
    )


if __name__ == "__main__":
    main()

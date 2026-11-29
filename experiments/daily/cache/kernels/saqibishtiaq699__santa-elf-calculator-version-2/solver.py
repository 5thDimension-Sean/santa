import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

# Apply operator (op) on a and b and return int result or None if result is not according to rules

def apply_op(op: str, a: int, b: int, limit: int) -> int | None:
    if op == "+":
        res = a + b
    elif op == "-":
        res = a - b
    elif op == "*":
        res = a * b
    elif op == "/":
        if b == 0 or a % b != 0:
            return None
        res = a // b
    else:
        return None
    return res if 1 <= res <= limit else None


def replay_program(
    starts: list[int],
    targets: set[int],
    limit: int,
    num_regs: int,
    program: list[list],
) -> bool:

    """Replay a register-based arithmetic program and verify all target values are produced."""
    # Reject invalid program structures or programs exceeding the instruction cap

    if len(starts) > num_regs or not isinstance(program, list) or len(program) > 4096:
        return False
        
    # Initialize registers with starting values and pad remaining slots with None

    regs: list[int | None] = list(starts) + [None] * (num_regs - len(starts))
    
    # Track all initial and newly generated numbers
    seen: set[int] = set(starts)

    for ins in program:
        # Each instruction must be a 4-element list: [op, src_idx_a, src_idx_b, dest_idx]
        if not isinstance(ins, list) or len(ins) != 4:
            return False
        op, i, j, d = ins

        # Ensure register indices are strict ints (not bools) within valid register bounds
        if not all(type(x) is int and 0 <= x < num_regs for x in (i, j, d)):
            return False

        # Read operand values and fail if either source register is uninitialized
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return False

        # Execute the operation under the value limit; fail if invalid or out of bounds
        res = apply_op(op, a, b, limit)
        if res is None:
            return False

        # Store result in destination register and record it as seen
        regs[d] = res
        seen.add(res)

    # Return True only if every required target was produced during execution
    return targets.issubset(seen)

def choose_dest(regs: list[int | None], protected: set[int]) -> int:
    """Select a destination register index while preferring free and unprotected slots."""
    # Prefer the lowest-indexed empty register that is not protected from being overwritten
    for idx, val in enumerate(regs):
        if val is None and idx not in protected:
            return idx

    # Otherwise, scan backward to overwrite the highest-indexed unprotected register
    for idx in range(len(regs) - 1, -1, -1):
        if idx not in protected:
            return idx

    # Fallback if every register is protected: target the final register slot
    return len(regs) - 1


def build_target_binary(
    regs: list[int | None],
    target: int,
    limit: int,
    protected: set[int],
) -> list[list]:
    """Build register instructions to construct `target` using binary double-and-add."""
    # Reject targets outside the valid [1, limit] range
    if target > limit or target < 1:
        raise ValueError(f"Unreachable target {target} for limit {limit}")

    # Work on a local copy of registers and record generated instructions
    sim = list(regs)
    steps: list[list] = []

    # Map each currently held value to a register index; return early if target exists
    val_to_idx = {v: i for i, v in enumerate(sim) if v is not None}
    if target in val_to_idx:
        return []

    # Synthesize 1 by dividing any populated register by itself if 1 is not yet present
    if 1 not in val_to_idx:
        src = next(i for i, v in enumerate(sim) if v is not None)
        d1 = choose_dest(sim, protected)
        sim[d1] = 1
        steps.append(["/", src, src, d1])
        val_to_idx[1] = d1

    # Protect the register holding 1 during the double-and-add sequence
    one_idx = val_to_idx[1]
    temp_prot = set(protected) | {one_idx}

    # Iterate over remaining binary bits of `target` (leading '1' is already represented)
    bits = bin(target)[2:]
    acc_idx = one_idx

    for bit in bits[1:]:
        # Double the current accumulator value
        d_dbl = choose_dest(sim, temp_prot)
        sim[d_dbl] = sim[acc_idx] + sim[acc_idx]
        steps.append(["+", acc_idx, acc_idx, d_dbl])
        acc_idx = d_dbl

        # Add 1 if the current binary bit is '1'
        if bit == "1":
            d_add = choose_dest(sim, temp_prot)
            sim[d_add] = sim[acc_idx] + 1
            steps.append(["+", acc_idx, one_idx, d_add])
            acc_idx = d_add

    return steps


def solve_single_target(
    base_regs: list[int | None],
    target: int,
    limit: int,
    protected: set[int],
    deadline: float,
    beam_width: int = 16,
    max_depth: int = 40,
) -> list[list] | None:
    if target in {v for v in base_regs if v is not None}:
        return []

    beam: list[tuple[float, list[int | None], list[list]]] = [(0.0, list(base_regs), [])]

    for _ in range(max_depth):
        if time.perf_counter() >= deadline:
            return None

        next_beam: list[tuple[float, list[int | None], list[list]]] = []

        for _, regs, prog in beam:
            if time.perf_counter() >= deadline:
                return None

            active = [(i, v) for i, v in enumerate(regs) if v is not None]
            existing = {v for _, v in active}

            if 1 not in existing and active:
                idx0 = active[0][0]
                dest1 = choose_dest(regs, protected)
                r1 = list(regs)
                r1[dest1] = 1
                next_beam.append((5.0 - 0.5 * len(prog), r1, prog + [["/", idx0, idx0, dest1]]))

            for idx_a, (i, a) in enumerate(active):
                for idx_b, (j, b) in enumerate(active):
                    ops = ("*", "+", "-", "/") if idx_b >= idx_a else ("-", "/")
                    for op in ops:
                        res = apply_op(op, a, b, limit)
                        if res is None or res in existing:
                            continue

                        dest = choose_dest(regs, protected)
                        new_regs = list(regs)
                        new_regs[dest] = res
                        new_prog = prog + [[op, i, j, dest]]

                        if res == target:
                            return new_prog

                        if res <= target:
                            ratio = res / target
                            div_bonus = 25.0 if (target % res == 0) else 0.0
                            score = 100.0 * ratio + div_bonus - 0.5 * len(new_prog)
                        else:
                            overshoot = (res - target) / max(1, target)
                            score = -50.0 * overshoot - 0.5 * len(new_prog)

                        next_beam.append((score, new_regs, new_prog))

        if not next_beam:
            break

        next_beam.sort(key=lambda x: x[0], reverse=True)
        seen_tails: set[int] = set()
        filtered: list[tuple[float, list[int | None], list[list]]] = []

        for sc, rgs, prg in next_beam:
            last_val = rgs[prg[-1][3]]
            if last_val not in seen_tails:
                seen_tails.add(last_val)
                filtered.append((sc, rgs, prg))
            if len(filtered) >= beam_width:
                break

        beam = filtered

    return None


def prune_steps(
    starts: list[int],
    targets: set[int],
    limit: int,
    num_regs: int,
    program: list[list],
    deadline: float,
) -> list[list]:
    best = list(program)
    for i in range(len(best) - 1, -1, -1):
        if time.perf_counter() >= deadline:
            break
        trial = best[:i] + best[i + 1 :]
        if len(trial) < len(best) and replay_program(starts, targets, limit, num_regs, trial):
            best = trial
    return best


def solve_one_row_with_budget(args: tuple[dict, float]) -> tuple[str, str, int]:
    row_dict, time_budget_s = args
    deadline = time.perf_counter() + time_budget_s
    pid = row_dict["id"]

    starts = (
        json.loads(row_dict["starting_values"])
        if isinstance(row_dict["starting_values"], str)
        else list(row_dict["starting_values"])
    )
    targets_list = (
        json.loads(row_dict["targets"])
        if isinstance(row_dict["targets"], str)
        else list(row_dict["targets"])
    )

    targets = sorted(set(targets_list))
    limit = int(row_dict["value_limit"])
    num_regs = int(row_dict.get("registers", 48))

    regs: list[int | None] = list(starts) + [None] * (num_regs - len(starts))
    protected: set[int] = set(range(len(starts)))

    for idx, val in enumerate(regs):
        if val in targets:
            protected.add(idx)

    program: list[list] = []
    remaining = [t for t in targets if t not in {v for v in regs if v is not None}]

    while remaining:
        nxt = remaining[0]
        sub = None

        if time.perf_counter() < deadline:
            sub = solve_single_target(
                regs, nxt, limit, protected, deadline=deadline, beam_width=16, max_depth=40
            )

        if not sub:
            sub = build_target_binary(regs, nxt, limit, protected)

        for ins in sub:
            op, a_idx, b_idx, d_idx = ins
            res = apply_op(op, regs[a_idx], regs[b_idx], limit)
            assert res is not None
            regs[d_idx] = res
            program.append(ins)
            if res in targets:
                protected.add(d_idx)

        cur_vals = {v for v in regs if v is not None}
        remaining = [t for t in targets if t not in cur_vals]

    program = prune_steps(starts, set(targets), limit, num_regs, program, deadline=deadline)
    if not replay_program(starts, set(targets), limit, num_regs, program):
        raise ValueError(f"Invalid program produced for {pid}")

    return pid, json.dumps(program, separators=(",", ":")), len(program)


def build_submission_df(
    puzzles_df: pd.DataFrame,
    out_path: str = "submission.csv",
    max_workers: int | None = None,
    total_budget_s: float = 870.0,
    per_puzzle_cap_s: float = 3.0,
    progress_every: int = 25,
) -> pd.DataFrame:
    n_rows = len(puzzles_df)
    if n_rows == 0:
        sub_df = pd.DataFrame(columns=["id", "program"])
        sub_df.to_csv(out_path, index=False)
        return sub_df

    workers = max_workers or (os.cpu_count() or 4)
    start_time = time.perf_counter()
    global_deadline = start_time + total_budget_s

    max_worker_budget = max(0.25, (total_budget_s * workers) / n_rows)
    effective_budget = min(per_puzzle_cap_s, max_worker_budget)

    records = puzzles_df.to_dict(orient="records")
    tasks = [(row, effective_budget) for row in records]
    results_by_idx: list[tuple[str, str, int] | None] = [None] * n_rows

    completed = 0
    last_log = start_time

    print(
        f"Starting {n_rows} puzzles on {workers} workers "
        f"(total budget: {total_budget_s:.0f}s, per-puzzle cap: {effective_budget:.2f}s)"
    )

    with ProcessPoolExecutor(max_workers=workers) as pool:
        future_to_idx = {pool.submit(solve_one_row_with_budget, t): idx for idx, t in enumerate(tasks)}

        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            results_by_idx[idx] = fut.result()
            completed += 1

            now = time.perf_counter()
            if completed % progress_every == 0 or completed == n_rows or (now - last_log) >= 15.0:
                elapsed = now - start_time
                rate = completed / max(elapsed, 1e-6)
                eta = (n_rows - completed) / max(rate, 1e-6)
                pct = 100.0 * completed / n_rows
                print(
                    f"[{pct:5.1f}%] {completed}/{n_rows} done | "
                    f"Elapsed: {elapsed:5.1f}s | ETA: {eta:5.1f}s"
                )
                last_log = now

            if now >= global_deadline and completed < n_rows:
                print(
                    f"Global time budget ({total_budget_s:.0f}s) reached; "
                    f"fast-solving remaining {n_rows - completed} puzzles..."
                )
                break

    for idx in range(n_rows):
        if results_by_idx[idx] is None:
            results_by_idx[idx] = solve_one_row_with_budget((records[idx], 0.0))

    final_results = [r for r in results_by_idx if r is not None]
    sub_df = pd.DataFrame(
        [(pid, prog_json) for pid, prog_json, _ in final_results],
        columns=["id", "program"],
    )

    Path(out_path).write_text("", encoding="utf-8")
    sub_df.to_csv(out_path, index=False)

    total_time = time.perf_counter() - start_time
    total_instructions = sum(step_cnt for _, _, step_cnt in final_results)
    print(
        f"Done in {total_time:.1f}s ({total_time/60:.2f} min) | "
        f"Saved {len(sub_df)} rows to {out_path} | Total instructions: {total_instructions}"
    )
    return sub_df

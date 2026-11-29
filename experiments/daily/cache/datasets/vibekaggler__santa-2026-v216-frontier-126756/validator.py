"""Strict simulator, validator, DCE trimmer, and diagnostics for Santa 2026."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

csv.field_size_limit(10**9)

MAX_INSTRUCTIONS = 4096
MAX_CELL_BYTES = 131072
DEFAULT_REGISTERS = 48
VALID_OPS = frozenset(("+", "-", "*", "/"))


@dataclass(frozen=True)
class Puzzle:
    """Definition of a single Santa 2026 puzzle."""

    id: str
    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int = DEFAULT_REGISTERS
    family: str | None = None
    design_tier: str | None = None
    lower_bound: int | None = None

    @property
    def computed_lower_bound(self) -> int:
        return len(set(self.targets) - set(self.starting_values))


@dataclass(frozen=True)
class ValidationResult:
    """Validation result for a single puzzle program."""

    valid: bool
    puzzle_id: str
    instructions: int
    json_bytes: int
    error: str | None = None
    error_step: int | None = None


@dataclass
class ProgramDiagnostics:
    """Detailed execution and structural diagnostics for a puzzle program."""

    valid: bool
    puzzle_id: str
    instructions: int
    json_bytes: int
    max_live_registers: int = 0
    max_defined_registers: int = 0
    distinct_registers_used: int = 0
    op_counts: dict[str, int] = field(
        default_factory=lambda: {"+": 0, "-": 0, "*": 0, "/": 0}
    )
    target_first_step: dict[int, int] = field(default_factory=dict)
    last_target_step: int = -1
    dead_instructions: int = 0
    trimmed_tail_instructions: int = 0
    max_value_reached: int = 0
    error: str | None = None


@dataclass
class DatasetValidationReport:
    """Validation summary across a full puzzle dataset."""

    valid: bool
    puzzles_path: str
    submission_path: str
    total_puzzles: int
    valid_puzzles: int
    invalid_puzzles: int
    missing_ids: list[str]
    extra_ids: list[str]
    duplicate_ids: list[str]
    total_instructions: int
    lower_bound_total: int
    elapsed_sec: float
    errors: list[dict[str, Any]]
    per_puzzle: dict[str, ValidationResult]


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"invalid JSON constant {token!r}")


def parse_program_json(program_str: str) -> Any:
    """Strictly parse a JSON program string (rejecting NaN/Infinity)."""
    return json.loads(program_str, parse_constant=_reject_json_constant)


def serialize_program(program: Sequence[Sequence[Any]]) -> str:
    """Serialize a program to compact canonical JSON."""
    return json.dumps(program, separators=(",", ":"))


def load_puzzles(path: str | Path) -> dict[str, Puzzle]:
    """Load puzzles or practice_puzzles CSV keyed by puzzle id."""
    puzzles: dict[str, Puzzle] = {}
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty puzzles CSV: {path}")
        required = {"id", "starting_values", "targets", "value_limit", "registers"}
        missing_cols = required - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(f"Missing columns {sorted(missing_cols)} in {path}")
        for row in reader:
            pid = row["id"]
            if pid in puzzles:
                raise ValueError(f"Duplicate puzzle id {pid!r} in {path}")
            sv = tuple(int(x) for x in json.loads(row["starting_values"]))
            tg = tuple(int(x) for x in json.loads(row["targets"]))
            lb_raw = row.get("lower_bound")
            puzzles[pid] = Puzzle(
                id=pid,
                starting_values=sv,
                targets=tg,
                value_limit=int(row["value_limit"]),
                registers=int(row["registers"]),
                family=row.get("family") or None,
                design_tier=row.get("design_tier") or None,
                lower_bound=int(lb_raw) if lb_raw not in (None, "") else None,
            )
    return puzzles


def _fail(
    puzzle_id: str,
    instructions: int,
    json_bytes: int,
    msg: str,
    step: int | None = None,
) -> ValidationResult:
    return ValidationResult(
        valid=False,
        puzzle_id=puzzle_id,
        instructions=instructions,
        json_bytes=json_bytes,
        error=msg,
        error_step=step,
    )


def validate_program(
    puzzle: Puzzle,
    program: Any,
    *,
    raw_cell: str | None = None,
) -> ValidationResult:
    """Strictly validate one program against a Puzzle according to official rules."""
    cell_bytes = 0
    if raw_cell is not None:
        cell_bytes = len(raw_cell.encode("utf-8"))
        if cell_bytes > MAX_CELL_BYTES:
            n_inst = len(program) if isinstance(program, (list, tuple)) else 0
            return _fail(
                puzzle.id,
                n_inst,
                cell_bytes,
                f"program cell is {cell_bytes} UTF-8 bytes, exceeds limit {MAX_CELL_BYTES}",
            )

    if not isinstance(program, (list, tuple)):
        return _fail(
            puzzle.id,
            0,
            cell_bytes,
            f"program must be a JSON array, got {type(program).__name__}",
        )

    n_instr = len(program)
    if n_instr > MAX_INSTRUCTIONS:
        return _fail(
            puzzle.id,
            n_instr,
            cell_bytes,
            f"program has {n_instr} instructions, exceeds limit {MAX_INSTRUCTIONS}",
        )

    if raw_cell is None:
        try:
            serialized = serialize_program(program)
        except TypeError as exc:
            return _fail(
                puzzle.id, n_instr, 0, f"program is not JSON-serializable: {exc}"
            )
        cell_bytes = len(serialized.encode("utf-8"))
        if cell_bytes > MAX_CELL_BYTES:
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"serialized program is {cell_bytes} UTF-8 bytes, exceeds limit {MAX_CELL_BYTES}",
            )

    nreg = puzzle.registers
    if nreg <= 0:
        return _fail(puzzle.id, n_instr, cell_bytes, f"invalid register count {nreg}")
    if len(puzzle.starting_values) > nreg:
        return _fail(
            puzzle.id,
            n_instr,
            cell_bytes,
            f"{len(puzzle.starting_values)} starting values exceed {nreg} registers",
        )

    limit = puzzle.value_limit
    regs: list[int | None] = [None] * nreg
    for idx, val in enumerate(puzzle.starting_values):
        if type(val) is not int or val <= 0 or val > limit:
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"invalid starting value {val!r} at register {idx}",
            )
        regs[idx] = val

    need = set(puzzle.targets) - set(puzzle.starting_values)

    for step, ins in enumerate(program):
        if not isinstance(ins, (list, tuple)) or len(ins) != 4:
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: expected [op, i, j, d], got {ins!r}",
                step=step,
            )
        op, i, j, d = ins
        if type(op) is not str or op not in VALID_OPS:
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: invalid operator {op!r}",
                step=step,
            )
        if type(i) is not int or not (0 <= i < nreg):
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: src1 register {i!r} out of range 0..{nreg - 1}",
                step=step,
            )
        if type(j) is not int or not (0 <= j < nreg):
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: src2 register {j!r} out of range 0..{nreg - 1}",
                step=step,
            )
        if type(d) is not int or not (0 <= d < nreg):
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: dst register {d!r} out of range 0..{nreg - 1}",
                step=step,
            )

        a = regs[i]
        if a is None:
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: reads undefined register {i}",
                step=step,
            )
        b = regs[j]
        if b is None:
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: reads undefined register {j}",
                step=step,
            )

        if op == "+":
            val = a + b
        elif op == "-":
            if a <= b:
                return _fail(
                    puzzle.id,
                    n_instr,
                    cell_bytes,
                    f"step {step}: non-positive subtraction {a} - {b}",
                    step=step,
                )
            val = a - b
        elif op == "*":
            val = a * b
        else:
            if b <= 0 or a % b != 0:
                return _fail(
                    puzzle.id,
                    n_instr,
                    cell_bytes,
                    f"step {step}: inexact division {a} / {b}",
                    step=step,
                )
            val = a // b

        if val <= 0:
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: non-positive result {val}",
                step=step,
            )
        if val > limit:
            return _fail(
                puzzle.id,
                n_instr,
                cell_bytes,
                f"step {step}: result {val} exceeds value_limit {limit}",
                step=step,
            )

        regs[d] = val
        if need:
            need.discard(val)

    if need:
        sample = sorted(need)[:3]
        return _fail(
            puzzle.id,
            n_instr,
            cell_bytes,
            f"missing {len(need)} target(s), e.g. {sample}",
        )

    return ValidationResult(
        valid=True,
        puzzle_id=puzzle.id,
        instructions=n_instr,
        json_bytes=cell_bytes,
    )


def validate_submission_csv(
    submission_path: str | Path,
    puzzles_path: str | Path = "data/puzzles.csv",
    *,
    strict_columns: bool = True,
    id_col: str = "id",
    program_col: str = "program",
) -> DatasetValidationReport:
    """Validate an entire submission CSV against puzzles.csv or practice_puzzles.csv."""
    t0 = time.perf_counter()
    puzzles = load_puzzles(puzzles_path)
    lower_bound_total = sum(p.computed_lower_bound for p in puzzles.values())

    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    extra_ids: list[str] = []
    errors: list[dict[str, Any]] = []
    per_puzzle: dict[str, ValidationResult] = {}
    valid_puzzles = 0
    invalid_puzzles = 0
    total_instructions = 0

    with open(submission_path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        if strict_columns:
            if set(fields) != {id_col, program_col} or len(fields) != 2:
                raise ValueError(
                    f"Strict submission header must be [{id_col!r}, {program_col!r}], got {fields!r}"
                )
        elif id_col not in fields or program_col not in fields:
            raise ValueError(
                f"CSV missing required columns ({id_col!r}, {program_col!r}); got {fields!r}"
            )

        for row_num, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    f"Malformed CSV row {row_num} in {submission_path}: extra fields"
                )
            pid = row[id_col]
            cell = row[program_col]
            if pid is None or cell is None:
                raise ValueError(
                    f"Malformed CSV row {row_num} in {submission_path}: missing fields"
                )

            if pid in seen_ids:
                duplicate_ids.append(pid)
                errors.append(
                    {"id": pid, "row": row_num, "error": "duplicate puzzle id"}
                )
                continue
            seen_ids.add(pid)

            if pid not in puzzles:
                extra_ids.append(pid)
                errors.append({"id": pid, "row": row_num, "error": "unknown puzzle id"})
                continue

            if len(cell.encode("utf-8")) > MAX_CELL_BYTES:
                res = _fail(
                    pid,
                    0,
                    len(cell.encode("utf-8")),
                    f"program cell is {len(cell.encode('utf-8'))} UTF-8 bytes, exceeds limit {MAX_CELL_BYTES}",
                )
            else:
                try:
                    prog = parse_program_json(cell)
                except Exception as exc:
                    res = _fail(
                        pid,
                        0,
                        len(cell.encode("utf-8")),
                        f"invalid JSON in program cell: {exc}",
                    )
                else:
                    res = validate_program(puzzles[pid], prog, raw_cell=cell)

            per_puzzle[pid] = res
            if res.valid:
                valid_puzzles += 1
                total_instructions += res.instructions
            else:
                invalid_puzzles += 1
                errors.append(
                    {
                        "id": pid,
                        "row": row_num,
                        "error": res.error,
                        "step": res.error_step,
                    }
                )

    missing_ids = [pid for pid in puzzles if pid not in seen_ids]
    for pid in missing_ids:
        errors.append({"id": pid, "row": None, "error": "missing puzzle id"})

    all_valid = (
        invalid_puzzles == 0
        and not missing_ids
        and not extra_ids
        and not duplicate_ids
    )
    elapsed = time.perf_counter() - t0
    return DatasetValidationReport(
        valid=all_valid,
        puzzles_path=str(puzzles_path),
        submission_path=str(submission_path),
        total_puzzles=len(puzzles),
        valid_puzzles=valid_puzzles,
        invalid_puzzles=invalid_puzzles,
        missing_ids=missing_ids,
        extra_ids=extra_ids,
        duplicate_ids=duplicate_ids,
        total_instructions=total_instructions,
        lower_bound_total=lower_bound_total,
        elapsed_sec=elapsed,
        errors=errors,
        per_puzzle=per_puzzle,
    )


def _simulate_values(
    puzzle: Puzzle, program: Sequence[Sequence[Any]]
) -> tuple[list[int], list[tuple[int, int]]]:
    """Simulate a validated program, returning (produced_vals, producer_deps)."""
    regs: list[int] = [0] * puzzle.registers
    writers = [-1] * puzzle.registers
    for idx, val in enumerate(puzzle.starting_values):
        regs[idx] = val

    vals: list[int] = []
    deps: list[tuple[int, int]] = []
    for op, i, j, d in program:
        a = regs[i]
        b = regs[j]
        if op == "+":
            val = a + b
        elif op == "-":
            val = a - b
        elif op == "*":
            val = a * b
        else:
            val = a // b
        vals.append(val)
        deps.append((writers[i], writers[j]))
        step = len(vals) - 1
        regs[d] = val
        writers[d] = step
    return vals, deps


def trim_tail(puzzle: Puzzle, program: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """Drop all trailing instructions after every target has been achieved."""
    res = validate_program(puzzle, program)
    if not res.valid:
        raise ValueError(f"{puzzle.id}: cannot trim invalid program: {res.error}")

    need = set(puzzle.targets) - set(puzzle.starting_values)
    if not need:
        return []

    vals, _ = _simulate_values(puzzle, program)
    for step, val in enumerate(vals):
        need.discard(val)
        if not need:
            return [[ins[0], ins[1], ins[2], ins[3]] for ins in program[: step + 1]]
    return [[ins[0], ins[1], ins[2], ins[3]] for ins in program]


def eliminate_dead_code(
    puzzle: Puzzle, program: Sequence[Sequence[Any]]
) -> list[list[Any]]:
    """Remove trailing and non-contributing instructions while preserving register semantics."""
    trimmed = trim_tail(puzzle, program)
    if not trimmed:
        return []

    vals, deps = _simulate_values(puzzle, trimmed)
    n = len(trimmed)
    target_set = set(puzzle.targets) - set(puzzle.starting_values)
    producers: dict[int, list[int]] = {t: [] for t in target_set}
    for step, val in enumerate(vals):
        if val in producers:
            producers[val].append(step)

    live = [False] * n

    def _collect_unmarked(root: int) -> list[int]:
        stack = [root]
        added: list[int] = []
        seen_local: set[int] = set()
        while stack:
            u = stack.pop()
            if u < 0 or live[u] or u in seen_local:
                continue
            seen_local.add(u)
            added.append(u)
            du, dv = deps[u]
            if du >= 0 and not live[du]:
                stack.append(du)
            if dv >= 0 and not live[dv]:
                stack.append(dv)
        return added

    def _mark(root: int) -> None:
        for u in _collect_unmarked(root):
            live[u] = True

    # First lock in uniquely-produced targets.
    multi_targets: list[int] = []
    for t, steps in producers.items():
        if len(steps) == 1:
            _mark(steps[0])
        else:
            multi_targets.append(t)

    # For targets produced multiple times, prefer an already-live producer or min marginal cost.
    for t in multi_targets:
        steps = producers[t]
        if any(live[s] for s in steps):
            continue
        best_step = min(steps, key=lambda s: (len(_collect_unmarked(s)), s))
        _mark(best_step)

    cleaned = [trimmed[s] for s in range(n) if live[s]]
    check = validate_program(puzzle, cleaned)
    if not check.valid:
        raise RuntimeError(
            f"Internal DCE error on {puzzle.id}: {check.error}"
        )
    return cleaned


def _compute_max_live_registers(
    program: Sequence[Sequence[Any]],
) -> int:
    """Compute peak live register count across all program points via backward liveness."""
    n = len(program)
    if n == 0:
        return 0
    live: set[int] = set()
    peak = 0
    for step in range(n - 1, -1, -1):
        _, i, j, d = program[step]
        live.discard(d)
        live.add(i)
        live.add(j)
        if len(live) > peak:
            peak = len(live)
    return peak


def analyze_program(
    puzzle: Puzzle,
    program: Sequence[Sequence[Any]],
    *,
    raw_cell: str | None = None,
) -> ProgramDiagnostics:
    """Run full validation and structural/register diagnostics on a program."""
    res = validate_program(puzzle, program, raw_cell=raw_cell)
    if not res.valid:
        return ProgramDiagnostics(
            valid=False,
            puzzle_id=puzzle.id,
            instructions=res.instructions,
            json_bytes=res.json_bytes,
            error=res.error,
        )

    nreg = puzzle.registers
    regs: list[int | None] = [None] * nreg
    defined_count = 0
    used_regs: set[int] = set()
    for idx, val in enumerate(puzzle.starting_values):
        regs[idx] = val
        defined_count += 1
        used_regs.add(idx)
    max_defined = defined_count

    max_val = max(puzzle.starting_values) if puzzle.starting_values else 0
    target_set = set(puzzle.targets)
    target_first_step: dict[int, int] = {}
    for sv in puzzle.starting_values:
        if sv in target_set and sv not in target_first_step:
            target_first_step[sv] = -1

    op_counts = {"+": 0, "-": 0, "*": 0, "/": 0}
    for step, (op, i, j, d) in enumerate(program):
        op_counts[op] += 1
        used_regs.add(i)
        used_regs.add(j)
        used_regs.add(d)
        a = regs[i]
        b = regs[j]
        assert a is not None and b is not None
        if op == "+":
            val = a + b
        elif op == "-":
            val = a - b
        elif op == "*":
            val = a * b
        else:
            val = a // b

        if regs[d] is None:
            defined_count += 1
            if defined_count > max_defined:
                max_defined = defined_count
        regs[d] = val
        if val > max_val:
            max_val = val
        if val in target_set and val not in target_first_step:
            target_first_step[val] = step

    last_target_step = max(target_first_step.values()) if target_first_step else -1
    trimmed = trim_tail(puzzle, program)
    dce_cleaned = eliminate_dead_code(puzzle, program)
    max_live = _compute_max_live_registers(program)

    return ProgramDiagnostics(
        valid=True,
        puzzle_id=puzzle.id,
        instructions=res.instructions,
        json_bytes=res.json_bytes,
        max_live_registers=max_live,
        max_defined_registers=max_defined,
        distinct_registers_used=len(used_regs),
        op_counts=op_counts,
        target_first_step=target_first_step,
        last_target_step=last_target_step,
        dead_instructions=len(program) - len(dce_cleaned),
        trimmed_tail_instructions=len(program) - len(trimmed),
        max_value_reached=max_val,
    )


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strict Santa 2026 program validator & analyzer."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("verify", "practice", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("submission", help="Path to submission CSV")
        default_puz = (
            "data/practice_puzzles.csv" if name == "practice" else "data/puzzles.csv"
        )
        p.add_argument("--puzzles", default=default_puz, help="Path to puzzles CSV")
        p.add_argument(
            "--allow-extra-cols",
            action="store_true",
            help="Allow extra columns besides id and program",
        )
        p.add_argument("--id-col", default="id")
        p.add_argument("--program-col", default="program")
        if name == "analyze":
            p.add_argument("--top", type=int, default=10)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    report = validate_submission_csv(
        args.submission,
        args.puzzles,
        strict_columns=not args.allow_extra_cols,
        id_col=args.id_col,
        program_col=args.program_col,
    )
    status = "VALID" if report.valid else "INVALID"
    print(
        f"[{status}] {report.submission_path} vs {report.puzzles_path}: "
        f"total={report.total_instructions:,} "
        f"valid={report.valid_puzzles}/{report.total_puzzles} "
        f"invalid={report.invalid_puzzles} "
        f"missing={len(report.missing_ids)} extra={len(report.extra_ids)} dup={len(report.duplicate_ids)} "
        f"lb={report.lower_bound_total:,} ({report.elapsed_sec:.3f}s)"
    )
    if not report.valid:
        for err in report.errors[:10]:
            print(f"  ERR {err}", file=sys.stderr)
        return 1

    if args.cmd == "analyze":
        puzzles = load_puzzles(args.puzzles)
        diags: list[ProgramDiagnostics] = []
        with open(args.submission, "r", newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                pid = row[args.id_col]
                prog = parse_program_json(row[args.program_col])
                diags.append(
                    analyze_program(puzzles[pid], prog, raw_cell=row[args.program_col])
                )
        tot_ops = {"+": 0, "-": 0, "*": 0, "/": 0}
        tot_dead = 0
        tot_tail = 0
        max_live = 0
        max_bytes = 0
        for d in diags:
            for k, v in d.op_counts.items():
                tot_ops[k] += v
            tot_dead += d.dead_instructions
            tot_tail += d.trimmed_tail_instructions
            max_live = max(max_live, d.max_live_registers)
            max_bytes = max(max_bytes, d.json_bytes)
        print(
            f"  ops={tot_ops} max_live_regs={max_live} max_bytes={max_bytes} "
            f"removable_dce={tot_dead} removable_tail={tot_tail}"
        )
        with_dead = sorted(
            (d for d in diags if d.dead_instructions > 0),
            key=lambda x: -x.dead_instructions,
        )
        for d in with_dead[: args.top]:
            print(
                f"  DCE candidate {d.puzzle_id}: len={d.instructions} "
                f"dead={d.dead_instructions} (tail={d.trimmed_tail_instructions})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

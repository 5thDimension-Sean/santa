"""Santa 2026 — The Elf Calculator: official-rule validator and scorer.

Rules (Data page, 18.11.2026):
- 48 registers; starting_values in registers 0..k-1, the rest undefined.
- instruction [op, i, j, d]; op in + - * /; i, j, d in 0..47; i, j must be defined.
- results positive integers; '-' needs a > b; '/' must be exact; every result <= value_limit.
- a target is covered once its value appears in any register (including at start).
- score = total instruction count over 1000 puzzles; any invalid program rejects the file.
"""
import csv
import json
import sys

csv.field_size_limit(10**9)

MAX_INSTR = 4096
MAX_BYTES = 131072
NREG = 48


def load_puzzles(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["id"]] = dict(
                start=json.loads(r["starting_values"]),
                targets=json.loads(r["targets"]),
                limit=int(r["value_limit"]),
                registers=int(r["registers"]),
                family=r.get("family"),
                tier=r.get("design_tier"),
                lb=int(r["lower_bound"]) if r.get("lower_bound") else None,
            )
    return out


def check(pz, prog):
    """Return None if the program is valid and covers all targets, else an error string."""
    if not isinstance(prog, list):
        return "program is not a list"
    if len(prog) > MAX_INSTR:
        return f"too many instructions {len(prog)}"
    reg = [None] * NREG
    for k, v in enumerate(pz["start"]):
        reg[k] = v
    need = set(pz["targets"]) - set(pz["start"])
    lim = pz["limit"]
    for n, ins in enumerate(prog):
        if not (isinstance(ins, list) and len(ins) == 4):
            return f"#{n} malformed"
        op, i, j, d = ins
        if op not in ("+", "-", "*", "/"):
            return f"#{n} bad op {op!r}"
        for x in (i, j, d):
            if type(x) is not int or not (0 <= x < NREG):
                return f"#{n} bad register {x!r}"
        a, b = reg[i], reg[j]
        if a is None or b is None:
            return f"#{n} undefined source"
        if op == "+":
            v = a + b
        elif op == "-":
            if a <= b:
                return f"#{n} non-positive subtraction"
            v = a - b
        elif op == "*":
            v = a * b
        else:
            if a % b:
                return f"#{n} inexact division"
            v = a // b
        if v > lim:
            return f"#{n} value {v} > limit {lim}"
        reg[d] = v
        need.discard(v)
    if need:
        return f"{len(need)} targets not covered"
    return None


def load_submission(path):
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        head = next(rd)
        if head != ["id", "program"]:
            raise ValueError(f"bad header {head}")
        return {r[0]: r[1] for r in rd}


def score_file(sub_path, puzzles, verbose=True):
    raw = load_submission(sub_path)
    per = {}
    bad = {}
    for pid, pz in puzzles.items():
        if pid not in raw:
            bad[pid] = "missing"
            continue
        cell = raw[pid]
        if len(cell.encode("utf-8")) > MAX_BYTES:
            bad[pid] = "cell too large"
            continue
        prog = json.loads(cell)
        err = check(pz, prog)
        if err:
            bad[pid] = err
        else:
            per[pid] = len(prog)
    extra = set(raw) - set(puzzles)
    if extra:
        bad["__extra__"] = f"{len(extra)} unexpected ids"
    total = sum(per.values()) if not bad else None
    if verbose:
        print(f"{sub_path}: valid {len(per)}/{len(puzzles)}  total={total}  bad={len(bad)}")
        for k, v in list(bad.items())[:5]:
            print("   ", k, v)
    return total, per, bad


def write_submission(path, programs, puzzles):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            w.writerow([pid, json.dumps(programs[pid], separators=(",", ":"))])


if __name__ == "__main__":
    pz = load_puzzles(sys.argv[1])
    for p in sys.argv[2:]:
        score_file(p, pz)

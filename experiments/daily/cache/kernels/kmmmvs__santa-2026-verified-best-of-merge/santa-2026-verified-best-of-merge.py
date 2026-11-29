# %% [code]
# %% [code]
# %% [code]
# %% [code]
# %% [code]
"""
Santa 2026 - verified best-of merge
-----------------------------------
Reads every `id,program` CSV attached under /kaggle/input (public program banks, our own
solver outputs), replays each program under the competition rules, keeps the shortest
valid program per puzzle and writes /kaggle/working/submission.csv.
Program banks: asteriospanoras/santa-2026-elf-programs-and-experiments (Apache 2.0),
which credits the original authors of every program, and the outputs of
romanrozen/santa-2026-icefire-strong-start and ozertuu/santa-2026-starter-notebook.
"""
import csv
import glob
import json
import os

csv.field_size_limit(1 << 30)
INPUT, WORK = "/kaggle/input", "/kaggle/working"


def replay(start, targets, limit, prog):
    if not isinstance(prog, list) or len(prog) > 4096:
        raise ValueError("invalid program length")
    regs = list(start) + [None] * (48 - len(start))
    seen = set(start)
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4 or ins[0] not in ("+", "-", "*", "/"):
            raise ValueError("malformed")
        op, i, j, d = ins
        if any(type(x) is not int or not 0 <= x < 48 for x in (i, j, d)):
            raise ValueError("register out of range")
        a, b = regs[i], regs[j]
        if a is None or b is None:
            raise ValueError("undefined register")
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif a % b == 0:
            v = a // b
        else:
            raise ValueError("inexact division")
        if not 1 <= v <= limit:
            raise ValueError("out of bounds")
        regs[d] = v
        seen.add(v)
    if not set(targets) <= seen:
        raise ValueError("missing targets")
    return len(prog)


puzzle_path = next(p for p in sorted(glob.glob(f"{INPUT}/**/puzzles.csv", recursive=True)) if "santa-2026" in p)
puzzles = {}
with open(puzzle_path, encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        puzzles[r["id"]] = (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]))
print(f"{len(puzzles)} puzzles from {puzzle_path}")

best, source = {}, {}
for path in sorted(glob.glob(f"{INPUT}/**/*.csv", recursive=True)):
    if os.path.basename(path) in ("puzzles.csv", "practice_puzzles.csv", "sample_submission.csv"):
        continue
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"id", "program"} <= set(reader.fieldnames):
            continue
        valid = total = 0
        for row in reader:
            pid = row["id"]
            if pid not in puzzles or len(row["program"].encode("utf-8")) > 131072:
                continue
            try:
                prog = json.loads(row["program"])
                n = replay(*puzzles[pid], prog)
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
            valid += 1
            total += n
            if pid not in best or n < len(best[pid]):
                best[pid], source[pid] = prog, path
    print(f"bank {path}: {valid} valid programs" + (f", total {total:,}" if valid == len(puzzles) else ""))

missing = sorted(set(puzzles) - set(best))
assert not missing, f"no valid program for {len(missing)} puzzles"
total = 0
with open(f"{WORK}/submission.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "program"])
    for pid in sorted(puzzles):
        total += replay(*puzzles[pid], best[pid])
        w.writerow([pid, json.dumps(best[pid], separators=(",", ":"))])
print(f"submission.csv written: {total:,} instructions over {len(puzzles)} puzzles")
from collections import Counter
print("shortest program per puzzle came from:")
for path, n in Counter(source[p] for p in puzzles).most_common():
    print(f"  {n:4d}  {path.replace(INPUT + '/', '')}")

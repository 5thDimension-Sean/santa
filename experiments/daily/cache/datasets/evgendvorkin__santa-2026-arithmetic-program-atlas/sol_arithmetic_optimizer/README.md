# SOL Arithmetic Optimizer

Experimental, independently authored arithmetic-program optimizer for Santa 2026.

The Atlas contains a public-source portfolio of 126,811 instructions. The optimizer is a separate research contribution; it did not produce the imported 28-operation improvement. It does not claim a better competition score. The included code does not contain Triwalk, elf_tools or other external solver sources. Source-program redistribution permissions remain unverified; the portfolio is a locally verified candidate.

## Engines

- `sol_tape.cpp` — deletes eligible operations and tries to repair the suffix using the actual physical register contents.
- `window_exact.cpp` — searches for replacements of short instruction windows with at most two instructions, preserving required live-out register values and target coverage. The search is bounded; the word “exact” describes the local replacement enumeration, not a global optimum.
- `replay.py` — independent Python integer interpreter and register/target validator.
- `run.py` — compiles the engines, runs synthetic positive controls, optimizes a chosen subset and independently replays the full result before exporting a new CSV.
- `focus.json` — 24 task IDs: 22 recently shortened programs and two register-pressure cases. This selection is heuristic.
- `test_report.json` — real 24-puzzle pilot, 48 engine calls, one second maximum per engine per puzzle, no accepted reductions. Both synthetic controls passed (3→2 and 2→1).

## Run (Linux, Python 3, g++ with C++20)

Extract this ZIP into a writable directory. Point the script at the official puzzles.csv and a valid input submission. Use an empty output directory. No network or GPU required.

```bash
python run.py --puzzles /path/to/puzzles.csv --submission /path/to/submission.csv --out ./sol_output --seconds 1
```

Use `--ids scored_0774 scored_0729` for a specific subset, or `--all` for every puzzle. The default is the 24-task focus list. A longer budget does not guarantee an improvement: these engines can exhaust their bounded search early. The script writes `submission.csv` and `optimization_report.json` only to the specified output directory, and never overwrites the input. The package is a single-pass tool, not the checkpointed private notebook. The original portfolio remains unchanged.

## Attribution

Public program lineage is documented in the Atlas improvements.json, including the immediate Asterios Panoras collection. This optimizer source is separate from that bank and its attribution. The included test evidence is local, not a Kaggle leaderboard result.

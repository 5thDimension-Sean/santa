# Santa 2026 · Own Solver Programs

One valid program for each of the 1,000 scored puzzles of *Santa 2026 – The Elf Calculator*, produced by a hand-written C++ synthesis engine.
Total length: **153,517 instructions** (5.71 per target). Every program was replayed by an independent referee (48 registers, exact division, values within `value_limit`, at most 4,096 instructions and 128 KiB per program).

## Files
| file | content |
|---|---|
| `own_programs.csv` | `id`, `program`: JSON list of `[op, i, j, dest]` instructions, directly usable as a submission |
| `per_puzzle_stats.csv` | one row per puzzle: instruction count, targets, starting values, target size in bits, first-target cost, distinct values needed, rebuilds forced by the 48-register limit, information-theoretic lower bound |
| `elf_solver.cpp` | source of the solver engine (single file, C++17, `g++ -O3 -std=c++17 -pthread`); a usage example is in the companion notebook |

## How the programs were produced
The engine adds targets one at a time to a value graph. For each target it builds a cost-aware dictionary of values reachable in one or two instructions from about 100 leaf values, runs a backward quotient/remainder beam (x = q·f ± r), finishes exactly with a meet-in-the-middle test of up to four instructions, and compiles the graph into 48 registers with a cost-aware allocator that also searches over the emission order. The full-scale run used additional offline search stages that are not part of the published source.

## Companion notebook
*Santa 2026 | Built From Scratch: A Hand-Written Program Synthesizer* explains each component, runs the solver live and shows the measured effect of each design decision.

## Notes
The competition data is not redistributed here. Statistics in `per_puzzle_stats.csv` are derived counts only. Licence: Apache 2.0. Author: Sidhaarth Shree.

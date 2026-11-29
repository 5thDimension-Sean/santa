# Santa 2026 — HYPERWALK Verified Programs & C++20 Engine (127,988)

This dataset accompanies the notebook **Santa 2026 | HYPERWALK (Pollard-Rho Factor + 2-Sink Bridge) | 127,988**.

## Contents
- `best_programs.csv` — 1,000 verified Elf Calculator programs totaling **127,988 instructions** (4 instructions shorter than the 127,992 public frontier).
- `public_baseline_127992.csv` — Reference public frontier snapshot (127,992) used for reproducible before/after diff and DAG anatomy analysis.
- `hyperwalk.cpp` — Self-contained C++20 value-set hypergraph engine featuring:
  1. Sethi-Ullman min-live-delta pebbling + peak-weighted SA + rematerialization-rescue 48-register scheduler,
  2. Unshackled 60-bit deep rebuild + exact Brent Pollard-Rho factor-offset cone rebuild,
  3. 2-sink joint hub-knockout & bridge-intersection rebuild (`pairHubRebuild`),
  4. Multi-bank value-set crossover + built-in exact referee verification.
- `co_beam.cpp` — From-scratch multi-target big-divisor backward-beam + Pollard-Rho constructive synthesizer.

## Exclusive Verified Wins Over Public 127,992
- `scored_0165`: 234 -> 233 (-1)
- `scored_0538`: 165 -> 164 (-1)
- `scored_0613`: 91 -> 90 (-1)
- `scored_0826`: 189 -> 188 (-1)

## Verification & Credits
Every program in `best_programs.csv` passes exact integer replay under the official Santa 2026 rules (`1,000 rows, 127,988 instructions`).
Built upon the open Santa 2026 public frontier with deep thanks to Ross Wade, GoodPJW, Ozertuu, Alex Chilton, Ishan Karnick, Tony Li, and Atakan Aldemir.

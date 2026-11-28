# Seed-sweep probe (randomized from-scratch constructor)

- WyattAu/santa-2026 not used: no licence file, and the repo is a verifier plus a skeleton Rust search, not a working C++ solver.
- construct.py: own constructor (one-step index, inverse steps up to 3 steps, random inverse walks, top-3 random target choice).
  Reads no bank programs. Puzzles: the 20 from priority.csv; baseline = min(submission.csv, notebook merge) lengths in
  experiments/seedsweep-baseline.json (only scored_0917 is touched by the notebook merge: 196 vs 198).
- Result: 114 seeds over the 20 puzzles (about 5 each), cap = 2x baseline values: 0 programs completed within the cap.
  Uncapped on scored_0193 (baseline 115) the held set passed 400 values with 10 targets still unreached.
- Reading: the constructor is far weaker than the baseline (well over 2x), so the best seed is far more than 5 worse on all 20.
  This meets the kill condition but says little about structural variety at competitive quality; it measures the constructor.
  The full 1,000 seeds x 20 puzzles was not run (about 25 CPU-hours for a result already clear).

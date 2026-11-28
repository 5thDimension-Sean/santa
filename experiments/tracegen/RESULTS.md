# Diverse trace generation + CP-SAT union (top 20 priority puzzles)

Start: merged 126,836 programs. tracegen.py: random walk over valid programs, region destroy + CP-SAT rebuild (up to 4 distinct
solutions per step via nogoods), keep distinct valid programs (by value set) within +slack; then one union solve over all pooled
recipes. 1 core/puzzle, 4000 s generation + 600 s union. Experiment 0 (cache off) passed first: 1000/1000 rebuilt to the same length
(127,250); the "127,249" in its summary counts selected recipes, scored_0774 repeats value 2 (264 instr, 263 values), not a saving.

## Run 1: slack +4 (pre-registered) -- FAILED, 0 savings on 20/20
114-419 traces/puzzle; pooled values 226-314 vs 113-211 in the best program; every union OPTIMAL at the starting length.
Overlap statistics were not logged for this run.

## Run 2: forced diversity (20-40% of region helper values forbidden per rebuild, slack +8) -- FAILED, 0 savings on 20/20
182-705 traces/puzzle. Pooled/single values 1.49-4.0 (19 of 20 above the 1.5x gate, median ~2.0x), mean pairwise Jaccard 0.88-0.96.
Union OPTIMAL at the starting length on 18 puzzles, FEASIBLE (not proven) on scored_0608 and scored_0193. Diversity gate met, so the
negative is meaningful for this generator: more values in the pool did not produce a shorter program.
Raw: experiments/tracegen-forced/results.jsonl (traces in <pid>-traces.json).

## Reading
Traces are 90-95% identical to each other (local rebuilds around one parent), so the pool is a cloud around the incumbent, not
independently built programs. Both runs together cost ~44 CPU-hours (over the 30 h kill budget by design of running the variant).
Not tested: from-scratch traces, which is what the notebook authors' pipelines evidently provide.

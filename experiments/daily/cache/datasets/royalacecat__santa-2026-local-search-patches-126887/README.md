# Santa 2026 local Triwalk search patches — 126,887

This dataset contains five readable per-puzzle programs, not a complete answer bank. Applying them to Ishan's current public frontier yields **126,887** instructions. Each row has its program, before/after counts, search method, seed lineage, license, and program hash in `row_deltas.csv` and `manifest.json`.

## Baseline and score accounting

- API-verified Ishan public input: **126,894**, SHA256 `239eb3c5ebd86dac6e724f0428a3de74a1aa180fa572a0095e1b4921ba8729ff`, Apache-2.0.
- GoodPJW's latest output also replays to 126,894; rowwise instruction counts match the Ishan input for all 1,000 puzzles.
- The upstream public refresh reduced `scored_0792` from 95 to 94 steps. This one-step public sync is recorded separately.
- These five locally searched rows save a further **7** instructions against the current public baseline, producing the fully replayed total of **126,887**.

## Search and validation

The local search uses GoodPJW's readable Triwalk value-set search (swap, rebuild, annealing, and register-aware scheduling) with diverse low-overlap program lineages. One new exact-overlap batch used 97 jobs over 45 selected puzzles, two configurations, fixed seeds, 180 seconds per job, and 12 workers. It found `scored_0889` at 99 → 98; four previously verified rows were retained. The notebook checks every patch, enforces strict shortening, and replays all 1,000 programs.

## Sources and license

The public baseline comes from [Ishan Karnick's dataset](https://www.kaggle.com/datasets/ishankarnick/santa-2026-frontier-programs), Apache-2.0, which includes row-level credits. The Triwalk engine is from [GoodPJW's dataset](https://www.kaggle.com/datasets/goodpjw2008/santa-2026-dag-lns-programs), Apache-2.0 for its own code and search-shortened programs; upstream rows retain their original terms. Hillside CC0 and B052 Apache-2.0 seeds are attributed per row. Ross Wade's CC0 annealing source is also credited in the relevant patch rows.

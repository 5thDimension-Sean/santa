# Triwalk (goodpjw2008 triwalk.cpp) on the top-20 priority puzzles
Harness: triwalk_run.py. Start = experiments/daily/2026-11-28-fetch2/merged.csv (126,822). Per puzzle: our best x (2 repeats x 2 configs) and up to 8
alternative lineages harvested from cached public banks (<=8% longer, <=70% intermediate overlap; 57 found in total) x 2 configs, 180 s each,
configs from royalacecat (`--cap 1 --T 0.2 --rb 0.6 --deep 0.1` / `--rb 0.85 --deep 0.4`). 194 jobs = 9.7 CPU-h, 6 min wall on 110 cores.
All outputs checked with merge_public.valid_len (two checkers).

Result: 1 verified saving on 1 of 20 puzzles (scored_0054 181 -> 180, best-mode, config 1). Pre-registered pass (>=1 saving on >=3 puzzles) NOT met;
kill (0 savings after 30 CPU-h) not reached (9.7 CPU-h used). Merged: 126,822 -> 126,821 (experiments/daily/2026-11-28-triwalk/).
- best-mode: 80 jobs, 1 improved, 1 instruction. Lineage-mode: 114 jobs, 29 improved their own lineage (45 instructions total) but no lineage got below our best;
  closest per puzzle ended 0 (1 puzzle), 1-3 (13 puzzles), 4-7 (6 puzzles) behind.
- Not done: feeding improved lineages back for further rounds (their driver does this; only 1 round here).

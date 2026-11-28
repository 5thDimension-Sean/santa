# Public-frontier merges

- 2026-11-28-ozertuu: merge of `submission.csv` (127,311) with the output of Kaggle notebook
  ozertuu/santa-2026-verified-frontier-lb-126-836 (126,836). Result 126,836: no row of ours beats theirs, including
  scored_0379 (108 both). Wins: 216 puzzles, 475 instructions, 0 invalid rows (two independent checkers).
  Licence: notebook declares Apache-2.0; its input dataset ozertuu/santa-2026-verified-programs lists licence "unknown".
  Check this before publishing a submission that contains these programs.
- 2026-11-28-ozertuu-allbanks: same, also offering every other repo bank; no further gain.
- cache/ is downloaded data and is not committed. Run `python3 merge_public.py --fetch` daily.

## 2026-11-28 later: ishankarnick frontier (126,823) and dataset fetch
- ishankarnick/santa-2026-frontier-programs-126-823 (slug was 126-825 earlier) = merge of public sources + Wang Jakie value-graph polish.
  vs our 126,834: they win 10 puzzles by 11 instructions (1 each, one by 2); we win 0. The wins are newer programs from other authors
  (elias, goodpjw2008, alexchilton, hillsidecollective), not a new method. Dataset metadata has no licence; CREDITS.md lists Apache-2.0/CC0 per source.
- merge_public.py --fetch now also pulls the 40 most recently updated santa-2026 datasets. With it: 126,823 -> 126,822 (goodpjw2008 dag-lns dataset, 1 puzzle).
- Outputs: 2026-11-28-ishan/, 2026-11-28-fetch2/ (current best 126,822). submission.csv untouched.
- Known bug: one `dataset failed ... NoneType` from a kernel with a malformed dataset_sources entry; harmless, not fixed.

## Provenance of the current best (126,821, experiments/daily/2026-11-28-triwalk/merged.csv); submission.csv untouched
Chain: submission.csv 127,311 -> +public fetch (ozertuu notebook, asteriospanoras and rishabhbafnaiiitd datasets, goodpjw2008 dag-lns) 126,834
-> +ishankarnick notebook 126,823 -> +goodpjw2008 dag-lns dataset update 126,822 -> +own triwalk run 126,821.
Per puzzle (chained from the stage sources.csv files): 776 unchanged from repo submission.csv (its own provenance: 997 from public/frontier-nov27, 3 from
public/b05204047elias; no licence recorded for those frontier files), 177 asteriospanoras/santa-2026-elf-programs-and-experiments (dataset licence apache-2.0),
35 rishabhbafnaiiitd/santa-2026-optimal-programs (apache-2.0), 9 ishankarnick notebook (dataset declares no licence; its CREDITS.md lists Apache-2.0/CC0 per source),
2 goodpjw2008/santa-2026-dag-lns-programs (apache-2.0), 1 own triwalk run (triwalk.cpp from goodpjw2008, Apache-2.0 per its data).
Open licence questions: (a) public/frontier-nov27 and public/b05204047elias files behind 776 puzzles have no licence recorded here; (b) ozertuu dataset is "unknown"
but none of its programs are in the current best; (c) ishankarnick dataset has no declared licence (9 puzzles). Resolve before submitting a file derived from them.

## Compute limit
Earlier runs this session (20 parallel tracegen processes, then 110 triwalk jobs) exceeded the 8-16 core limit on the shared server. From now on harnesses pin
themselves to cores 0-15 (os.sched_setaffinity in the script, plus taskset/nice at launch). systemd-run AllowedCPUs is NOT enforced in this user scope.

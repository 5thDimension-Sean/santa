# Pipeline survey: what could still save instructions below 126,822

Read-only survey of local material (60 pulled notebooks, ~37 datasets in experiments/daily/cache, public/goodpjw2008, ishan/ozertuu
notebooks). One smoke test run (triwalk, 40 s, 1 core). Date 2026-11-28. Our best: 126,822 (experiments/daily/2026-11-28-fetch2).

## 0. Where the frontier's savings actually come from
- Frontier trajectory (asteriospanoras history.csv, last total of each day): 11-19 137,701; 11-20 133,907; 11-21 132,269; 11-22 130,925;
  11-23 130,115; 11-25 128,135; 11-26 127,552; 11-27 127,177; 11-28 126,875. Daily drop: 3,794 -> 1,638 -> 1,344 -> 810 -> (2 days 1,980) -> 583 -> 375 -> 302.
  Roughly x0.65-0.8 per day: the whole community is converging; another ~600-1,000 in total is plausible, 123k is not.
- sadamtorres (notebooks/...131-010-six-engines-zero-gains, sec. 4): "of roughly 4,570 instructions removed over 48 hours, about 3,230 arrived by
  re-merging other public outputs and about 1,340 from running engines." Re-running six public engines on the 131,015 frontier for ~2 core-hours: 0 gain
  ("the frontier is already the fixed point of exactly these engines, run for days on bigger machines"). "What did move the frontier, by one instruction,
  was a program from a different generator."
- asteriospanoras experiments.csv (E01-E17): local exact methods (tree re-synthesis depth<=3/4/5, MITM depth 4, DAG-aware, joint cuts, multi-start from public
  alternatives on 962 puzzles) all "no gain"; only helper-group joint rebuild gave -1. Same negative result as our CP-SAT LNS and trace union.
- Operationally: the daily merge (merge_public.py) is the highest-yield thing we have (it already took 127,311 -> 126,822).

## 1. Method families: code availability, licence, evidence
| Family | Code available locally? | Licence (as read) | Evidence it still finds savings at the frontier |
|---|---|---|---|
| **Triwalk** (goodpjw2008): annealing over VALUE SETS, triple closure, pair-table candidates, register-aware scheduling | Yes: public/goodpjw2008/triwalk.cpp, tri_driver.py, lineages.py, pfmt.py, elf.py. Compiles in 2 s (`g++ -O3 -std=c++17`). Smoke test OK. | dataset goodpjw2008/santa-2026-dag-lns-programs metadata: `apache-2.0` (read). royalacecat patches README: "Apache-2.0 for its own code and search-shortened programs; upstream rows retain their original terms" | search_stats.csv: triwalk passes gained 531 (annealing, 19.3 h), 57 (other lineages, 3.1 h), 17 (converged, 0.44 h) vs elfopt/Atakan ~0-2 (stage unknown, early-mid race). royalacecat at 126,894: 97 jobs x 180 s on 45 puzzles (two configs, fixed seeds, 12 workers) -> one new saving (scored_0889 99->98), four earlier rows kept; total 7 vs baseline. goodpjw schedule21.sh: "In a paired test (95/57 alternative lineages, 20-30 s each) triwalk saved 19-30, Ross Wade's slack annealing 4 and our older elfopt 0." |
| **Wang Jakie strategies** (anneal, incremental, compact_rotate, quartet, seeded variants; recipe-pool crossover + MILP) | Yes: public/goodpjw2008/wangjakie_strategies/*.cpp, wj_driver.py (build `g++ -O3 -std=c++17 X.cpp`). Full notebook also in cache (kernels/wangjakie__..., 891 KB code). | wangjakie_strategies/NOTICE.md: "published under the Apache License 2.0". Notebook kernel-metadata licence field is empty (Kaggle default, not verified in file). | search_stats.csv "fresh WJ diverse multi-seed" +60/5.4 h; "hot list 20k rounds" +18/15.2 h; "deep sweep 20k rounds" +53/40.2 h (converged puzzles). royalacecat crossover notebook: 32 puzzles x 140 rounds, original variants saved 10, with seeded variants 12. At 131,015 sadamtorres got 0 from ~1.5 core-h. ishan polishes with it at ~20,000 rounds/puzzle ("My graph-search polish": 50 puzzles credited). |
| **Atakan Aldemir optimizers** (frontier, closure, relay, joint interfaces, ...) | Yes: public/goodpjw2008/atakan_optimizers/*.cpp, atakan_driver.py | NOTICE.md: Apache-2.0 | search_stats "fresh Atakan" +2/0.34 h; "converged Atakan long" +1/0.46 h; asteriospanoras v498-501 credits "1 more instruction from re-running Atakan's optimizer". Low but non-zero. |
| **goodpjw2008 DAG-LNS / elfopt + CP-SAT recombine** | Yes: elfopt.cpp, driver.py, recombine.py, recomb_pass.py, loop.sh | Apache-2.0 (dataset metadata) | search_stats "converged focus sweep 1.5k rounds" 0 gain in 1.9 h. Their CP-SAT recombine is what we already built; also found ~nothing at the end. Supplies 350 puzzle bests (inherited). |
| **Ross Wade slack annealing / GPU exact-repair LNS (MITM)** | NO: only drivers rw_driver.py / gpu_lns.py; the engine is third_party/rosswade (not in our cache). | Docstrings and b05204047elias NOTICE say CC0; I did not read the source's own licence (not local). | search_stats: +5/4 h converged, 0/0.03 h fresh; schedule21: 4 vs triwalk 19-30. Needs a GPU for the MITM variant. |
| **alexchilton Rudolph register allocator** | NO: dataset is just rudolph_programs.csv (CC0-1.0, read). Supplies 371 puzzle bests. | CC0-1.0 | Solver unpublished. It is a different generator whose programs feed the lineage pool. |
| **b05204047elias** (division-physics, basin-lineage, local DAG rewrite) | NO code, programs + lineage_topology.json only | NOTICE.md: Apache 2.0 / CC0 (as stated by author) | Supplies 163-174 bests; "local DAG rewrite" description only. |
| **asteriospanoras elf tools** (dag4/dag5/deep4/jointcut/resynth/suffix, elf_pair.cpp, elf_suffix_ext.cpp) | Yes: dataset elf_tools/ | Apache-2.0 (dataset metadata) | Their experiments.csv: 16 of 17 experiments no gain. Same family as our exact local search. Skip. |
| **royalacecat** (residual-cut search, crossover stage, retained graph-search source, local-search patches) | Residual-cut native C++ inside kernel (37 KB code); patch datasets are data only | patches dataset has LICENSE (Apache 2.0, read) | residual cut notebook: "row-wise portfolio saves 0". Patches: 5 rows, 7 instructions, all via Triwalk. |
| **konbu17 / thisray / shauryasingh / tonylica dictionary + beam** (two-step dictionary beam search, register reuse) | Yes (embedded C++ in notebooks) | Kaggle default (not verified per file) | Constructive: good starts, not frontier polishers (14-40% behind frontier). |
| **lightningv08 shared-intermediates CUDA, lynnsakurai Gauss, bikram/mobeen graph rewrites, muchat007 portfolios, jiaobinliu / avazaku** | Mostly merges or large embedded code | Kaggle default | No evidence of frontier wins (none supply a bests row in ishan sources.csv). |
| **MILP/CP-SAT union** | Ours (cpsat_lns.py, tracegen.py); theirs recombine.py | ours | Ours: 0 on banks, 0 on 20 puzzles x ~300-700 traces. |

## 2. Not yet run on our programs
Triwalk (any mode), Wang Jakie strategies, Atakan optimizers, elfopt, recomb_pass, Ross Wade engines: none have been run on our best (126,822). Our own
experiments covered CP-SAT LNS, annealer v1/v2, randomized constructor, trace union only.

Smoke test (done): compiled `public/goodpjw2008/triwalk.cpp` into scratchpad (2 s); fed scored_0889 (97 instr) through `pfmt.encode`;
`nice -n 19 ./triwalk --time 40 --seed 7 --cap 1 --T 0.2 --rb 0.6 --deep 0.1 < in.txt` printed `scored_0889 97 -> 97` and a valid R block. So the engine runs here;
no saving expected from one 40 s run.

How a long run would be set up (not yet built): tri_driver.py/lineages.py expect goodpjw's repo layout (`src/` modules, `bin/triwalk`, `work/best.csv`,
`work/history.csv`, `work/pool.jsonl`, `work/archive.jsonl`, `work/scored_feats.csv` for family labels in lineages.py). Create a scratch tree
with src/ = copies of the flat files, bin/triwalk built, work/best.csv = experiments/daily/2026-11-28-fetch2/merged.csv, run
`python src/lineages.py 0.08 0.7` (alternative programs within 8% of best length sharing <=70% of intermediates, harvested from the cached public banks) then
`python src/tri_driver.py --mode lineage --secs 180 --jobs 120 --max-excess 6 --budget <seconds>` and `--mode best --only ids.txt --repeat 2`.
Every returned program is replayed by their referee; we must replay with merge_public.valid_len (two checkers) before using anything. 128 cores
allow ~120 parallel jobs (triwalk is single-thread; per-job memory small).
Uncertainty: lineages.py needs scored_feats.csv (a family feature file we don't have; labels could be stubbed since they are only used for stats).

## 3. How leaders keep finding 1-instruction wins
- Version history shows most movement is merges: each dataset version says "newest public programs merged per puzzle + N more instructions from re-running
  Atakan's optimizer" (asteriospanoras v498-v501: 126,878 -> 126,875 in four versions). ishan README: merges every few hours, polish "about 20,000 rounds per puzzle".
- Genuine new savings come from running the same Apache engines on *alternative lineages* (programs from other authors, close in length, low value overlap)
  rather than the single best program: goodpjw schedule21 ("other lineages triwalk (ours)": 57 for 3.1 h vs 17 for 0.44 h converged) and royalacecat's
  patches ("diverse low-overlap program lineages", "seed lineage" column in row_deltas.csv, scored_0889 99->98 from a Hillside CC0 seed).
- Typical size: 1 instruction per row. royalacecat 126,894 -> 126,887 = 5 rows. Frontier after this survey keeps dropping ~300/day, almost all from merges of such rows.
- This is the same lesson as our trace-union result: diversity has to be *independently built programs*, which the community supplies (and we merge) and
  which triwalk then recombines at the value-set level.

## 4. Ranking for us (expected savings, cost, licence safety)
0. **Keep the daily merge running** (done; add scheduling). Highest yield, zero compute, licences recorded per source.
1. **Triwalk on harvested alternative lineages** (+ best-program polish). Expected: low double digits of instructions in the first day at most (royalacecat's last batch
   found 1 in 4.9 CPU-h on 45 puzzles; goodpjw's 'other lineages' was much higher earlier and decays), uncertain. Cost: ~1 h to set up, 20-60 CPU-h for a test. Licence: Apache-2.0 code
   (read), source local, the programs it emits are derived from other authors' rows, whose licences we already track.
2. **Wang Jakie anneal_seeded / incremental_seeded with near-length historical seeds.** Code local, Apache-2.0 (NOTICE read). Expected: smaller than triwalk at this stage
   (sadamtorres 0 on small compute; royalacecat 10-12 on 32 puzzles x 140 rounds at 134.6k). Cost similar. Run second, on the puzzles triwalk did not move.
3. **Atakan optimizers + elfopt (--hall 1) multi-seed.** Local, Apache-2.0. Expected ~0-few. Cheap (2 core-min per 46 puzzles). Run for completeness.
4. **Ross Wade engines (CC0, second-hand).** Not local, GPU part needs hardware; evidence weak (5 vs 57). Fetch only if 1-3 find something.
5. **Own from-scratch generator in a different basin.** Evidence: one-off 1-instruction wins (sadamtorres scored_0694, from a solver 14% behind). Our constructor was 2x+ worse than baseline;
   expensive and unlikely. Not recommended now.

## 5. Recommended first experiment (pre-registered)
Triwalk on alternative lineages, top-20 priority puzzles (same list as before, current lengths from fetch2):
- Setup as in section 2; lineage pool = every cached public bank program within 8% of our length and <=70% overlap (max 8 per puzzle); two configs from royalacecat
  (`--cap 1 --T 0.2 --rb 0.6 --deep 0.1` and `--cap 1 --T 0.2 --rb 0.85 --deep 0.4`), 180 s per job, fixed seeds, `--mode lineage` plus `--mode best` x2.
- Budget: <= 30 CPU-h (e.g. 20 puzzles x 8 lineages x 2 configs x 180 s = 16 CPU-h, + best-mode passes), 100-120 cores in parallel, about 15-20 min wall.
- Verify every candidate with merge_public.valid_len (elf.replay + replay2); count only strictly shorter programs.
- Pass: >= 1 verified saving on >= 3 of the 20 puzzles. Kill: 0 savings after 30 CPU-h. If it passes, run the same on the remaining 980 puzzles (one saving per ~5 CPU-h is the rate
  royalacecat reports, so 1,000 puzzles x 2 CPU-h is a sensible next budget).
- Honest expectation: the top-20 were chosen for headroom, and the community has run this engine on them for days, so a null is quite possible. The cheaper-to-learn
  signal is the 20-puzzle test; read results as "pipeline works at the frontier or not", not as a forecast of 123k.

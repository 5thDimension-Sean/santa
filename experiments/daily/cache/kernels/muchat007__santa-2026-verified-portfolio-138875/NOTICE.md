- [Our 138914 release](https://www.kaggle.com/code/muchat007/santa-2026-verified-portfolio-138914) provided a 138,914-instruction portfolio.
- [Mizero Lucky Gall](https://www.kaggle.com/code/mizeroluckygall/elf-calculator-best-of-public-merge-polish?scriptVersionId=371306270) provided a 138,900-instruction portfolio.
- [Atakan Aldemir](https://www.kaggle.com/code/atakanaldemir/santa-2026-joint-recipes-for-large-puzzles?scriptVersionId=371303793) provided a 138,905-instruction portfolio.

Mizero Lucky Gall's notebook credits konbu17, Tony Li and Nilanjan Saha.
Atakan Aldemir's notebook credits its previous releases and the public
portfolios listed in the pinned notebook. This release carries forward the
full upstream notice from the earlier 138914 release.

The new replay, merge and C++ optimizer code are released under Apache 2.0.
Santa 2026 verified portfolio — 138,914 instructions

Most arithmetic programs are inherited from public Apache-2.0 inputs.
The combined public baseline scored 138,930. Local CP-SAT recombination and
MILP recipe-selection runs saved 16 further instructions. These savings
do not constitute a claim that those optimization algorithms were invented here.

Direct public program inputs:
- Hanif Noer Rofiq: https://www.kaggle.com/code/hanifnoerrofiq/santa-2026-elf-calculator-verified-portfolio
- Roman Rozen: https://www.kaggle.com/code/romanrozen/santa-2026-icefire-strong-start
- Bikram Basnet: https://www.kaggle.com/code/bikrambasnet1/santa-2026-arithmetic-graph-rewrites
- Atakan Aldemir: https://www.kaggle.com/code/atakanaldemir/santa-2026-joint-recipes-for-large-puzzles
- Ángel Jacinto Sánchez Ruiz: https://www.kaggle.com/code/sacuscreed/public-merge
- Tony Li: https://www.kaggle.com/code/tonylica/elf-calculator-with-register-reuse
- konbu17: https://www.kaggle.com/code/konbu17/santa-2026-wider-dictionary-portfolio-163k

Additional compared portfolios (no shorter rows selected in the direct merge):
- Suka: https://www.kaggle.com/code/skagumire/santa-2026-139-089-verified-portfolio
- Sargis Khachatryan: https://www.kaggle.com/code/avazaku/elf-calc-shared-helpers-chain-resynthesis
- Rishabh Bafna: https://www.kaggle.com/code/rishabhbafnaiiitd/combinatorial-arithmetic-synthesis-made-easy

Local offline experiments used the replay, graph scheduling, CP-SAT and MILP
research implementation at https://github.com/Juan-Severiano/santa-2026
(commit 7f5cb0d8fd31de4ae1d1692e863987dde3d65992). That repository's Python modules are not
redistributed in this notebook and are not represented as Apache-2.0 code.

This notebook includes independently implemented exact replay, dependency
pruning, and exhaustive tiny-domain search. It reconstructs the archived
best CSV and proves optimality for 16 tiny cases. It does not rerun or publish
the offline CP-SAT/MILP implementation, and does not claim to recreate the
16-instruction search improvement from scratch.

The public program inputs retain their original credits and Apache-2.0
notices. The following upstream notice records their wider provenance.

# Provenance

`submission.csv` is a modified portfolio of arithmetic programs for Kaggle Santa 2026. This version contains locally verified replacements and uses 138,951 instructions.

Version 14 uses the public CSV exported by [Suka’s 139,089 Verified Portfolio, version 3](https://www.kaggle.com/code/skagumire/santa-2026-139-089-verified-portfolio?scriptVersionId=371283044), released on Kaggle under Apache 2.0. Its exported CSV replays to 139,089 instructions. The source notebook credits public program banks and reports 576 programs from its own searches. The files in this dataset include changes from combining verified programs and shortening them locally.

The local comparison portfolio builds on version 13 and the Apache 2.0 output from [Bikram Basnet’s Arithmetic Graph Rewrites, version 8](https://www.kaggle.com/code/bikrambasnet1/santa-2026-arithmetic-graph-rewrites), which replays to 141,086 instructions. The local refinements also use program traces from [Roman Rozen](https://www.kaggle.com/code/romanrozen/santa-2026-icefire-strong-start), [Sargis Khachatryan](https://www.kaggle.com/code/avazaku/elf-calc-shared-helpers-chain-resynthesis), [Atakan Aldemir](https://www.kaggle.com/code/atakanaldemir/santa-2026-joint-recipes-for-large-puzzles), [Rishabh Bafna](https://www.kaggle.com/code/rishabhbafnaiiitd/combinatorial-arithmetic-synthesis-made-easy), and [konbu17](https://www.kaggle.com/code/konbu17/santa-2026-wider-dictionary-portfolio-163k). Bikram’s version 8 also credits Ertuğrul Özer, Vladislav Lavrentev, Nilanjan Saha, and contributors to the earlier portfolios recorded below.

Version 13 combines the prior release, locally shortened programs, and public outputs from Roman Rozen’s IceFire Strong Start. Its [version 11](https://www.kaggle.com/code/romanrozen/santa-2026-icefire-strong-start) replays to 141,116 instructions, and its [version 12](https://www.kaggle.com/code/romanrozen/santa-2026-icefire-strong-start?scriptVersionId=371268286) replays to 141,102. IceFire is released under Apache 2.0 and explicitly permits combining its output with other programs. Upstream sources include [Ertuğrul Özer’s verified notebook](https://www.kaggle.com/code/ozertuu/santa-2026-141-132-1-sota-verified-portfolio?scriptVersionId=371265286), Tony Li, konbu17, Vladislav Lavrentev, Atakan Aldemir, Aman Atar, Elias T.-H. Shieh, Ángel Jacinto Sánchez Ruiz, Georgy Mamarin, Bikram Basnet, Nilanjan Saha, lucifer19, and this notebook’s earlier portfolio.

Bikram Basnet’s [Arithmetic Graph Rewrites, version 7](https://www.kaggle.com/code/bikrambasnet1/santa-2026-arithmetic-graph-rewrites) supplied four complementary programs. Its output replays to 141,111. This Apache 2.0 release credits konbu17, Roman Rozen, Vladislav Lavrentev, and the contributors to the earlier portfolios recorded below.

Version 12 draws on Bikram Basnet’s [Arithmetic Graph Rewrites, version 6](https://www.kaggle.com/code/bikrambasnet1/santa-2026-arithmetic-graph-rewrites), released under Apache 2.0. His source scored 141,120, and the current portfolio includes further locally verified shortening. Version 6 credits konbu17, [Roman Rozen’s IceFire Strong Start](https://www.kaggle.com/code/romanrozen/santa-2026-icefire-strong-start), [Ertuğrul Özer’s Verified Portfolio](https://www.kaggle.com/code/ozertuu/santa-2026-141-283-1-sota-verified-portfolio), Vladislav Lavrentev, Atakan Aldemir, Nilanjan Saha, Rishabh Bafna, and this notebook’s earlier portfolio.

The version 11 portfolio keeps the shortest locally verified program for each puzzle across the prior release and these Apache 2.0 public inputs.

- Bikram Basnet’s [Arithmetic Graph Rewrites, version 4](https://www.kaggle.com/code/bikrambasnet1/santa-2026-arithmetic-graph-rewrites?scriptVersionId=371227724). That release credits konbu17, [Vladislav Lavrentev](https://www.kaggle.com/code/lightningv08/santa-2026-shared-intermediates-cuda-cofactors?scriptVersionId=371129452), Atakan Aldemir, and Nilanjan Saha.
- Sargis Khachatryan’s [Shared Helpers + Chain Resynthesis, version 5](https://www.kaggle.com/code/avazaku/elf-calc-shared-helpers-chain-resynthesis). That release builds on its [version 4](https://www.kaggle.com/code/avazaku/elf-calc-shared-helpers-chain-resynthesis?scriptVersionId=371226948), [Asterios Panoras’s verified portfolio and per-program lineage](https://www.kaggle.com/datasets/asteriospanoras/santa-2026-elf-programs-and-experiments), [Roman Rozen’s IceFire version 9](https://www.kaggle.com/code/romanrozen/santa-2026-icefire-strong-start?scriptVersionId=371213867), and Bikram Basnet’s version 4.
- Rishabh Bafna’s [Arithmetic DAG Synthesis and Register Allocation, version 2](https://www.kaggle.com/code/rishabhbafnaiiitd/arithmetic-dag-synthesis-and-register-allocation) and its [companion program dataset](https://www.kaggle.com/datasets/rishabhbafnaiiitd/santa-2026-optimal-programs).

Version 9 drew on Roman Rozen’s [Santa 2026 | IceFire Strong Start, version 4](https://www.kaggle.com/code/romanrozen/santa-2026-icefire-strong-start?scriptVersionId=371159262), released on Kaggle under Apache 2.0. Its output replays to 141,365 instructions. Version 10 added one program for `scored_0366` from Atakan Aldemir’s [Santa 2026 | Joint Recipes for Large Puzzles, version 9](https://www.kaggle.com/code/atakanaldemir/santa-2026-joint-recipes-for-large-puzzles?scriptVersionId=371168170), released on Kaggle under Apache 2.0.

IceFire’s public input portfolio includes [Sargis Khachatryan’s Cross-Trace MILP + Arithmetic Cuts](https://www.kaggle.com/code/avazaku/elf-calc-cross-trace-milp-arithmetic-cuts), [LightningV08’s Shared Intermediates & CUDA Cofactors](https://www.kaggle.com/code/lightningv08/santa-2026-shared-intermediates-cuda-cofactors), [Nilanjan Saha’s Best-of-Public Elf Optimizer](https://www.kaggle.com/code/nilanjansaha123/best-of-public-elf-optimizer), [Ángel Jacinto Sánchez Ruiz’s Public Merge](https://www.kaggle.com/code/sacuscreed/public-merge), [Atakan Aldemir’s Joint Recipes for Large Puzzles](https://www.kaggle.com/code/atakanaldemir/santa-2026-joint-recipes-for-large-puzzles), [lucifer19’s Elf Calculator X-Ray](https://www.kaggle.com/code/lucifer19/santa-2026-the-elf-calculator-x-ray), [Bikram Basnet’s Arithmetic Graph Rewrites](https://www.kaggle.com/code/bikrambasnet1/santa-2026-arithmetic-graph-rewrites), [Georgy Mamarin’s First Target analysis](https://www.kaggle.com/code/georgymamarin/santa-2026-why-the-first-target-costs-3x-more), [Aman Atar’s Fast Validator, EDA & SOTA Baseline](https://www.kaggle.com/code/amanatar/santa-2026-fast-validator-eda-sota-baseline), [Elias T.-H. Shieh’s Verified Best Programs](https://www.kaggle.com/code/b05204047elias/verified-best-programs-142-856), the konbu17 portfolio, and this notebook’s earlier portfolio.

Earlier versions drew principally on [konbu17’s Santa 2026 Elf Calculator Programs](https://www.kaggle.com/datasets/konbu17/santa-2026-elf-calculator-programs), released under Apache 2.0. The local experiments also evaluated [Elias T.-H. Shieh’s Elf Calculator Verified Best Programs](https://www.kaggle.com/datasets/b05204047elias/elf-calculator-verified-best-programs) under Apache 2.0 and [thisray’s Santa 2026 Two-Step Dictionary Submission](https://www.kaggle.com/datasets/thisray/santa-2026-two-step-dictionary-submission) under CC0.

The upstream portfolio credits [Tony Li](https://www.kaggle.com/code/tonylica/elf-calculator-with-register-reuse), [Sargis Khachatryan’s program rewrites](https://www.kaggle.com/code/avazaku/elf-calculator-shorter-register-programs) and [target rebuilds](https://www.kaggle.com/code/avazaku/elf-calc-milp-recipe-selection-target-rebuilds), [Mizero Lucky Gall](https://www.kaggle.com/code/mizeroluckygall/elf-calc-cost-aware-registers-peephole-pass), [Elias T.-H. Shieh](https://www.kaggle.com/code/b05204047elias/verified-best-of-public-programs-161-8k), [thisray](https://www.kaggle.com/code/thisray/beam-search-over-a-two-step-dictionary-174-827), [Malyshev Danil](https://www.kaggle.com/code/malyshevdanil/santa-2026-getting-started-elf-calculator), and [samanyu1808](https://www.kaggle.com/code/samanyu1808/elf-calculator-portfolio). [Upstream portfolio notebook](https://www.kaggle.com/code/konbu17/santa-2026-wider-dictionary-portfolio-163k)

The modified portfolio is distributed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Notice from Elf Calculator Verified Best Programs

These programs for the 1,000 scored puzzles of Santa 2026 - The Elf Calculator score 161,835.
They were built from public work released under the Apache License 2.0:

- konbu17, Santa 2026 Elf Calculator Programs (dataset, version 2) and the notebook
  Santa 2026: Wider Dictionary + Portfolio, which contains Tony Li's beam-search solver from
  Elf Calculator With Register Reuse.
- Mizero Lucky Gall, Elf Calc | Cost-Aware Registers + Peephole Pass.

This dataset is released under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
`sources.csv` lists, for every puzzle, the instruction count and the step that produced the program.

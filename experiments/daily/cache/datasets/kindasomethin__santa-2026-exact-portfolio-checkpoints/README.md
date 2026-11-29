# Santa 2026 exact portfolio checkpoints

The latest version contains the exact CSV behind public score **126,871**
(submission `59047607`, 2026-11-28 10:10:07.493 UTC), its independent
1,000-puzzle replay, immutable hashes, and a conservative stage-level
provenance trail. It improves the previous executed 126,880 notebook by
**9 instructions across 8 puzzles**, improves the verified 128,481
frontier by **1,610 instructions across 563 puzzles**, and is **11,570
instructions shorter across 969 puzzles** than the retained 138,441
provenance base.

## Files

- `submission_126871.csv` — official scored artifact, SHA-256
  `757cd5b67acc903b88a4750a906c1a2c47d427f46b13ceda3b658b1b0c5f801e`.
- `validation_126871.json` — exact replay report for all 1,000 puzzles.
- `submission_126883.csv`, `submission_126884.csv`, `submission_128173.csv`,
  and their validation reports — the three prior scored checkpoints retained
  for an auditable progression.
- `row_attribution.csv` — final/previous lengths and every improving stage.
- `delta_vs_checkpoint_138441.csv` — all 969 improved rows and their programs.
- `checkpoint_stage_deltas.csv` — monotone stage scores, row counts, hashes,
  and source URLs.
- `checkpoint_history.csv` — official submission/version history.
- `provenance.json` — machine-readable hashes and source lineage.

## Reproducibility

The companion notebook loads the official puzzles, checks every arithmetic and
resource rule, replays all 1,000 programs with Python integers, asserts the
score and SHA-256, then writes a byte-identical `submission.csv`.

The optimizer portfolio is kept separate from the referee. The checkpoint was
built by monotonically accepting only shorter exact-valid rows through:

1. a fresh public-output union and Hansen MeetSearch gate (138,169);
2. Hansen neighborhood/regrow passes and a strict merge (138,142);
3. an exact union of newer public programs, Hansen g4/g8 regrow, Deterministic
   Atlas, and depth-5 graph-chain candidates (138,093);
4. exact row gates from Atakan V24 and Ozertuu V35 (138,084);
5. a fresh Deterministic Atlas and cross-donor CP-SAT union (138,073);
6. Roman V35 and Ozertuu V29 public-frontier guards (138,068);
7. Atakan V28's distinct multi-branch frontier gate (138,056);
8. Ozertuu starter V32's complementary exact row gate (138,033);
9. Hansen neighborhood/regrow g6 and g8 (138,007);
10. Roman V36 plus Atakan V29 direct/tight interface closure (137,999);
11. Atakan V29 partial interface closure (137,980);
12. a fresh Ozertuu/Roman public gate (137,978);
13. Atakan V29 mixed interface closure (137,976);
14. Hansen g3/g4 plus fixed-point Atlas rows (137,946);
15. Prvsiyan, Roman, Asterios, and Atakan-interface exact union (137,926);
16. a Hansen diversified-regrow checkpoint gate (137,923);
17. fresh public gates, repeated Atakan interface closure, and a later Hansen
    diversified-regrow union (137,898);
18. fresh Prvsiyan/Asterios rows plus the next Hansen diversified-regrow cache
    union (137,887);
19. Asterios's refreshed public gate plus the second Hansen diversified-regrow
    wave (137,877);
20. fresh Prvsiyan/Roman public rows plus continuing second-wave Hansen regrow
    rows (137,870).
21. fresh Asterios/Prvsiyan exact gates plus the next Hansen second-wave
    diversified-regrow rows (137,861).
22. continued Hansen diversified regrow plus reopened Atakan V29 interface
    closure on changed dependency graphs (137,844).
23. fresh public exact gates, diversified/deep Hansen regrow, and equal-cost
    cross-donor Atakan V29 interface closure (137,822).
24. RoyalAce graph/residual search, fresh Asterios/Prvsiyan gates, Hansen deep
    regrow, and graph-dependent Atakan V29 fixed-point closure (137,798).
25. broadened Royal cross-donor graph search, deeper Hansen regrow, and fresh
    Asterios/Ozertuu exact public gates (137,787).
26. another deep-regrow pair plus exact Ozertuu/Roman public-frontier guards
    (137,782).
27. deeper Hansen regrow, an expanded Royal cross-donor rebase, and two fresh
    Asterios/Atakan multiplier-frontier guards (137,770).
28. the next deep-regrow wave plus graph-dependent Atakan V29 fixed-point
    closure on freshly changed rows (137,759).
29. resumed deep-regrow caches plus alternating Atakan V28 multiplier-frontier
    and V29 interface-closure fixed points (137,738).
30. a fresh public union, diversified regrow, and Royal/Atakan closure
    checkpoint (137,710).
31. RoyalAce's exact 135,895 public frontier, strictly unioned with three
    retained local Hansen rows (135,892).
32. Atakan V29 direct closure on all Royal-changed dependency graphs (135,880).
33. a tight Atakan V29 fixed-point follow-up (135,879).
34. Atakan V28 style-13 multiplier-frontier closure (135,874).
35. seven complementary fresh Hansen regrow rows, strictly unioned with the
    Royal/Atakan frontier (135,867).
36. fresh exact public complements, whole-value-DAG LNS, and multi-bank
    helper-bridge CP-SAT with exact 48-register recompilation (135,826).
37. fresh Roman/Ozertuu exact public defense plus a new paired group-8
    joint-helper whole-DAG pass (135,812).
38. larger group-10/12 reordered paired-helper networks plus a fresh Roman
    exact public complement (135,806).
39. RoyalAce's 134,124 public frontier strictly unioned with 26 shorter GoodPJW
    rows, while retaining RoyalAce's one-point complement to GoodPJW (134,091).
40. Hansen's public-assisted bank unioned with RoyalAce's refreshed exact
    frontier, retaining exact equal-length diversity variants (134,060).
41. diversified RoyalAce graph-pool replay plus exact local GCC search wins
    (134,053).
42. two complementary rows from RoyalAce's reproducible retained replay
    (134,051).
43. fresh Royal public complements and a second expanded exact graph-pool batch
    (134,037).
44. Alex Chilton's fresh exact one-row complement (134,036).
45. GoodPJW's 134,047 notebook strictly unioned at row level, adding 17
    complementary instructions (134,019).
46. RoyalAce's reproducible 134,023 frontier adding the final exact complement
    (134,018).
47. RoyalAce's 134,019 retained replay adding four exact complementary rows
    (134,014).
48. a 432-job cap-16 diversified graph-pool batch adding 12 instructions across
    nine rows (134,002).
49. RoyalAce's 134,016 retained replay adding three more exact complements
    (133,999).
50. RoyalAce's reproducible 134,005 graph-search frontier adding nine
    complementary instructions across seven rows (133,990).
51. a disjoint 192-job cap-16 graph-pool batch adding seven exact instructions
    across six rows (133,983).
52. RoyalAce's reproducible 133,825 frontier, strictly unioned row by row,
    adding 169 complementary instructions (133,814).
53. Asterios's reproducible 133,824 notebook adding its disclosed exact
    `scored_0295` local-search complement (133,813).
54. the live GoodPJW, Pardheev, Asterios, Ozertuu, RoyalAce, Rudolph, Atlas,
    and earlier exact row union, followed by two fresh CPU graph-search wins on
    `scored_0142` and `scored_0158` (132,018).
55. Kevin Smith's verified public frontier wave, accepted only through exact
    row-level replay (128,481).
56. Ozertuu's major exact frontier wave, adding 156 complementary instructions
    across 65 puzzles beyond the verified 128,481 frontier (128,325).
57. the strict Ozertuu/GoodPJW `scored_0150` complement, reducing that program
    from 161 to 160 instructions (128,324).
58. GoodPJW's strict `scored_0576` complement, reducing that program from 156
    to 155 instructions (128,323).
59. Ozertuu's strict `scored_0207` complement, reducing that program from 217
    to 216 instructions (128,322).
60. Ishan's strict `scored_0226` complement, reducing that program from 114 to
    113 instructions while retaining 30 equal-length search-diversity variants
    (128,321).
61. GoodPJW's strict `scored_0634` complement, reducing that program from 159
    to 158 instructions while retaining 57 equal-length variants (128,320).
62. GoodPJW's strict `scored_0979` complement, reducing that program from 166
    to 165 instructions while retaining 57 equal-length variants (128,319).
63. Alex Chilton's strict `scored_0834` complement, reducing that program from
    208 to 207 while retaining 64 equal-length lineage variants (128,318).
64. GoodPJW's immediate re-search of `scored_0834`, reducing it again from 207
    to 206 instructions while retaining 64 equal-length variants (128,317).
65. a fresh exact public union followed by a locally reproduced Ross-style
    simulated-annealing rewrite of `scored_0587` from 143 to 142, giving 11
    instructions across nine puzzles beyond the last executed notebook
    (128,306).
66. the strict GoodPJW/Ozertuu/Ross exact row union, adding one instruction
    each on `scored_0150`, `scored_0328`, `scored_0678`, and `scored_0857`
    while retaining the private `scored_0587` program (128,302).
67. the major GoodPJW/Ozertuu exact frontier wave followed by Avazaku's strict
    `scored_0486` complement, saving 123 instructions across 93 puzzles from
    the previous executed notebook (128,179).
68. Ozertuu's strict public `scored_0152` complement plus our private CPU
    triwalk rewrite of `scored_0997` from 103 to 102 (128,177).
69. a private CPU triwalk rewrite of `scored_0142` from 110 to 109 (128,176).
70. a private CPU triwalk rewrite of `scored_0486` from 97 to 96 (128,175).
71. a private CPU triwalk rewrite of `scored_0141` from 120 to 119 (128,174).
72. GoodPJW's strict `scored_0102` complement, reducing that program from 113
    to 112 instructions while retaining the private `scored_0141` win
    (128,173).
73. a fresh GoodPJW/Ozertuu exact public wave, plus our private CPU triwalk
    rewrite of `scored_0071` from 103 to 102 (126,884).
74. Alex/Ozertuu's strict `scored_0762` complement, reducing that program from
    262 to 261 instructions (126,883).
75. a fresh exact public wave plus the private CPU `scored_0629` rewrite and
    GoodPJW's complementary `scored_0933` cut, saving twelve instructions across
    eleven puzzles from the 126,883 checkpoint (126,871).

`row_attribution.csv` records the full stage trace, including exact equal-length
diversity substitutions that do not affect the score. Because several stages
are multi-source unions, ambiguous rows are not assigned to a single author.

## Credits and license

The public wave includes programs or lineage from Ozertuu, Prvsiyan, Nilanjan
Lahiri, Sacuscreed, Atakan Aldemir, Mizero Lucky Gall, Roman Rozen, Asterios
Panoras, RoyalAce/E-Max AI, and earlier checkpoint contributors. Local exact
candidates use Hansen0223's MeetSearch/neighborhood ideas, Pablo Diego's
Deterministic Atlas, and the Juan Severiano exact solver lineage. URLs are
retained in the stage and row tables; please credit and upvote the upstream
authors.

Upstream Apache-2.0 and CC0 artifacts retain their licenses. Several Kaggle
outputs and Hansen's repository do not state a separate license, so this
dataset uses Kaggle's `other` label and does not purport to relicense them.

# Annealing positive control: scored_0379 from public 109, unseeded (target: 108)

## v1 (anneal.py): FAILED, 5.5 CPU-hours, best 109 on 7 seeds
- 2 seeds x 15 min, 5 seeds x 60 min (about 98M moves each), one core per seed, 8 PT replicas, T 0.3-1.5.
- Moves were sampled at random and rejected: only about 2-3% of reroute/compound proposals were valid, so
  effective move count was roughly 2M per seed, not 98M. Dead-value cap 4.
- Conclusion: this version fails its kill condition. The annealing idea is not recorded as failed.

## v2 (anneal2.py): valid-by-construction, generator-proposed moves
- One-step index over held values; reroutes, compound insert+reroute (depth 1 and 2) and hub inserts
  (scored against the current program, no oracle information) come from the index.
- Fixed during development: remove_live could create cycles; hub scoring was recomputed on every change.
- Budget: 5 seeds x 60 min = 5 CPU-hours, pass = 108 unseeded. 
- RESULT: FAILED. 5 seeds x 60 min (about 7.5M moves each; roughly 3x fewer moves than v1, but reroute proposals
  were valid ~100% and compound ~37% of the time), best 109 on every seed, no 108. Meets the kill condition
  (no 108 after about 5 CPU-hours across several seeds).

## Conclusion
Both versions fail the positive control. Total 10.5 CPU-hours, no 108 from 109 unseeded.
Not yet tested (would need a decision): calibrating the move set by seeding it with part of the known answer,
to separate a move-set/temperature problem from a search-space problem.

## Calibration (diagnostic only, not a result): partial knowledge of the known 108, 2 seeds x 30 min each
Given values are pinned as extra dead values (anneal2.py give=). Outputs in experiments/anneal/calib/.
- All 11 new values given, unconnected: 108 within 1 s on both seeds. The move set can express the path; scoring is fine.
- 787994 given: 109 on both seeds (about 3.9M moves each).
- 787994 and 11827 both given: 109 on both seeds (about 4.0M moves each).
- Sanity, start from the 108 at normal temperatures: stays at 108/109, cold replica keeps returning to 108.
Reading: even with both hubs given, the annealer does not find the other 9 values (948, 11408, 1707449, 1712137,
92822711, 93610705, 747018312, 168556463376, 1421827970697) or the reroutes through them. So hub discovery is not the
only barrier; the remaining values are also not found by this move set at these temperatures.

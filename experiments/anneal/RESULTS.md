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
- Budget: 5 seeds x 60 min = 5 CPU-hours, pass = 108 unseeded. Result below.

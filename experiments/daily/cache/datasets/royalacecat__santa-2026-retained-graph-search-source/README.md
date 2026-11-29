# Readable graph search source

These C++ files adapt Wang Jakie's public arithmetic graph search:
https://www.kaggle.com/code/wangjakie/santa-2026-arithmetic-recipe-pool-and-milp

The `_seeded` variants initialize the existing crossover pool with validated historical graphs.
The `_retained` variants additionally keep those initial donor graphs when pruning the working pool;
generated graphs remain subject to the pool cap. A paired experiment and its limits are described
in the companion Notebook. `source_hashes.json` records exact file contents.

The `_retained_oldest5` variants retain the same donors while restricting eviction to the five oldest dynamic entries, enabling a paired comparison of eviction windows.

The `_diverse` variants retain initial donors and evict a dynamic graph most similar to another graph, testing whether structural variety helps crossover.

The `_diverse16` variants change only the dynamic-pool cap from 12 to 16 for the paired capacity experiment.

The `_diverse_deep` variants widen the requested perturbation count from 3–10 to 3–18; see the paired experiment for outcomes and limits.

The `_crossover14` variants use `cross_more.inc` to try fourteen graph recombinations instead of seven; compare identical seeds and budgets before generalizing.

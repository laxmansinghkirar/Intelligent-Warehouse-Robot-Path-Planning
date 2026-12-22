# ACO Performance Optimization — Phase 5A

## What changed

The ACO search now prepares static warehouse information once per call:

- A walkable-cell adjacency graph, including canonical undirected edge keys.
- Manhattan heuristic weights for each walkable cell.
- Both direct and log-space heuristic weights, so the common `alpha=1.0`
  case can use direct roulette weights while other values retain the stable
  log-space path.

It also reuses the visited set without copying it on each move, measures each
successful path's turns and objective cost once, and reuses the cost during
pheromone deposition. A newly discovered best path is validated; all candidate
moves originate from the prevalidated adjacency graph.

No A* logic, visualizer controls, ACO parameters, objective definition, or
pheromone update rule were changed.

## Verification

- Unit tests: **26 passed**.
- Python compilation: passed.
- Deterministic equivalence check: **128 runs** across four warehouse layouts,
  four parameter configurations, and eight seeds. Paths, costs, best-cost
  histories, success counts, iteration-success sequences, and final pheromone
  values matched the original Phase 4 implementation in all cases.

## Benchmark comparison

The following measurements were collected in the build environment using the
same 10 × 14 demonstration warehouse, 14 obstacles, 30 ants, 100 iterations,
`alpha=1.0`, `beta=2.0`, turn penalty `1.0`, and seed `42`. Each measurement
used one warm-up run followed by 11 timed runs; medians are reported.

| Measurement | Original Phase 4 | Optimized Phase 5A |
|---|---:|---:|
| ACO median | 306.77 ms | 89.56 ms |
| A* median | 0.128 ms | 0.127 ms |
| ACO route | 18 steps, 2 turns | 18 steps, 2 turns |
| ACO objective cost | 20.00 | 20.00 |
| Successful ant attempts | 1,878 / 3,000 | 1,878 / 3,000 |
| ACO success rate | 62.6% | 62.6% |

ACO runtime was approximately **3.42× faster** in this comparison (about a
**70.8% reduction**). The ACO route and search statistics were unchanged.

Absolute timings and the ACO-to-A* ratio depend strongly on CPU, Python version,
and background load. Use the included benchmark on the target computer before
reporting performance figures in the final project report.

## Reproduce locally

From the project root:

```bash
python -m benchmarks.benchmark_aco --runs 11 --ants 30 --iterations 100 --seed 42
```

The benchmark runs the same demo map and prints median A* and ACO times, the
runtime ratio, path metrics, success rate, and optimality gap.

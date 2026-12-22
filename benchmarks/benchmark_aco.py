"""Benchmark A* and ACO on the project's default warehouse map.

Run from the project root:
    python -m benchmarks.benchmark_aco
    python -m benchmarks.benchmark_aco --runs 21 --ants 30 --iterations 100

The reported timings are medians from the algorithm result objects. They are
machine- and Python-version-dependent; compare runs on the same machine.
"""

from __future__ import annotations

import argparse
from statistics import median

from algorithms import ACOConfig, aco_search, astar_search
from environment import Warehouse


def build_demo_warehouse() -> Warehouse:
    return Warehouse(
        rows=10,
        cols=14,
        start=(1, 1),
        goal=(8, 12),
        obstacles={
            (2, 3), (3, 3), (4, 3), (5, 3),
            (5, 4), (5, 5), (5, 6), (5, 7),
            (2, 8), (3, 8), (4, 8),
            (7, 9), (7, 10), (7, 11),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=11, help="Timed runs per algorithm (default: 11)")
    parser.add_argument("--ants", type=int, default=30, help="Ants per iteration (default: 30)")
    parser.add_argument("--iterations", type=int, default=100, help="ACO iterations (default: 100)")
    parser.add_argument("--seed", type=int, default=42, help="ACO random seed (default: 42)")
    parser.add_argument("--turn-penalty", type=float, default=1.0, help="Cost per turn (default: 1.0)")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    warehouse = build_demo_warehouse()
    config = ACOConfig(
        ants=args.ants,
        iterations=args.iterations,
        alpha=1.0,
        beta=2.0,
        evaporation_rate=0.3,
        initial_pheromone=1.0,
        deposit_constant=1.0,
        turn_penalty=args.turn_penalty,
    )

    # Warm up imports and interpreter paths before collecting timings.
    astar_search(warehouse, turn_penalty=args.turn_penalty)
    aco_search(warehouse, config, seed=args.seed)

    astar_times: list[float] = []
    aco_times: list[float] = []
    last_astar = None
    last_aco = None
    for _ in range(args.runs):
        last_astar = astar_search(warehouse, turn_penalty=args.turn_penalty)
        last_aco = aco_search(warehouse, config, seed=args.seed)
        astar_times.append(last_astar.elapsed_seconds)
        aco_times.append(last_aco.elapsed_seconds)

    astar_median = median(astar_times)
    aco_median = median(aco_times)

    print("WAREHOUSE PATH-PLANNING BENCHMARK")
    print(f"Map: {warehouse.rows}x{warehouse.cols} | Obstacles: {len(warehouse.obstacles)}")
    print(f"ACO: {args.ants} ants x {args.iterations} iterations | seed={args.seed}")
    print(f"Timed runs: {args.runs} (one warm-up run excluded)")
    print()
    print(f"A* median:  {astar_median * 1000:.3f} ms")
    print(f"ACO median: {aco_median * 1000:.3f} ms")
    if astar_median > 0:
        print(f"ACO / A* runtime ratio: {aco_median / astar_median:.1f}x")
    print()

    if last_astar and last_aco and last_astar.found and last_aco.found:
        gap = (last_aco.cost - last_astar.cost) / last_astar.cost * 100 if last_astar.cost else 0.0
        print(f"A*:  steps={last_astar.steps}, turns={last_astar.turns}, cost={last_astar.cost:.2f}")
        print(
            f"ACO: steps={last_aco.steps}, turns={last_aco.turns}, "
            f"cost={last_aco.cost:.2f}, success={last_aco.success_rate:.1%}"
        )
        print(f"ACO optimality gap: {gap:.2f}%")
    else:
        print("At least one algorithm did not find a route on the demo map.")


if __name__ == "__main__":
    main()

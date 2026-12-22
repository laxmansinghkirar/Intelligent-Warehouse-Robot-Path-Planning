"""Run a console demo comparing A* and Ant Colony Optimization."""

from algorithms import ACOConfig, aco_search, astar_search
from environment import Warehouse, manhattan_distance


def main() -> None:
    warehouse = Warehouse(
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
    turn_penalty = 1.0

    print("WAREHOUSE ROBOT PATH PLANNING — A* vs ACO")
    print("S = start | G = goal | # = obstacle | * = route | . = free")
    print(f"Warehouse: {warehouse.rows}x{warehouse.cols}")
    print(f"Start: {warehouse.start} | Goal: {warehouse.goal}")
    print(f"Manhattan lower bound: {manhattan_distance(warehouse.start, warehouse.goal)} steps")

    astar_result = astar_search(warehouse, turn_penalty=turn_penalty)
    aco_config = ACOConfig(
        ants=30,
        iterations=100,
        alpha=1.0,
        beta=2.0,
        evaporation_rate=0.3,
        initial_pheromone=1.0,
        deposit_constant=1.0,
        turn_penalty=turn_penalty,
    )
    aco_result = aco_search(warehouse, aco_config, seed=42)

    print("\nA* route")
    if astar_result.found:
        print(warehouse.render(astar_result.path))
        print(
            f"Steps: {astar_result.steps} | Turns: {astar_result.turns} | "
            f"Cost: {astar_result.cost:.2f} | "
            f"Expanded states: {astar_result.expanded_nodes} | "
            f"Time: {astar_result.elapsed_seconds * 1000:.3f} ms"
        )
    else:
        print("A* did not find a route.")

    print("\nACO best route")
    if aco_result.found:
        print(warehouse.render(aco_result.path))
        print(
            f"Steps: {aco_result.steps} | Turns: {aco_result.turns} | "
            f"Cost: {aco_result.cost:.2f} | "
            f"Successful ants: {aco_result.successful_ants}/"
            f"{aco_config.ants * aco_config.iterations} | "
            f"Success rate: {aco_result.success_rate:.1%} | "
            f"Time: {aco_result.elapsed_seconds * 1000:.3f} ms"
        )
        print(f"Best-cost history (first 10): {aco_result.best_cost_history[:10]}")
    else:
        print("ACO ants did not construct a complete route in this run.")

    if astar_result.found and aco_result.found:
        gap = ((aco_result.cost - astar_result.cost) / astar_result.cost) * 100
        print(f"\nACO optimality gap relative to A*: {gap:.2f}%")
        print("A* is the optimal baseline for the shared cost function; ACO is stochastic.")


if __name__ == "__main__":
    main()

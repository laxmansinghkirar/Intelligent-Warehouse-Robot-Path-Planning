"""Ant route construction and transition selection for Ant Colony Optimization.

The optimized search path accepts a precomputed adjacency graph and cached
heuristic weights. The public ``construct_ant_path`` wrapper remains available
for callers that only have a Warehouse instance.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

from environment.grid import Position, manhattan_distance
from environment.warehouse import Warehouse

Edge = tuple[Position, Position]
Transition = tuple[Position, Edge]
Adjacency = Mapping[Position, tuple[Transition, ...]]


def edge_key(first: Position, second: Position) -> Edge:
    """Return a canonical key for an undirected edge between adjacent cells."""
    return (first, second) if first <= second else (second, first)


def _choose_by_roulette(
    neighbours: Sequence[Transition],
    visited: set[Position],
    pheromones: Mapping[Edge, float],
    heuristic_weights: Mapping[Position, float],
    heuristic_log_weights: Mapping[Position, float],
    alpha: float,
    rng: random.Random,
) -> Position | None:
    """Choose an unvisited neighbour using roulette-wheel sampling.

    The common alpha=1 case uses direct weights (tau * eta**beta), avoiding
    repeated logarithms and exponentials. A log-space fallback retains numeric
    stability for other alpha values or if direct weights underflow/overflow.
    """
    if alpha == 1.0:
        weighted_candidates: list[tuple[Position, float]] = []
        total = 0.0
        for candidate, edge in neighbours:
            if candidate in visited:
                continue
            weight = pheromones[edge] * heuristic_weights[candidate]
            weighted_candidates.append((candidate, weight))
            total += weight

        if not weighted_candidates:
            return None

        if total > 0.0 and math.isfinite(total):
            threshold = rng.random() * total
            cumulative = 0.0
            for candidate, weight in weighted_candidates:
                cumulative += weight
                if threshold < cumulative:
                    return candidate
            # Floating-point rounding can make threshold equal to total.
            return weighted_candidates[-1][0]

    candidates: list[Position] = []
    log_weights: list[float] = []
    for candidate, edge in neighbours:
        if candidate in visited:
            continue
        candidates.append(candidate)
        log_weights.append(
            alpha * math.log(pheromones[edge]) + heuristic_log_weights[candidate]
        )

    if not candidates:
        return None

    max_log_weight = max(log_weights)
    weights = [math.exp(value - max_log_weight) for value in log_weights]
    total = sum(weights)
    threshold = rng.random() * total

    cumulative = 0.0
    for candidate, weight in zip(candidates, weights):
        cumulative += weight
        if threshold < cumulative:
            return candidate
    return candidates[-1]


def construct_ant_path_precomputed(
    start: Position,
    goal: Position,
    adjacency: Adjacency,
    pheromones: Mapping[Edge, float],
    heuristic_weights: Mapping[Position, float],
    heuristic_log_weights: Mapping[Position, float],
    *,
    alpha: float,
    rng: random.Random,
    max_steps: int,
) -> tuple[Position, ...] | None:
    """Construct one simple start-to-goal route using precomputed grid data."""
    current = start
    path = [current]
    visited = {current}

    for _ in range(max_steps):
        if current == goal:
            return tuple(path)

        next_cell = _choose_by_roulette(
            adjacency.get(current, ()),
            visited,
            pheromones,
            heuristic_weights,
            heuristic_log_weights,
            alpha,
            rng,
        )
        if next_cell is None:
            return None

        path.append(next_cell)
        visited.add(next_cell)
        current = next_cell

        if current == goal:
            return tuple(path)

    return None


def construct_ant_path(
    warehouse: Warehouse,
    pheromones: Mapping[Edge, float],
    *,
    alpha: float,
    beta: float,
    rng: random.Random,
    max_steps: int,
) -> tuple[Position, ...] | None:
    """Construct one route using a Warehouse directly (compatibility wrapper).

    ``aco_search`` uses the precomputed variant to avoid rebuilding neighbours
    and heuristic information for every ant.
    """
    adjacency: dict[Position, tuple[Transition, ...]] = {}
    for row in range(warehouse.rows):
        for col in range(warehouse.cols):
            cell = (row, col)
            if warehouse.is_walkable(cell):
                adjacency[cell] = tuple(
                    (neighbour, edge_key(cell, neighbour))
                    for neighbour in warehouse.get_neighbors(cell)
                )

    heuristic_weights = {
        cell: (1.0 / (1.0 + manhattan_distance(cell, warehouse.goal))) ** beta
        for cell in adjacency
    }
    heuristic_log_weights = {
        cell: beta * math.log(1.0 / (1.0 + manhattan_distance(cell, warehouse.goal)))
        for cell in adjacency
    }
    return construct_ant_path_precomputed(
        warehouse.start,
        warehouse.goal,
        adjacency,
        pheromones,
        heuristic_weights,
        heuristic_log_weights,
        alpha=alpha,
        rng=rng,
        max_steps=max_steps,
    )

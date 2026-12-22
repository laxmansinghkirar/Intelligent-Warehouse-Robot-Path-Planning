"""Optimized Ant Colony Optimization for four-direction warehouse planning."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from time import perf_counter

from environment.grid import Position, manhattan_distance
from environment.warehouse import Warehouse

from .ant import Adjacency, Edge, Transition, construct_ant_path_precomputed, edge_key
from .path_metrics import count_turns


@dataclass(frozen=True)
class ACOConfig:
    """Configurable ACO parameters for one warehouse search.

    These are starting values for this project, not universally optimal
    settings. They should be tuned experimentally for different maps.
    """

    ants: int = 30
    iterations: int = 100
    alpha: float = 1.0
    beta: float = 2.0
    evaporation_rate: float = 0.3
    initial_pheromone: float = 1.0
    deposit_constant: float = 1.0
    turn_penalty: float = 1.0
    max_steps: int | None = None


@dataclass(frozen=True)
class ACOResult:
    """Best route and run statistics returned by ACO."""

    path: tuple[Position, ...] | None
    cost: float | None
    steps: int
    turns: int
    iterations_completed: int
    ants_per_iteration: int
    successful_ants: int
    success_rate: float
    elapsed_seconds: float
    best_cost_history: tuple[float | None, ...]
    iteration_successes: tuple[int, ...]
    pheromone_levels: tuple[tuple[Position, Position, float], ...] = ()

    @property
    def found(self) -> bool:
        """Whether at least one ant constructed a complete route."""
        return self.path is not None


def _validate_config(config: ACOConfig) -> None:
    if not isinstance(config, ACOConfig):
        raise TypeError("config must be an ACOConfig instance")

    for name in ("ants", "iterations"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")

    for name in (
        "alpha",
        "beta",
        "evaporation_rate",
        "initial_pheromone",
        "deposit_constant",
        "turn_penalty",
    ):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

    if config.alpha < 0 or config.beta < 0:
        raise ValueError("alpha and beta must be non-negative")
    if not 0 <= config.evaporation_rate < 1:
        raise ValueError("evaporation_rate must be in the range [0, 1)")
    if config.initial_pheromone <= 0:
        raise ValueError("initial_pheromone must be positive")
    if config.deposit_constant <= 0:
        raise ValueError("deposit_constant must be positive")
    if config.turn_penalty < 0:
        raise ValueError("turn_penalty must be non-negative")

    if config.max_steps is not None:
        if isinstance(config.max_steps, bool) or not isinstance(config.max_steps, int):
            raise TypeError("max_steps must be an integer or None")
        if config.max_steps <= 0:
            raise ValueError("max_steps must be positive")


def _build_search_graph(warehouse: Warehouse) -> tuple[dict[Position, tuple[Transition, ...]], list[Edge]]:
    """Precompute walkable adjacency and each undirected edge once."""
    adjacency: dict[Position, tuple[Transition, ...]] = {}
    edges: list[Edge] = []

    for row in range(warehouse.rows):
        for col in range(warehouse.cols):
            cell = (row, col)
            if not warehouse.is_walkable(cell):
                continue

            transitions: list[Transition] = []
            for neighbour in warehouse.get_neighbors(cell):
                edge = edge_key(cell, neighbour)
                transitions.append((neighbour, edge))
                if cell < neighbour:
                    edges.append(edge)
            adjacency[cell] = tuple(transitions)

    return adjacency, edges


def _build_heuristic_weights(
    adjacency: Adjacency,
    goal: Position,
    beta: float,
) -> tuple[dict[Position, float], dict[Position, float]]:
    """Cache ordinary and log-space heuristic weights for every walkable cell."""
    weights: dict[Position, float] = {}
    log_weights: dict[Position, float] = {}
    for cell in adjacency:
        eta = 1.0 / (1.0 + manhattan_distance(cell, goal))
        weights[cell] = eta ** beta
        log_weights[cell] = beta * math.log(eta)
    return weights, log_weights


def _measure_constructed_path(
    path: tuple[Position, ...], turn_penalty: float
) -> tuple[int, float]:
    """Measure a path known to be adjacent by construction, without revalidation."""
    turns = 0
    previous_direction: tuple[int, int] | None = None
    for first, second in zip(path, path[1:]):
        direction = (second[0] - first[0], second[1] - first[1])
        if previous_direction is not None and direction != previous_direction:
            turns += 1
        previous_direction = direction

    steps = len(path) - 1
    return turns, float(steps + turn_penalty * turns)


def aco_search(
    warehouse: Warehouse,
    config: ACOConfig | None = None,
    *,
    seed: int | None = None,
) -> ACOResult:
    """Find a warehouse route using Ant Colony Optimization.

    Transition probability for a candidate next cell ``j`` is proportional to
    ``pheromone(i,j)**alpha * heuristic(j)**beta``, where
    ``heuristic(j) = 1 / (1 + ManhattanDistance(j, goal))``.

    After each iteration, pheromone evaporates on every feasible edge. Each
    successful ant deposits ``Q / J(path)`` on every edge it used, where the
    shared project objective is ``J = steps + turn_penalty * turns``.

    Neighbours and heuristic weights are precomputed once per search. This
    preserves the algorithm's transition rule while avoiding repeated grid
    validation and Manhattan-distance calculations for every ant movement.
    """
    if not isinstance(warehouse, Warehouse):
        raise TypeError("warehouse must be a Warehouse instance")
    settings = config if config is not None else ACOConfig()
    _validate_config(settings)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")

    started_at = perf_counter()
    rng = random.Random(seed)

    # Static map data does not change during an ACO run, so build it only once.
    adjacency, edges = _build_search_graph(warehouse)
    heuristic_weights, heuristic_log_weights = _build_heuristic_weights(
        adjacency, warehouse.goal, float(settings.beta)
    )
    pheromones: dict[Edge, float] = {
        edge: float(settings.initial_pheromone) for edge in edges
    }

    free_cells = warehouse.rows * warehouse.cols - len(warehouse.obstacles)
    max_steps = settings.max_steps or max(1, free_cells - 1)

    best_path: tuple[Position, ...] | None = None
    best_cost = math.inf
    best_turns = 0
    best_cost_history: list[float | None] = []
    iteration_successes: list[int] = []
    total_successful_ants = 0

    evaporation_multiplier = 1.0 - settings.evaporation_rate

    for _iteration in range(settings.iterations):
        successful_paths: list[tuple[tuple[Position, ...], float]] = []
        iteration_success_count = 0

        for _ant_index in range(settings.ants):
            path = construct_ant_path_precomputed(
                warehouse.start,
                warehouse.goal,
                adjacency,
                pheromones,
                heuristic_weights,
                heuristic_log_weights,
                alpha=float(settings.alpha),
                rng=rng,
                max_steps=max_steps,
            )
            if path is None:
                continue

            # Routes are assembled exclusively from prevalidated adjacency
            # entries and cannot revisit a cell. Measure their cost once.
            turns, cost = _measure_constructed_path(path, settings.turn_penalty)
            successful_paths.append((path, cost))
            iteration_success_count += 1

            if cost < best_cost:
                # Validate only a newly discovered best route. Every other
                # successful route is valid by construction from the graph.
                valid, message = warehouse.validate_path(path)
                if not valid:
                    raise RuntimeError(f"An ant constructed an invalid path: {message}")
                best_cost = cost
                best_path = path
                best_turns = turns

        total_successful_ants += iteration_success_count
        iteration_successes.append(iteration_success_count)

        # Evaporate pheromone on all feasible edges, including unused edges.
        for edge in pheromones:
            pheromones[edge] *= evaporation_multiplier

        # Reuse the path cost already computed above; no second path scan.
        for path, path_cost in successful_paths:
            deposit = settings.deposit_constant / path_cost
            for first, second in zip(path, path[1:]):
                pheromones[edge_key(first, second)] += deposit

        best_cost_history.append(best_cost if best_path is not None else None)

    elapsed = perf_counter() - started_at
    total_ant_attempts = settings.ants * settings.iterations
    pheromone_levels = tuple(
        (first, second, value)
        for (first, second), value in sorted(pheromones.items())
    )

    if best_path is None:
        return ACOResult(
            path=None,
            cost=None,
            steps=0,
            turns=0,
            iterations_completed=settings.iterations,
            ants_per_iteration=settings.ants,
            successful_ants=total_successful_ants,
            success_rate=total_successful_ants / total_ant_attempts,
            elapsed_seconds=elapsed,
            best_cost_history=tuple(best_cost_history),
            iteration_successes=tuple(iteration_successes),
            pheromone_levels=pheromone_levels,
        )

    return ACOResult(
        path=best_path,
        cost=best_cost,
        steps=len(best_path) - 1,
        turns=best_turns,
        iterations_completed=settings.iterations,
        ants_per_iteration=settings.ants,
        successful_ants=total_successful_ants,
        success_rate=total_successful_ants / total_ant_attempts,
        elapsed_seconds=elapsed,
        best_cost_history=tuple(best_cost_history),
        iteration_successes=tuple(iteration_successes),
        pheromone_levels=pheromone_levels,
    )

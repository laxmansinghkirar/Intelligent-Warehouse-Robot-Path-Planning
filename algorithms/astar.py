"""Turn-aware A* search for a four-direction warehouse grid."""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from time import perf_counter

from environment.grid import Position, manhattan_distance
from environment.warehouse import Warehouse

from .path_metrics import calculate_path_cost, count_turns

Direction = tuple[int, int]
SearchState = tuple[Position, Direction | None]


@dataclass(frozen=True)
class AStarResult:
    """Outcome and measurements from one A* search."""

    path: tuple[Position, ...] | None
    cost: float | None
    steps: int
    turns: int
    expanded_nodes: int
    elapsed_seconds: float

    @property
    def found(self) -> bool:
        """Whether a route from the warehouse start to goal was found."""
        return self.path is not None


def _validate_turn_penalty(turn_penalty: float) -> float:
    if isinstance(turn_penalty, bool) or not isinstance(turn_penalty, (int, float)):
        raise TypeError("turn_penalty must be a real number")
    if not math.isfinite(turn_penalty) or turn_penalty < 0:
        raise ValueError("turn_penalty must be finite and non-negative")
    return float(turn_penalty)


def _reconstruct_path(
    came_from: dict[SearchState, SearchState],
    final_state: SearchState,
) -> tuple[Position, ...]:
    states = [final_state]
    while states[-1] in came_from:
        states.append(came_from[states[-1]])
    states.reverse()
    return tuple(state[0] for state in states)


def astar_search(warehouse: Warehouse, turn_penalty: float = 1.0) -> AStarResult:
    """Find a minimum-cost route using A*.

    The project objective is:

        cost(path) = number_of_steps + turn_penalty * number_of_turns

    The search state stores both the current cell and the direction used to
    enter it. That extra direction is essential: reaching the same cell from
    different directions can lead to different future turn costs.

    Manhattan distance is used as the heuristic. It is admissible and
    consistent for four-direction movement because every move costs at least
    one, while the heuristic deliberately ignores the non-negative turn cost.

    Returns a result with ``path=None`` when no route exists.
    """
    if not isinstance(warehouse, Warehouse):
        raise TypeError("warehouse must be a Warehouse instance")
    penalty = _validate_turn_penalty(turn_penalty)
    started_at = perf_counter()

    start_state: SearchState = (warehouse.start, None)
    start_h = manhattan_distance(warehouse.start, warehouse.goal)

    # Heap records: (f, h, insertion_order, g, state). The insertion counter
    # makes tie handling deterministic and avoids comparing state objects.
    sequence = itertools.count()
    open_heap: list[tuple[float, int, int, float, SearchState]] = [
        (float(start_h), start_h, next(sequence), 0.0, start_state)
    ]
    best_g: dict[SearchState, float] = {start_state: 0.0}
    came_from: dict[SearchState, SearchState] = {}
    expanded_nodes = 0

    while open_heap:
        _f_score, _heuristic, _order, current_g, current_state = heapq.heappop(open_heap)

        # Ignore obsolete heap entries created before a better route was found.
        if current_g != best_g.get(current_state):
            continue

        expanded_nodes += 1
        current_position, incoming_direction = current_state

        if current_position == warehouse.goal:
            path = _reconstruct_path(came_from, current_state)
            valid, message = warehouse.validate_path(path)
            if not valid:  # Defensive check: should never happen with valid neighbours.
                raise RuntimeError(f"A* produced an invalid path: {message}")

            elapsed = perf_counter() - started_at
            steps = len(path) - 1
            turns = count_turns(path)
            return AStarResult(
                path=path,
                cost=calculate_path_cost(path, penalty),
                steps=steps,
                turns=turns,
                expanded_nodes=expanded_nodes,
                elapsed_seconds=elapsed,
            )

        for neighbour in warehouse.get_neighbors(current_position):
            move_direction: Direction = (
                neighbour[0] - current_position[0],
                neighbour[1] - current_position[1],
            )
            is_turn = incoming_direction is not None and move_direction != incoming_direction
            move_cost = 1.0 + (penalty if is_turn else 0.0)
            tentative_g = current_g + move_cost
            next_state: SearchState = (neighbour, move_direction)

            if tentative_g < best_g.get(next_state, math.inf):
                best_g[next_state] = tentative_g
                came_from[next_state] = current_state
                h_score = manhattan_distance(neighbour, warehouse.goal)
                heapq.heappush(
                    open_heap,
                    (
                        tentative_g + h_score,
                        h_score,
                        next(sequence),
                        tentative_g,
                        next_state,
                    ),
                )

    return AStarResult(
        path=None,
        cost=None,
        steps=0,
        turns=0,
        expanded_nodes=expanded_nodes,
        elapsed_seconds=perf_counter() - started_at,
    )

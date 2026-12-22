"""Shared path measurements used by A* and, later, ACO."""

from __future__ import annotations

import math
from collections.abc import Sequence

from environment.grid import Position, is_adjacent


def count_turns(path: Sequence[Position]) -> int:
    """Count direction changes in a path.

    A turn is counted when two consecutive movement directions differ.
    A path with fewer than three cells therefore has zero turns.
    """
    turns = 0
    previous_direction: tuple[int, int] | None = None

    for first, second in zip(path, path[1:]):
        if not is_adjacent(first, second):
            raise ValueError(f"Path contains a non-adjacent move: {first} -> {second}")
        direction = (second[0] - first[0], second[1] - first[1])
        if previous_direction is not None and direction != previous_direction:
            turns += 1
        previous_direction = direction

    return turns


def calculate_path_cost(path: Sequence[Position], turn_penalty: float = 1.0) -> float:
    """Calculate the project objective: number of steps + penalty per turn."""
    if isinstance(turn_penalty, bool) or not isinstance(turn_penalty, (int, float)):
        raise TypeError("turn_penalty must be a real number")
    if not math.isfinite(turn_penalty) or turn_penalty < 0:
        raise ValueError("turn_penalty must be finite and non-negative")
    if not path:
        raise ValueError("Cannot calculate the cost of an empty path")

    steps = len(path) - 1
    return float(steps + turn_penalty * count_turns(path))

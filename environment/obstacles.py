"""Utilities for creating static obstacles in a warehouse grid."""

from __future__ import annotations

import random
from collections.abc import Iterable

from .grid import Position, normalize_positions


def random_obstacles(
    rows: int,
    cols: int,
    count: int,
    *,
    reserved: Iterable[Position] = (),
    seed: int | None = None,
) -> set[Position]:
    """Choose ``count`` unique obstacle cells without blocking reserved cells.

    A seed can be supplied to reproduce the same map. This function only places
    obstacles; it does not guarantee that the start and goal remain connected.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must both be positive")
    if count < 0:
        raise ValueError("count cannot be negative")

    reserved_cells = normalize_positions(reserved)
    for row, col in reserved_cells:
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(f"Reserved cell {(row, col)} is outside the grid")

    available = [
        (row, col)
        for row in range(rows)
        for col in range(cols)
        if (row, col) not in reserved_cells
    ]
    if count > len(available):
        raise ValueError(
            f"Cannot place {count} obstacles: only {len(available)} cells are available"
        )

    rng = random.Random(seed)
    return set(rng.sample(available, count))

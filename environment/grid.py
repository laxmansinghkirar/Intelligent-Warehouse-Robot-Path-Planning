"""Grid helpers for a four-direction warehouse environment."""

from __future__ import annotations

from typing import Final, Iterable

Position = tuple[int, int]

# Fixed order makes neighbour generation deterministic: up, down, left, right.
DIRECTIONS: Final[tuple[tuple[str, int, int], ...]] = (
    ("UP", -1, 0),
    ("DOWN", 1, 0),
    ("LEFT", 0, -1),
    ("RIGHT", 0, 1),
)


def manhattan_distance(a: Position, b: Position) -> int:
    """Return Manhattan distance, appropriate for four-direction movement."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def is_adjacent(a: Position, b: Position) -> bool:
    """Return True when two cells are exactly one orthogonal step apart."""
    return manhattan_distance(a, b) == 1


def normalize_positions(positions: Iterable[Position]) -> set[Position]:
    """Convert an iterable of coordinate pairs into a validated set."""
    normalized: set[Position] = set()
    for position in positions:
        if (
            not isinstance(position, tuple)
            or len(position) != 2
            or not all(isinstance(value, int) for value in position)
        ):
            raise TypeError(f"Invalid grid position: {position!r}. Use (row, column).")
        normalized.add(position)
    return normalized

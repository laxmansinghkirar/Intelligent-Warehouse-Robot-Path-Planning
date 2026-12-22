"""Warehouse grid model used by the path-planning algorithms."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .grid import DIRECTIONS, Position, is_adjacent, normalize_positions
from .obstacles import random_obstacles


class Warehouse:
    """A static, rectangular warehouse with four-direction movement.

    Coordinates are represented as ``(row, column)`` with ``(0, 0)`` at the
    top-left corner. Obstacles are stored separately from start and goal cells.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        start: Position,
        goal: Position,
        obstacles: Iterable[Position] = (),
    ) -> None:
        if not isinstance(rows, int) or not isinstance(cols, int):
            raise TypeError("rows and cols must be integers")
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must both be positive")

        self.rows = rows
        self.cols = cols
        self.start = self._validate_position_type(start, "start")
        self.goal = self._validate_position_type(goal, "goal")
        self.obstacles = normalize_positions(obstacles)

        self._require_in_bounds(self.start, "start")
        self._require_in_bounds(self.goal, "goal")
        if self.start == self.goal:
            raise ValueError("start and goal must be different cells")
        self._validate_obstacles(self.obstacles)

    @staticmethod
    def _validate_position_type(position: Position, label: str) -> Position:
        if (
            not isinstance(position, tuple)
            or len(position) != 2
            or not all(isinstance(value, int) for value in position)
        ):
            raise TypeError(f"{label} must be a (row, column) integer tuple")
        return position

    def _require_in_bounds(self, position: Position, label: str = "position") -> None:
        if not self.in_bounds(position):
            raise ValueError(
                f"{label} {position} is outside the {self.rows}x{self.cols} grid"
            )

    def _validate_obstacles(self, obstacles: set[Position]) -> None:
        for cell in obstacles:
            self._require_in_bounds(cell, "obstacle")
            if cell in (self.start, self.goal):
                raise ValueError(f"Obstacle cannot occupy {cell}: it is the start or goal")

    def in_bounds(self, position: Position) -> bool:
        """Return whether a coordinate is inside the rectangular grid."""
        row, col = position
        return 0 <= row < self.rows and 0 <= col < self.cols

    def is_obstacle(self, position: Position) -> bool:
        """Return whether a cell contains a static obstacle."""
        return position in self.obstacles

    def is_walkable(self, position: Position) -> bool:
        """Return whether a cell is inside the grid and not blocked."""
        return self.in_bounds(position) and position not in self.obstacles

    def add_obstacle(self, position: Position) -> None:
        """Add one static obstacle, rejecting start, goal, and out-of-grid cells."""
        self._require_in_bounds(position, "obstacle")
        if position in (self.start, self.goal):
            raise ValueError("Cannot place an obstacle on the start or goal")
        self.obstacles.add(position)

    def remove_obstacle(self, position: Position) -> None:
        """Remove an obstacle. Raises KeyError if that cell is not blocked."""
        self.obstacles.remove(position)

    def clear_obstacles(self) -> None:
        """Remove all obstacles from the warehouse."""
        self.obstacles.clear()

    def set_random_obstacles(self, count: int, *, seed: int | None = None) -> None:
        """Replace the current obstacles with a reproducible random layout."""
        self.obstacles = random_obstacles(
            self.rows,
            self.cols,
            count,
            reserved=(self.start, self.goal),
            seed=seed,
        )

    def get_neighbors(
        self,
        position: Position,
        visited: Iterable[Position] | None = None,
    ) -> list[Position]:
        """Return valid unblocked orthogonal neighbours in a fixed order.

        ``visited`` is optional. ACO can use it to stop an ant revisiting cells
        within its current route; A* can call this without a visited set.
        """
        if not self.is_walkable(position):
            raise ValueError(f"Cannot get neighbours of a blocked/outside cell: {position}")

        visited_cells = set(visited) if visited is not None else set()
        neighbours: list[Position] = []
        row, col = position
        for _name, row_delta, col_delta in DIRECTIONS:
            candidate = (row + row_delta, col + col_delta)
            if self.is_walkable(candidate) and candidate not in visited_cells:
                neighbours.append(candidate)
        return neighbours

    def validate_path(self, path: Sequence[Position]) -> tuple[bool, str]:
        """Validate endpoints, cell occupancy, and four-direction transitions."""
        if not path:
            return False, "Path is empty"
        if path[0] != self.start:
            return False, f"Path must start at {self.start}, not {path[0]}"
        if path[-1] != self.goal:
            return False, f"Path must end at {self.goal}, not {path[-1]}"

        for index, cell in enumerate(path):
            if not self.is_walkable(cell):
                return False, f"Path contains an outside or blocked cell at index {index}: {cell}"
            if index > 0 and not is_adjacent(path[index - 1], cell):
                return False, f"Non-adjacent move between {path[index - 1]} and {cell}"
        return True, "Path is valid"

    def render(self, path: Sequence[Position] | None = None) -> str:
        """Return an ASCII map: S=start, G=goal, #=obstacle, *=path, .=free."""
        path_cells = set(path or ())
        # Start and goal symbols take priority over path symbols.
        lines: list[str] = []
        for row in range(self.rows):
            symbols: list[str] = []
            for col in range(self.cols):
                cell = (row, col)
                if cell == self.start:
                    symbol = "S"
                elif cell == self.goal:
                    symbol = "G"
                elif cell in self.obstacles:
                    symbol = "#"
                elif cell in path_cells:
                    symbol = "*"
                else:
                    symbol = "."
                symbols.append(symbol)
            lines.append(" ".join(symbols))
        return "\n".join(lines)

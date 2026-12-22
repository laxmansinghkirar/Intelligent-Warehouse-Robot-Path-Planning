"""Pure geometry helpers used by the interactive visualizer."""

from __future__ import annotations

from environment.grid import Position


def pixel_to_cell(
    pixel_x: int,
    pixel_y: int,
    *,
    grid_left: int,
    grid_top: int,
    cell_size: int,
    rows: int,
    cols: int,
) -> Position | None:
    """Translate a screen pixel to a grid cell, or return None outside the grid."""
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")
    relative_x = pixel_x - grid_left
    relative_y = pixel_y - grid_top
    if relative_x < 0 or relative_y < 0:
        return None
    col = relative_x // cell_size
    row = relative_y // cell_size
    if row >= rows or col >= cols:
        return None
    return int(row), int(col)

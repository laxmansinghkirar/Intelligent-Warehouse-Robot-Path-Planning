"""Tests for the Pygame visualizer's dependency-free geometry helpers."""

import unittest

from visualizer.geometry import pixel_to_cell


class VisualizerGeometryTests(unittest.TestCase):
    def test_maps_pixel_to_cell(self):
        self.assertEqual(
            pixel_to_cell(
                145, 235,
                grid_left=100,
                grid_top=200,
                cell_size=30,
                rows=5,
                cols=6,
            ),
            (1, 1),
        )

    def test_returns_none_outside_grid(self):
        args = dict(grid_left=100, grid_top=200, cell_size=30, rows=5, cols=6)
        self.assertIsNone(pixel_to_cell(99, 200, **args))
        self.assertIsNone(pixel_to_cell(100, 199, **args))
        self.assertIsNone(pixel_to_cell(280, 200, **args))
        self.assertIsNone(pixel_to_cell(100, 350, **args))

    def test_rejects_non_positive_cell_size(self):
        with self.assertRaises(ValueError):
            pixel_to_cell(100, 200, grid_left=100, grid_top=200, cell_size=0, rows=5, cols=6)


if __name__ == "__main__":
    unittest.main()

import unittest

from environment import Warehouse, manhattan_distance


class WarehouseTests(unittest.TestCase):
    def setUp(self):
        self.warehouse = Warehouse(
            rows=4,
            cols=5,
            start=(0, 0),
            goal=(3, 4),
            obstacles={(1, 1), (2, 2)},
        )

    def test_neighbours_are_four_directional_and_valid(self):
        self.assertEqual(self.warehouse.get_neighbors((0, 0)), [(1, 0), (0, 1)])
        self.assertNotIn((1, 1), self.warehouse.get_neighbors((1, 0)))

    def test_visited_cells_are_excluded(self):
        self.assertEqual(
            self.warehouse.get_neighbors((0, 0), visited={(1, 0)}),
            [(0, 1)],
        )

    def test_cannot_block_start_or_goal(self):
        with self.assertRaises(ValueError):
            self.warehouse.add_obstacle(self.warehouse.start)
        with self.assertRaises(ValueError):
            self.warehouse.add_obstacle(self.warehouse.goal)

    def test_random_obstacles_are_reproducible_and_respect_endpoints(self):
        self.warehouse.set_random_obstacles(5, seed=17)
        first_layout = set(self.warehouse.obstacles)
        self.warehouse.set_random_obstacles(5, seed=17)
        self.assertEqual(self.warehouse.obstacles, first_layout)
        self.assertNotIn(self.warehouse.start, first_layout)
        self.assertNotIn(self.warehouse.goal, first_layout)

    def test_valid_path(self):
        path = [
            (0, 0), (0, 1), (0, 2), (0, 3), (0, 4),
            (1, 4), (2, 4), (3, 4),
        ]
        self.assertEqual(self.warehouse.validate_path(path), (True, "Path is valid"))

    def test_path_through_obstacle_is_invalid(self):
        path = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (3, 4)]
        valid, message = self.warehouse.validate_path(path)
        self.assertFalse(valid)
        self.assertIn("blocked", message)

    def test_manhattan_distance(self):
        self.assertEqual(manhattan_distance((0, 0), (3, 4)), 7)

    def test_start_and_goal_must_be_distinct(self):
        with self.assertRaises(ValueError):
            Warehouse(3, 3, (1, 1), (1, 1))


if __name__ == "__main__":
    unittest.main()

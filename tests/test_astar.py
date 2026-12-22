import heapq
import itertools
import unittest

from algorithms import astar_search, calculate_path_cost, count_turns
from environment import Warehouse


class AStarTests(unittest.TestCase):
    def test_finds_valid_path_on_open_grid(self):
        warehouse = Warehouse(4, 5, (0, 0), (3, 4))

        result = astar_search(warehouse)

        self.assertTrue(result.found)
        self.assertEqual(result.path[0], warehouse.start)
        self.assertEqual(result.path[-1], warehouse.goal)
        self.assertEqual(warehouse.validate_path(result.path), (True, "Path is valid"))
        self.assertEqual(result.steps, 7)
        self.assertEqual(result.turns, 1)
        self.assertEqual(result.cost, 8.0)

    def test_finds_route_around_static_obstacles(self):
        warehouse = Warehouse(
            5,
            6,
            (2, 0),
            (2, 5),
            obstacles={(1, 2), (2, 2), (3, 2), (1, 4), (2, 4), (3, 4)},
        )

        result = astar_search(warehouse, turn_penalty=1.5)

        self.assertTrue(result.found)
        self.assertEqual(warehouse.validate_path(result.path), (True, "Path is valid"))
        self.assertTrue(all(cell not in warehouse.obstacles for cell in result.path))
        self.assertAlmostEqual(
            result.cost,
            result.steps + 1.5 * result.turns,
        )

    def test_reports_no_path_when_start_is_enclosed(self):
        warehouse = Warehouse(
            3,
            3,
            (0, 0),
            (2, 2),
            obstacles={(0, 1), (1, 0)},
        )

        result = astar_search(warehouse)

        self.assertFalse(result.found)
        self.assertIsNone(result.path)
        self.assertIsNone(result.cost)

    def test_direction_is_part_of_search_state_for_turn_costs(self):
        # Compare A* with a small independent Dijkstra implementation using
        # the same state definition and objective.
        warehouse = Warehouse(
            5,
            5,
            (4, 0),
            (0, 4),
            obstacles={(3, 1), (2, 1), (1, 3), (2, 3), (3, 3)},
        )
        penalty = 2.5

        result = astar_search(warehouse, turn_penalty=penalty)
        oracle_cost = self._dijkstra_cost(warehouse, penalty)

        self.assertTrue(result.found)
        self.assertAlmostEqual(result.cost, oracle_cost)

    def test_path_metrics(self):
        path = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1)]
        self.assertEqual(count_turns(path), 2)
        self.assertEqual(calculate_path_cost(path, 2), 9.0)

    def test_rejects_negative_turn_penalty(self):
        warehouse = Warehouse(2, 2, (0, 0), (1, 1))
        with self.assertRaises(ValueError):
            astar_search(warehouse, turn_penalty=-1)

    @staticmethod
    def _dijkstra_cost(warehouse, turn_penalty):
        start_state = (warehouse.start, None)
        queue = [(0.0, 0, start_state)]
        best = {start_state: 0.0}
        order = itertools.count(1)

        while queue:
            cost, _, state = heapq.heappop(queue)
            if cost != best.get(state):
                continue
            position, incoming = state
            if position == warehouse.goal:
                return cost
            for neighbour in warehouse.get_neighbors(position):
                direction = (neighbour[0] - position[0], neighbour[1] - position[1])
                turn = incoming is not None and incoming != direction
                next_cost = cost + 1 + (turn_penalty if turn else 0)
                next_state = (neighbour, direction)
                if next_cost < best.get(next_state, float("inf")):
                    best[next_state] = next_cost
                    heapq.heappush(queue, (next_cost, next(order), next_state))
        return None


if __name__ == "__main__":
    unittest.main()

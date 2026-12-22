"""Unit tests for the Ant Colony Optimization implementation."""

from __future__ import annotations

import unittest

from algorithms import ACOConfig, aco_search, astar_search
from algorithms.path_metrics import calculate_path_cost, count_turns
from environment import Warehouse


class ACOTests(unittest.TestCase):
    def setUp(self) -> None:
        self.warehouse = Warehouse(
            rows=6,
            cols=7,
            start=(0, 0),
            goal=(5, 6),
            obstacles={(1, 2), (2, 2), (3, 2), (4, 4)},
        )

    def test_finds_a_valid_path_around_obstacles(self) -> None:
        result = aco_search(
            self.warehouse,
            ACOConfig(ants=20, iterations=40),
            seed=17,
        )

        self.assertTrue(result.found)
        self.assertIsNotNone(result.path)
        valid, message = self.warehouse.validate_path(result.path or ())
        self.assertTrue(valid, message)
        self.assertEqual(result.steps, len(result.path or ()) - 1)
        self.assertEqual(result.turns, count_turns(result.path or ()))
        self.assertAlmostEqual(
            result.cost or 0.0,
            calculate_path_cost(result.path or (), turn_penalty=1.0),
        )

    def test_seed_makes_a_run_reproducible(self) -> None:
        config = ACOConfig(ants=12, iterations=20)
        first = aco_search(self.warehouse, config, seed=123)
        second = aco_search(self.warehouse, config, seed=123)

        self.assertEqual(first.path, second.path)
        self.assertEqual(first.cost, second.cost)
        self.assertEqual(first.best_cost_history, second.best_cost_history)
        self.assertEqual(first.iteration_successes, second.iteration_successes)

    def test_non_default_alpha_uses_stable_transition_weights(self) -> None:
        config = ACOConfig(ants=12, iterations=20, alpha=0.5, beta=2.0)
        first = aco_search(self.warehouse, config, seed=321)
        second = aco_search(self.warehouse, config, seed=321)

        self.assertEqual(first.path, second.path)
        self.assertEqual(first.cost, second.cost)
        self.assertEqual(first.best_cost_history, second.best_cost_history)
        self.assertEqual(first.iteration_successes, second.iteration_successes)
        self.assertTrue(first.found)
        self.assertEqual(self.warehouse.validate_path(first.path or ())[0], True)

    def test_zero_beta_keeps_transition_probabilities_valid(self) -> None:
        result = aco_search(
            self.warehouse,
            ACOConfig(ants=10, iterations=12, alpha=1.0, beta=0.0),
            seed=11,
        )

        self.assertTrue(result.found)
        self.assertTrue(0.0 <= result.success_rate <= 1.0)
        self.assertTrue(self.warehouse.validate_path(result.path or ())[0])

    def test_reports_no_route_for_a_disconnected_warehouse(self) -> None:
        blocked = Warehouse(
            rows=5,
            cols=5,
            start=(2, 0),
            goal=(2, 4),
            obstacles={(row, 2) for row in range(5)},
        )
        result = aco_search(
            blocked,
            ACOConfig(ants=10, iterations=10),
            seed=5,
        )

        self.assertFalse(result.found)
        self.assertIsNone(result.path)
        self.assertIsNone(result.cost)
        self.assertEqual(result.successful_ants, 0)
        self.assertEqual(result.success_rate, 0.0)

    def test_result_reports_search_statistics(self) -> None:
        config = ACOConfig(ants=8, iterations=6)
        result = aco_search(self.warehouse, config, seed=4)

        self.assertEqual(result.iterations_completed, 6)
        self.assertEqual(result.ants_per_iteration, 8)
        self.assertEqual(len(result.best_cost_history), 6)
        self.assertEqual(len(result.iteration_successes), 6)
        self.assertGreaterEqual(result.success_rate, 0.0)
        self.assertLessEqual(result.success_rate, 1.0)
        self.assertGreaterEqual(result.elapsed_seconds, 0.0)

    def test_result_exposes_final_pheromone_levels_for_visualization(self) -> None:
        result = aco_search(
            self.warehouse,
            ACOConfig(ants=10, iterations=8),
            seed=22,
        )

        self.assertTrue(result.pheromone_levels)
        for first, second, value in result.pheromone_levels:
            self.assertIn(second, self.warehouse.get_neighbors(first))
            self.assertGreater(value, 0.0)

    def test_aco_cost_is_not_better_than_optimal_astar_cost(self) -> None:
        config = ACOConfig(ants=40, iterations=80)
        aco_result = aco_search(self.warehouse, config, seed=91)
        astar_result = astar_search(self.warehouse, turn_penalty=config.turn_penalty)

        self.assertTrue(aco_result.found)
        self.assertTrue(astar_result.found)
        self.assertGreaterEqual(aco_result.cost or 0.0, astar_result.cost or 0.0)

    def test_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            aco_search(self.warehouse, ACOConfig(ants=0))
        with self.assertRaises(ValueError):
            aco_search(self.warehouse, ACOConfig(alpha=-1))
        with self.assertRaises(ValueError):
            aco_search(self.warehouse, ACOConfig(evaporation_rate=1))
        with self.assertRaises(ValueError):
            aco_search(self.warehouse, ACOConfig(initial_pheromone=0))


if __name__ == "__main__":
    unittest.main()

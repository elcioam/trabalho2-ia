"""Verificações da adaptação binária e do laço do PSO."""

import unittest
from pathlib import Path

import numpy as np

from src.optimization import problem
from src.optimization.swarm import PSOConfig, run_pso, sample_position, update_velocity

ROOT = Path(__file__).resolve().parents[1]


class SwarmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = problem.load_fixture(ROOT / "tests" / "fixtures" / "prova_pequena.json")

    def test_velocity_is_limited(self):
        rng = np.random.default_rng(0)
        x, best = np.zeros(8), np.ones(8)
        v = update_velocity(np.full(8, 100.0), x, best, best, PSOConfig(), rng)
        self.assertTrue(np.all(np.abs(v) <= 4.0))

    def test_position_is_binary_and_follows_velocity(self):
        rng = np.random.default_rng(1)
        high = np.array([sample_position(np.full(8, 4.0), rng) for _ in range(200)])
        low = np.array([sample_position(np.full(8, -4.0), rng) for _ in range(200)])
        self.assertTrue(set(np.unique(high)) <= {0, 1})
        self.assertGreater(high.mean(), 0.95)
        self.assertLess(low.mean(), 0.05)

    def test_budget_and_reproducibility(self):
        a = run_pso(self.small, seed=5, max_evaluations=93)
        b = run_pso(self.small, seed=5, max_evaluations=93)
        self.assertEqual(a.count, 93)
        self.assertEqual(a.history, b.history)

    def test_finds_known_optimum(self):
        result = run_pso(self.small, seed=11, max_evaluations=500)
        self.assertIsNotNone(result.best_feasible)
        self.assertAlmostEqual(result.best_feasible.objective, 0.0)


if __name__ == "__main__":
    unittest.main()

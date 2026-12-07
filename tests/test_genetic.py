"""Verificações dos operadores e do laço do AG."""

import unittest
from pathlib import Path

import numpy as np

from src.optimization import problem
from src.optimization.genetic import GAConfig, make_child, run_ga, swap_mutation, uniform_crossover

ROOT = Path(__file__).resolve().parents[1]


class GeneticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = problem.load_fixture(ROOT / "tests" / "fixtures" / "prova_pequena.json")

    def test_crossover_mixes_parents(self):
        a = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        b = 1 - a
        child = uniform_crossover(a, b, np.random.default_rng(0))
        self.assertTrue(np.all((child == a) | (child == b)))
        self.assertFalse(np.array_equal(child, a) or np.array_equal(child, b))

    def test_mutation_swaps_one_question(self):
        mask = problem.mask_from_ids(["A1", "A2", "B1", "B2"], self.small)
        child = swap_mutation(mask, np.random.default_rng(1))
        self.assertEqual(child.sum(), mask.sum())
        self.assertEqual(int(np.abs(child - mask).sum()), 2)

    def test_child_never_repeats_identical_parents(self):
        parent = problem.mask_from_ids(["A1", "A2", "B1", "B2"], self.small)
        rng = np.random.default_rng(4)
        for _ in range(200):
            child = make_child(parent, parent.copy(), self.small, GAConfig(), rng)
            self.assertEqual(child.sum(), 4)
            self.assertFalse(np.array_equal(child, parent))

    def test_budget_and_reproducibility(self):
        a = run_ga(self.small, seed=5, max_evaluations=137)
        b = run_ga(self.small, seed=5, max_evaluations=137)
        self.assertEqual(a.count, 137)  # termina no meio de uma geração
        self.assertEqual(a.history, b.history)

    def test_finds_known_optimum(self):
        result = run_ga(self.small, seed=11, max_evaluations=500)
        self.assertIsNotNone(result.best_feasible)
        self.assertAlmostEqual(result.best_feasible.objective, 0.0)


if __name__ == "__main__":
    unittest.main()

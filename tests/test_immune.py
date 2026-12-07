"""Verificações do CLONALG no caso controlado."""

import unittest
from pathlib import Path

import numpy as np

from src.optimization import problem
from src.optimization.immune import (
    affinity,
    clone,
    hypermutate,
    mutation_intensity,
    run_clonalg,
    select_best,
)

ROOT = Path(__file__).resolve().parents[1]


class ClonalSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = problem.load_fixture(ROOT / "tests" / "fixtures" / "prova_pequena.json")
        ids = {
            "optimum": ["A2", "A3", "B2", "B3"],
            "feasible": ["A1", "A2", "B1", "B2"],
            "infeasible": ["A3", "A4", "B3", "B4"],
        }
        cls.masks = [problem.mask_from_ids(v, cls.small) for v in ids.values()]
        cls.scores = [problem.evaluate(m, cls.small) for m in cls.masks]

    def test_affinity_decreases_with_cost(self):
        optimum, feasible, infeasible = (affinity(s) for s in self.scores)
        self.assertEqual(optimum, 1.0)
        self.assertGreater(optimum, feasible)
        self.assertGreater(feasible, infeasible)

    def test_selection_puts_feasible_first(self):
        order = select_best(list(reversed(self.scores)), 3)
        self.assertEqual(order, [2, 1, 0])

    def test_clones_are_independent_copies(self):
        clones, parent_aff = clone(self.masks, self.scores, [0, 1], copies=5)
        self.assertEqual(len(clones), 10)
        self.assertEqual(parent_aff[:5], [1.0] * 5)
        clones[0][0] = 1 - clones[0][0]
        self.assertFalse((clones[0] == self.masks[0]).all())
        self.assertTrue((clones[1] == self.masks[0]).all())


class HypermutationAndLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = problem.load_fixture(ROOT / "tests" / "fixtures" / "prova_pequena.json")

    def test_lower_affinity_means_more_swaps(self):
        self.assertEqual(mutation_intensity(1.0, 15), 1)
        self.assertEqual(mutation_intensity(0.0, 15), 5)
        self.assertGreater(mutation_intensity(0.2, 15), mutation_intensity(0.9, 15))

    def test_intensity_varies_even_with_close_affinities(self):
        # Provas viáveis com J parecidos: a intensidade depende da posição no ranking.
        masks = [problem.mask_from_ids(["A2", "A3", "B2", "B3"], self.small)] * 10
        scores = [problem.evaluate(m, self.small) for m in masks]
        _, norm = clone(masks, scores, list(range(10)), copies=1)
        swaps = [mutation_intensity(a, 15) for a in norm]
        self.assertEqual(swaps[0], 1)
        self.assertEqual(swaps[-1], 5)
        self.assertEqual(swaps, sorted(swaps))

    def test_hypermutation_keeps_structure_and_metadata(self):
        before = self.small.difficulty.copy()
        mask = problem.mask_from_ids(["A1", "A2", "B1", "B2"], self.small)
        child = hypermutate(mask, 2, self.small, np.random.default_rng(3))
        self.assertEqual(child.sum(), 4)
        self.assertFalse((child == mask).all())
        np.testing.assert_array_equal(before, self.small.difficulty)
        self.assertEqual(self.small.target, 3.0)

    def test_budget_and_reproducibility(self):
        a = run_clonalg(self.small, seed=5, max_evaluations=111)
        b = run_clonalg(self.small, seed=5, max_evaluations=111)
        self.assertEqual(a.count, 111)
        self.assertEqual(a.history, b.history)

    def test_finds_known_optimum(self):
        result = run_clonalg(self.small, seed=11, max_evaluations=500)
        self.assertAlmostEqual(result.best_feasible.objective, 0.0)


if __name__ == "__main__":
    unittest.main()

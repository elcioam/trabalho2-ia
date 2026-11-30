"""Verificações do CLONALG no caso controlado."""

import unittest
from pathlib import Path

from src.optimization import problem
from src.optimization.immune import affinity, clone, select_best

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


if __name__ == "__main__":
    unittest.main()

"""Verificações do executor de experimentos."""

import unittest
from pathlib import Path

from src.optimization import problem
from src.optimization.experiment import (
    ALGORITHMS,
    FINAL_SEEDS,
    PILOT_SEEDS,
    derived_seed,
    run_random,
)

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTest(unittest.TestCase):
    def test_random_search_uses_exact_budget(self):
        small = problem.load_fixture(ROOT / "tests" / "fixtures" / "prova_pequena.json")
        result = run_random(small, seed=3, max_evaluations=57)
        self.assertEqual(result.count, 57)
        self.assertIsNotNone(result.best_feasible)

    def test_each_combination_has_its_own_stream(self):
        names = ["I01-curto", "I02-medio", "I03-extenso"]
        seeds = [derived_seed(s, a, n) for s in FINAL_SEEDS + PILOT_SEEDS for a in ALGORITHMS for n in names]
        self.assertEqual(len(set(seeds)), len(seeds))


if __name__ == "__main__":
    unittest.main()

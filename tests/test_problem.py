"""Verificações do avaliador da Parte 2 no caso controlado e no banco real."""

import itertools
import unittest
from pathlib import Path

import numpy as np

from src.optimization import problem

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "prova_pequena.json"


def independent_objective(ids, rows, target):
    """Cálculo direto, sem numpy, para conferir o avaliador principal."""
    chosen = [rows[i] for i in ids]
    mean = sum(r["dificuldade"] for r in chosen) / len(chosen)
    share_a = sum(r["topico"] == "A" for r in chosen) / len(chosen)
    topic_error = 0.5 * (abs(share_a - 0.5) + abs((1 - share_a) - 0.5))
    return 0.7 * abs(mean - target) / 4 + 0.3 * topic_error


class SmallCaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.instance = problem.load_fixture(FIXTURE)

    def run_ids(self, ids):
        return problem.evaluate(problem.mask_from_ids(ids, self.instance), self.instance)

    def test_target_from_extension(self):
        self.assertEqual(self.instance.target, 3.0)
        self.assertEqual(problem.target_difficulty(3, 0.0), 4.0)
        self.assertEqual(problem.target_difficulty(3, 1.0), 2.0)

    def test_known_optimum(self):
        result = self.run_ids(["A2", "A3", "B2", "B3"])
        self.assertTrue(result.feasible)
        self.assertAlmostEqual(result.objective, 0.0)
        self.assertEqual(result.total_minutes, 10)

    def test_time_exceeded(self):
        result = self.run_ids(["A3", "A4", "B3", "B4"])
        self.assertFalse(result.feasible)
        self.assertAlmostEqual(result.objective, 0.2625)
        self.assertAlmostEqual(result.v_time, 0.4)
        self.assertAlmostEqual(result.cost, 4.2625)

    def test_missing_topic(self):
        result = self.run_ids(["A1", "A2", "A3", "A4"])
        self.assertFalse(result.feasible)
        self.assertAlmostEqual(result.v_coverage, 0.5)

    def test_empty_mask(self):
        result = problem.evaluate(np.zeros(8, dtype=int), self.instance)
        self.assertFalse(result.feasible)
        self.assertIsNone(result.mean_difficulty)
        self.assertEqual(result.objective, 1.0)
        self.assertEqual(result.v_size, 1.0)

    def test_wrong_size(self):
        for ids in (["A2", "B2", "B3"], ["A1", "A2", "B1", "B2", "B3"]):
            result = self.run_ids(ids)
            self.assertFalse(result.feasible)
            self.assertAlmostEqual(result.v_size, 0.25)

    def test_interface_errors(self):
        with self.assertRaises(ValueError):
            problem.evaluate(np.ones(7, dtype=int), self.instance)
        with self.assertRaises(ValueError):
            problem.evaluate(np.full(8, 2), self.instance)
        with self.assertRaises(ValueError):
            problem.mask_from_ids(["A1", "Z9"], self.instance)

    def test_comparator_prefers_feasible(self):
        feasible_bad = self.run_ids(["A1", "A2", "B1", "B2"])
        infeasible = self.run_ids(["A3", "A4", "B3", "B4"])
        self.assertTrue(feasible_bad.feasible)
        self.assertTrue(problem.is_better(feasible_bad, infeasible))
        self.assertFalse(problem.is_better(infeasible, feasible_bad))

    def test_enumeration_of_all_size_four_subsets(self):
        import json

        rows = json.loads(FIXTURE.read_text(encoding="utf-8"))["questoes"]
        best = None
        for combo in itertools.combinations(range(8), 4):
            mask = np.zeros(8, dtype=int)
            mask[list(combo)] = 1
            result = problem.evaluate(mask, self.instance)
            self.assertAlmostEqual(result.objective, independent_objective(combo, rows, 3.0))
            minutes = sum(rows[i]["minutos"] for i in combo)
            topics = {rows[i]["topico"] for i in combo}
            self.assertEqual(result.feasible, minutes <= 10 and topics == {"A", "B"})
            if result.feasible and (best is None or result.objective < best):
                best = result.objective
        self.assertAlmostEqual(best, 0.0)

    def test_evaluate_does_not_change_instance(self):
        before = self.instance.difficulty.copy()
        self.run_ids(["A2", "A3", "B2", "B3"])
        np.testing.assert_array_equal(before, self.instance.difficulty)
        self.assertEqual(self.instance.target, 3.0)


if __name__ == "__main__":
    unittest.main()

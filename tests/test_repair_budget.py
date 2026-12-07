"""Verificações do reparo estrutural e do contador de orçamento."""

import unittest
from pathlib import Path

import numpy as np

from src.optimization import problem
from src.optimization.evaluation import BudgetExhausted, Evaluator
from src.optimization.repair import random_mask, repair

ROOT = Path(__file__).resolve().parents[1]


def load_real():
    return problem.load_instances(
        ROOT / "configs" / "optimization_instances.json",
        ROOT / "data" / "optimization" / "questions.csv",
    )


class RepairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = problem.load_fixture(ROOT / "tests" / "fixtures" / "prova_pequena.json")
        cls.real = load_real()

    def assert_structure(self, mask, inst):
        counts = np.bincount(inst.topics[mask.astype(bool)], minlength=len(inst.topic_names))
        self.assertEqual(mask.sum(), inst.size)
        self.assertTrue(np.all(counts >= inst.min_coverage))

    def test_random_masks_from_many_states(self):
        rng = np.random.default_rng(0)
        for inst in self.real.values():
            for _ in range(200):
                start = (rng.random(inst.n_questions) < rng.random()).astype(int)
                fixed, report = repair(start, inst, rng)
                self.assertTrue(report.success)
                self.assert_structure(fixed, inst)

    def test_missing_topic_is_covered(self):
        mask = problem.mask_from_ids(["A1", "A2", "A3", "A4"], self.small)
        fixed, report = repair(mask, self.small, np.random.default_rng(1))
        self.assertEqual(report.missing_before, 1)
        self.assert_structure(fixed, self.small)

    def test_valid_mask_is_unchanged(self):
        mask = problem.mask_from_ids(["A2", "A3", "B2", "B3"], self.small)
        fixed, report = repair(mask, self.small, np.random.default_rng(2))
        np.testing.assert_array_equal(fixed, mask)
        self.assertEqual(report.added + report.removed, 0)

    def test_time_is_not_repaired(self):
        mask = problem.mask_from_ids(["A3", "A4", "B3", "B4"], self.small)
        fixed, _ = repair(mask, self.small, np.random.default_rng(3))
        self.assertFalse(problem.evaluate(fixed, self.small).feasible)

    def test_reproducible_and_not_first_rows(self):
        inst = self.real["I01-curto"]
        a = random_mask(inst, np.random.default_rng(7))
        b = random_mask(inst, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)
        firsts = {tuple(np.flatnonzero(random_mask(inst, np.random.default_rng(s)))) for s in range(20)}
        self.assertGreater(len(firsts), 1)
        self.assertNotIn(tuple(range(inst.size)), firsts)


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.small = problem.load_fixture(ROOT / "tests" / "fixtures" / "prova_pequena.json")

    def test_budget_is_never_exceeded(self):
        ev = Evaluator(self.small, 3)
        mask = problem.mask_from_ids(["A1", "A2", "B1", "B2"], self.small)
        for _ in range(3):
            ev(mask)
        with self.assertRaises(BudgetExhausted):
            ev(mask)
        self.assertEqual(ev.count, 3)

    def test_no_fake_zero_before_first_feasible(self):
        ev = Evaluator(self.small, 10)
        ev(problem.mask_from_ids(["A3", "A4", "B3", "B4"], self.small))  # inviável
        ev(problem.mask_from_ids(["A1", "A2", "B1", "B2"], self.small))  # viável
        ev(problem.mask_from_ids(["A2", "A3", "B2", "B3"], self.small))  # ótimo
        self.assertEqual(ev.first_feasible_at, 2)
        self.assertEqual(ev.curve([1, 2, 3]), [None, ev.history[0][1], 0.0])
        self.assertEqual(ev.best_feasible.objective, 0.0)
        self.assertEqual(ev.feasible_count, 2)


class BankTest(unittest.TestCase):
    def test_i01_optimum_bound(self):
        """Com K = 10 e T = 40, a maior soma de dificuldades é 38 (média 3,8), logo J >= 0,065."""
        questions = problem.load_bank(ROOT / "data" / "optimization" / "questions.csv")
        # best[k][m]: maior soma de dificuldades com k questões e m minutos (mochila exata).
        best = [[-1] * 41 for _ in range(11)]
        best[0][0] = 0
        for q in questions:
            t, d = int(q["minutes"]), q["difficulty"]
            for k in range(10, 0, -1):
                for m in range(40, t - 1, -1):
                    if best[k - 1][m - t] >= 0:
                        best[k][m] = max(best[k][m], best[k - 1][m - t] + d)
        self.assertEqual(max(best[10]), 38)
        self.assertAlmostEqual(0.7 * (4 - 3.8) / 4 + 0.3 * 0.1, 0.065)

    def test_instances_load(self):
        instances = problem.load_instances(
            ROOT / "configs" / "optimization_instances.json",
            ROOT / "data" / "optimization" / "questions.csv",
        )
        self.assertEqual([i.target for i in instances.values()], [4.0, 3.0, 2.0])
        for inst in instances.values():
            self.assertEqual(inst.n_questions, 80)
            self.assertEqual(np.bincount(inst.topics).tolist(), [20, 20, 20, 20])

    def test_invalid_configuration(self):
        questions = problem.load_bank(ROOT / "data" / "optimization" / "questions.csv")
        props = {"variaveis": 0.5, "controle": 0.5, "funcoes": 0.5, "colecoes": 0.5}
        cover = dict.fromkeys(props, 1)
        with self.assertRaises(ValueError):
            problem.build_instance("x", questions, 10, 40, 3, 0, props, cover)
        with self.assertRaises(ValueError):
            problem.build_instance("x", questions, 3, 40, 3, 0, dict.fromkeys(props, 0.25), cover)


if __name__ == "__main__":
    unittest.main()

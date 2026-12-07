"""Confere os testes de significância em casos calculados à mão."""

import unittest

import numpy as np

from src.significance import mann_whitney_exact_less, mcnemar_exact


class SignificanceTest(unittest.TestCase):
    def test_mcnemar_counts_only_discordant_pairs(self):
        a = np.array([True, True, True, False, True])
        b = np.array([True, False, False, False, True])
        only_a, only_b, p = mcnemar_exact(a, b)
        self.assertEqual((only_a, only_b), (2, 0))
        self.assertAlmostEqual(p, 0.5)  # 2 discordâncias, todas para A: p = 2 * (1/2)^2

    def test_mann_whitney_exact_for_full_separation(self):
        # 3 contra 3, com x todo menor: só 1 das C(6,3) = 20 divisões é tão extrema.
        p = mann_whitney_exact_less(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        self.assertAlmostEqual(p, 1 / 20)

    def test_mann_whitney_identical_samples(self):
        self.assertAlmostEqual(mann_whitney_exact_less(np.zeros(3), np.zeros(3)), 1.0)


if __name__ == "__main__":
    unittest.main()

"""Verifica as regras próprias de seleção e o tamanho das grades."""

import unittest

import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.supervised.train_models import model_families, select_best


def table(rows):
    return pd.DataFrame(rows, columns=["config_order", "mean_f1_macro", "std_f1_macro"])


class SelectionTest(unittest.TestCase):
    def test_highest_mean_wins(self):
        best = select_best(table([(0, 0.90, 0.01), (1, 0.92, 0.05)]))
        self.assertEqual(best["config_order"], 1)

    def test_tie_goes_to_smaller_std(self):
        best = select_best(table([(0, 0.92, 0.03), (1, 0.9200004, 0.01)]))
        self.assertEqual(best["config_order"], 1)

    def test_full_tie_goes_to_first_config(self):
        best = select_best(table([(0, 0.92, 0.02), (1, 0.92, 0.02)]))
        self.assertEqual(best["config_order"], 0)

    def test_difference_above_tolerance_is_not_tie(self):
        best = select_best(table([(0, 0.920002, 0.05), (1, 0.92, 0.01)]))
        self.assertEqual(best["config_order"], 0)


class GridTest(unittest.TestCase):
    def test_grid_sizes_follow_plan(self):
        expected = {"tree": 12, "knn": 6, "svm": 9, "random_forest": 8, "adaboost": 6}
        families = model_families()
        for name, size in expected.items():
            self.assertEqual(len(ParameterGrid(families[name]["grid"])), size)


if __name__ == "__main__":
    unittest.main()

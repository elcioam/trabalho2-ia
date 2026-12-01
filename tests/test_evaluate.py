"""Confere as métricas e a ordem da matriz de confusão em um caso feito à mão."""

import unittest

from src.supervised.evaluate import classification_metrics


class MetricsTest(unittest.TestCase):
    def test_hand_computed_case(self):
        # Reais: 3 Cammeo e 2 Osmancik. Um Cammeo foi previsto como Osmancik.
        real = ["Cammeo", "Cammeo", "Cammeo", "Osmancik", "Osmancik"]
        pred = ["Cammeo", "Cammeo", "Osmancik", "Osmancik", "Osmancik"]
        metrics, matrix = classification_metrics(real, pred)
        # Linhas = classe real, colunas = prevista, ordem (Cammeo, Osmancik).
        self.assertEqual(matrix.tolist(), [[2, 1], [0, 2]])
        self.assertAlmostEqual(metrics["accuracy"], 4 / 5)
        # Precisão: Cammeo 2/2, Osmancik 2/3. Revocação: Cammeo 2/3, Osmancik 2/2.
        self.assertAlmostEqual(metrics["precision_macro"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(metrics["recall_macro"], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(metrics["f1_macro"], (0.8 + 0.8) / 2)


if __name__ == "__main__":
    unittest.main()

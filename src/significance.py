"""Testes de significância sobre resultados já salvos (não reexecuta modelos).

Parte 1: teste exato de McNemar entre pares de classificadores, usando as
predições do teste reservado. Parte 2: teste de Mann-Whitney unilateral entre
pares de métodos, com o valor-p exato condicional (enumeração de todas as
divisões das 20 execuções, com postos médios para os empates) e, para
comparação, a aproximação normal do SciPy.
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, rankdata

TABLES = Path("results/tables")
MODELS = ["tree", "knn", "svm", "random_forest", "adaboost"]


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int, float]:
    """Discordâncias (só A acerta, só B acerta) e valor-p bilateral exato."""
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return only_a, only_b, p


def mann_whitney_exact_less(x: np.ndarray, y: np.ndarray) -> float:
    """P(soma dos postos de x <= observada) sob todas as divisões possíveis."""
    pooled = np.concatenate([x, y])
    ranks = rankdata(pooled)
    observed = ranks[: len(x)].sum()
    sums = np.array([ranks[list(c)].sum() for c in itertools.combinations(range(len(pooled)), len(x))])
    return float(np.mean(sums <= observed + 1e-9))


def classifier_tests(predictions: pd.DataFrame) -> pd.DataFrame:
    correct = {m: (predictions[m] == predictions["true"]).to_numpy() for m in MODELS}
    rows = []
    for a, b in itertools.combinations(MODELS, 2):
        only_a, only_b, p = mcnemar_exact(correct[a], correct[b])
        rows.append({"model_a": a, "model_b": b, "only_a_correct": only_a, "only_b_correct": only_b, "p_value": p})
    return pd.DataFrame(rows)


def optimizer_tests(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [("AG", "CLONALG"), ("AG", "PSO"), ("CLONALG", "PSO"),
             ("AG", "Aleatoria"), ("CLONALG", "Aleatoria"), ("PSO", "Aleatoria")]
    for instance in sorted(runs["instance"].unique()):
        data = runs[runs["instance"] == instance]
        for a, b in pairs:
            x = data.loc[data["algorithm"] == a, "best_J"].to_numpy()
            y = data.loc[data["algorithm"] == b, "best_J"].to_numpy()
            rows.append({
                "instance": instance, "method_a": a, "method_b": b,
                "hypothesis": f"J({a}) < J({b})",
                "p_exact": mann_whitney_exact_less(x, y),
                "p_normal_approx": mannwhitneyu(x, y, alternative="less").pvalue,
            })
    return pd.DataFrame(rows)


def main() -> None:
    p1 = classifier_tests(pd.read_csv(TABLES / "p1_test_predictions.csv"))
    p1.to_csv(TABLES / "p1_mcnemar.csv", index=False)
    p2 = optimizer_tests(pd.read_csv("results/runs/final/runs.csv"))
    p2.to_csv(TABLES / "p2_mann_whitney.csv", index=False)
    pd.set_option("display.width", 160)
    print(p1.round(4).to_string(index=False))
    print(p2.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

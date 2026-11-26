"""Orçamento de avaliações, melhor solução e histórico de convergência.

Todos os métodos avaliam candidatos por aqui, então inicialização,
descendentes, novas posições, clones e renovação entram na mesma contagem.
Não há cache: candidatos repetidos também consomem orçamento.
"""

from __future__ import annotations

import numpy as np

from .problem import Evaluation, Instance, evaluate, is_better


class BudgetExhausted(Exception):
    """Sinaliza que o limite de avaliações foi atingido."""


class Evaluator:
    def __init__(self, instance: Instance, max_evaluations: int):
        if max_evaluations <= 0:
            raise ValueError("O orçamento deve ser positivo.")
        self.instance = instance
        self.max_evaluations = int(max_evaluations)
        self.count = 0
        self.feasible_count = 0
        self.best_mask: np.ndarray | None = None
        self.best: Evaluation | None = None  # melhor pelo comparador comum
        self.best_feasible_mask: np.ndarray | None = None
        self.best_feasible: Evaluation | None = None
        self.first_feasible_at: int | None = None
        # Pares (avaliação, melhor J viável); só existe após o primeiro viável,
        # para não registrar um falso custo zero antes dele.
        self.history: list[tuple[int, float]] = []

    @property
    def remaining(self) -> int:
        return self.max_evaluations - self.count

    def __call__(self, mask: np.ndarray) -> Evaluation:
        if self.remaining <= 0:
            raise BudgetExhausted
        result = evaluate(mask, self.instance)
        self.count += 1

        if self.best is None or is_better(result, self.best):
            self.best, self.best_mask = result, np.array(mask, dtype=int)
        if result.feasible:
            self.feasible_count += 1
            if self.first_feasible_at is None:
                self.first_feasible_at = self.count
            if self.best_feasible is None or result.objective < self.best_feasible.objective:
                self.best_feasible = result
                self.best_feasible_mask = np.array(mask, dtype=int)
                self.history.append((self.count, result.objective))
        return result

    def curve(self, checkpoints: list[int]) -> list[float | None]:
        """Melhor J viável conhecido em cada ponto; None antes do primeiro viável."""
        values, k, current = [], 0, None
        for point in checkpoints:
            while k < len(self.history) and self.history[k][0] <= point:
                current = self.history[k][1]
                k += 1
            values.append(current)
        return values

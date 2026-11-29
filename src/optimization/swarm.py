"""PSO binário próprio (Kennedy e Eberhart, 1997) adaptado à montagem de prova.

Cada partícula tem posição binária (máscara), velocidade real por questão e
memória da melhor posição. A sigmoide da velocidade dá a probabilidade de
cada bit valer 1. A nova posição passa pelo reparo comum, e a posição
memorizada é sempre a máscara efetivamente avaliada.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evaluation import BudgetExhausted, Evaluator
from .problem import Evaluation, Instance, is_better
from .repair import random_mask, repair


@dataclass(frozen=True)
class PSOConfig:
    particles: int = 40
    inertia: float = 0.7
    c1: float = 1.5
    c2: float = 1.5
    v_max: float = 4.0  # controle do algoritmo, não é a penalidade de tempo da prova
    v_init: float = 1.0


def update_velocity(v, x, pbest, gbest, config: PSOConfig, rng: np.random.Generator):
    """v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x), limitada a [-v_max, v_max]."""
    r1, r2 = rng.random(x.size), rng.random(x.size)
    v = config.inertia * v + config.c1 * r1 * (pbest - x) + config.c2 * r2 * (gbest - x)
    return np.clip(v, -config.v_max, config.v_max)


def sample_position(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sorteio independente de cada bit com probabilidade sigmoide(v)."""
    probability = 1.0 / (1.0 + np.exp(-v))
    return (rng.random(v.size) < probability).astype(int)


def run_pso(
    instance: Instance, seed: int, max_evaluations: int, config: PSOConfig = PSOConfig()
) -> Evaluator:
    rng = np.random.default_rng(seed)
    evaluator = Evaluator(instance, max_evaluations)
    n = instance.n_questions
    positions, velocities = [], []
    pbest: list[np.ndarray] = []
    pbest_scores: list[Evaluation] = []
    gbest: np.ndarray | None = None
    gbest_score: Evaluation | None = None
    try:
        for _ in range(config.particles):
            x = random_mask(instance, rng)
            score = evaluator(x)
            positions.append(x)
            velocities.append(rng.uniform(-config.v_init, config.v_init, n))
            pbest.append(x.copy())
            pbest_scores.append(score)
            if gbest_score is None or is_better(score, gbest_score):
                gbest, gbest_score = x.copy(), score

        while True:
            for p in range(config.particles):
                velocities[p] = update_velocity(
                    velocities[p], positions[p], pbest[p], gbest, config, rng
                )
                x = repair(sample_position(velocities[p], rng), instance, rng)[0]
                score = evaluator(x)
                positions[p] = x
                if is_better(score, pbest_scores[p]):
                    pbest[p], pbest_scores[p] = x.copy(), score
                if is_better(score, gbest_score):
                    gbest, gbest_score = x.copy(), score
    except BudgetExhausted:
        pass
    return evaluator

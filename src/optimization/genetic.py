"""Algoritmo Genético próprio para a montagem de prova.

Indivíduo: máscara binária de questões. Inicialização por amostragem do banco
inteiro, seleção por torneio, cruzamento uniforme, mutação por troca,
reparo comum, elitismo e substituição geracional. Para pelo orçamento.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evaluation import BudgetExhausted, Evaluator
from .problem import Evaluation, Instance, sort_key
from .repair import random_mask, repair


@dataclass(frozen=True)
class GAConfig:
    population: int = 40
    tournament: int = 3
    crossover_rate: float = 0.8
    mutation_rate: float = 0.2
    elites: int = 2


def tournament(scores: list[Evaluation], size: int, rng: np.random.Generator) -> int:
    """Sorteia `size` indivíduos e devolve o índice do melhor pelo comparador comum."""
    contenders = rng.choice(len(scores), size=size, replace=False)
    return int(min(contenders, key=lambda i: sort_key(scores[i])))


def uniform_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cada questão vem de um dos pais por sorteio; o reparo ajusta a quantidade depois."""
    take_a = rng.random(a.size) < 0.5
    return np.where(take_a, a, b).astype(int)


def swap_mutation(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Troca uma questão selecionada por uma não selecionada, de qualquer tópico."""
    child = mask.copy()
    selected, free = np.flatnonzero(child == 1), np.flatnonzero(child == 0)
    if selected.size and free.size:
        child[rng.choice(selected)] = 0
        child[rng.choice(free)] = 1
    return child


def make_child(p1, p2, instance: Instance, config: GAConfig, rng: np.random.Generator) -> np.ndarray:
    """Cruzamento, mutação e reparo de um descendente.

    Um filho idêntico a um dos pais repetiria uma avaliação já feita. Nesse
    caso ele recebe uma troca de questão, o que preserva a diversidade.
    """
    child = uniform_crossover(p1, p2, rng) if rng.random() < config.crossover_rate else p1.copy()
    if rng.random() < config.mutation_rate:
        child = swap_mutation(child, rng)
    child = repair(child, instance, rng)[0]
    if np.array_equal(child, p1) or np.array_equal(child, p2):
        child = repair(swap_mutation(child, rng), instance, rng)[0]
    return child


def run_ga(
    instance: Instance, seed: int, max_evaluations: int, config: GAConfig = GAConfig()
) -> Evaluator:
    rng = np.random.default_rng(seed)
    evaluator = Evaluator(instance, max_evaluations)
    population: list[np.ndarray] = []
    scores: list[Evaluation] = []
    try:
        for _ in range(config.population):
            mask = random_mask(instance, rng)
            scores.append(evaluator(mask))
            population.append(mask)

        while True:
            # Elitismo: os melhores passam sem nova avaliação.
            order = sorted(range(len(population)), key=lambda i: sort_key(scores[i]))
            new_pop = [population[i] for i in order[: config.elites]]
            new_scores = [scores[i] for i in order[: config.elites]]
            while len(new_pop) < config.population:
                p1 = population[tournament(scores, config.tournament, rng)]
                p2 = population[tournament(scores, config.tournament, rng)]
                child = make_child(p1, p2, instance, config, rng)
                new_scores.append(evaluator(child))
                new_pop.append(child)
            population, scores = new_pop, new_scores
    except BudgetExhausted:
        pass  # o orçamento pode acabar no meio de uma geração
    return evaluator

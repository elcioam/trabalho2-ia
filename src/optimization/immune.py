"""CLONALG próprio (de Castro e von Zuben, 2002) adaptado à montagem de prova.

Anticorpo: máscara de questões. A afinidade deriva do custo do avaliador
comum; a seleção usa o comparador com prioridade de viabilidade. O alvo e a
dificuldade cadastrada das questões nunca são alterados.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .evaluation import BudgetExhausted, Evaluator
from .problem import Evaluation, Instance, sort_key
from .repair import random_mask, repair


@dataclass(frozen=True)
class ClonalgConfig:
    population: int = 40
    selected: int = 10
    clones_per_antibody: int = 5
    new_antibodies: int = 4


def affinity(result: Evaluation) -> float:
    """A = 1/(1+F); para soluções viáveis F = J, então menor J dá maior afinidade."""
    return 1.0 / (1.0 + result.cost)


def select_best(scores: list[Evaluation], count: int) -> list[int]:
    """Índices dos `count` melhores pelo comparador comum, não pela afinidade isolada.

    Assim uma inviável nunca passa à frente de uma viável, mesmo com F parecido.
    """
    order = sorted(range(len(scores)), key=lambda i: sort_key(scores[i]))
    return order[:count]


def clone(antibodies: list[np.ndarray], scores: list[Evaluation], indices: list[int], copies: int):
    """Cópias independentes de cada selecionado, com a afinidade normalizada do pai.

    `indices` vem ordenado do melhor para o pior. A afinidade normalizada vale 1
    para o melhor selecionado e 0 para o pior: as afinidades 1/(1+F) das provas
    viáveis ficam muito próximas, e sem normalizar a intensidade não variaria.
    Os pais são preservados; os clones serão modificados pela hipermutação.
    """
    clones, normalized = [], []
    last = max(1, len(indices) - 1)
    for rank, i in enumerate(indices):
        for _ in range(copies):
            clones.append(antibodies[i].copy())
            normalized.append(1.0 - rank / last)
    return clones, normalized


def mutation_intensity(norm_affinity: float, size: int) -> int:
    """Número de trocas: 1 para o melhor selecionado até h_max = max(2, K//3) para o pior."""
    h_max = max(2, size // 3)
    return max(1, math.ceil(h_max * (1 - norm_affinity)))


def hypermutate(mask: np.ndarray, swaps: int, instance: Instance, rng: np.random.Generator) -> np.ndarray:
    """Substitui `swaps` questões selecionadas por não selecionadas e aplica o reparo comum."""
    child = mask.copy()
    for _ in range(swaps):
        selected, free = np.flatnonzero(child == 1), np.flatnonzero(child == 0)
        if selected.size == 0 or free.size == 0:
            break
        child[rng.choice(selected)] = 0
        child[rng.choice(free)] = 1
    return repair(child, instance, rng)[0]


def run_clonalg(
    instance: Instance, seed: int, max_evaluations: int, config: ClonalgConfig = ClonalgConfig()
) -> Evaluator:
    rng = np.random.default_rng(seed)
    evaluator = Evaluator(instance, max_evaluations)
    antibodies: list[np.ndarray] = []
    scores: list[Evaluation] = []
    try:
        for _ in range(config.population):
            mask = random_mask(instance, rng)
            scores.append(evaluator(mask))
            antibodies.append(mask)

        while True:
            chosen = select_best(scores, config.selected)
            clones, parent_aff = clone(antibodies, scores, chosen, config.clones_per_antibody)
            # Maturação: cada clone mutado é avaliado; os pais seguem na disputa.
            for c, aff in zip(clones, parent_aff):
                mutant = hypermutate(c, mutation_intensity(aff, instance.size), instance, rng)
                scores.append(evaluator(mutant))
                antibodies.append(mutant)
            # Renovação: mantém os melhores e insere novos anticorpos aleatórios.
            keep = select_best(scores, config.population - config.new_antibodies)
            antibodies = [antibodies[i] for i in keep]
            scores = [scores[i] for i in keep]
            for _ in range(config.new_antibodies):
                mask = random_mask(instance, rng)
                scores.append(evaluator(mask))
                antibodies.append(mask)
    except BudgetExhausted:
        pass
    return evaluator

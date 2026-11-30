"""CLONALG próprio (de Castro e von Zuben, 2002) adaptado à montagem de prova.

Anticorpo: máscara de questões. A afinidade deriva do custo do avaliador
comum; a seleção usa o comparador com prioridade de viabilidade. O alvo e a
dificuldade cadastrada das questões nunca são alterados.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .problem import Evaluation, sort_key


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
    """Cópias independentes de cada selecionado, com a afinidade do pai.

    Os pais são preservados; os clones serão modificados pela hipermutação.
    """
    clones, parent_affinity = [], []
    for i in indices:
        for _ in range(copies):
            clones.append(antibodies[i].copy())
            parent_affinity.append(affinity(scores[i]))
    return clones, parent_affinity

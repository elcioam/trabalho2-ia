"""Reparo estrutural comum aos três métodos.

Corrige apenas quantidade de questões e cobertura mínima de tópicos, usando
sorteios do gerador recebido. Não consulta J nem F: não é uma busca local
oculta. Tempo excedido não é reparado e continua penalizado pelo avaliador.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .problem import Instance, check_mask


@dataclass(frozen=True)
class RepairReport:
    """Diagnóstico antes/depois, para registrar o que o reparo alterou."""

    size_before: int
    missing_before: int
    added: int
    removed: int
    success: bool


def _missing(counts: np.ndarray, instance: Instance) -> np.ndarray:
    return np.maximum(0, instance.min_coverage - counts)


def repair(
    mask: np.ndarray, instance: Instance, rng: np.random.Generator
) -> tuple[np.ndarray, RepairReport]:
    """Devolve uma nova máscara com K questões e cobertura mínima, quando possível."""
    x = check_mask(mask, instance).copy()
    topics = instance.topics
    n_topics = len(instance.topic_names)
    counts = np.bincount(topics[x], minlength=n_topics)
    size_before, missing_before = int(x.sum()), int(_missing(counts, instance).sum())
    added = removed = 0

    # 1. Excesso: remove ao acaso, sem tirar questões que mantêm um mínimo.
    while x.sum() > instance.size:
        removable = np.flatnonzero(x & (counts[topics] > instance.min_coverage[topics]))
        if removable.size == 0:
            removable = np.flatnonzero(x)
        i = rng.choice(removable)
        x[i] = False
        counts[topics[i]] -= 1
        removed += 1

    # 2. Falta: acrescenta primeiro dos tópicos descobertos, depois de qualquer um.
    while x.sum() < instance.size:
        need = _missing(counts, instance)
        pool = np.flatnonzero(~x & (need[topics] > 0))
        if pool.size == 0:
            pool = np.flatnonzero(~x)
        i = rng.choice(pool)
        x[i] = True
        counts[topics[i]] += 1
        added += 1

    # 3. Cobertura com K já correto: troca uma questão de tópico com excedente
    #    por outra do tópico faltante. Cada troca reduz a falta em 1, logo termina.
    while _missing(counts, instance).sum() > 0:
        need = _missing(counts, instance)
        insert_pool = np.flatnonzero(~x & (need[topics] > 0))
        remove_pool = np.flatnonzero(x & (counts[topics] > instance.min_coverage[topics]))
        if insert_pool.size == 0 or remove_pool.size == 0:
            break
        i, j = rng.choice(insert_pool), rng.choice(remove_pool)
        x[i], x[j] = True, False
        counts[topics[i]] += 1
        counts[topics[j]] -= 1
        added += 1
        removed += 1

    success = x.sum() == instance.size and _missing(counts, instance).sum() == 0
    report = RepairReport(size_before, missing_before, added, removed, bool(success))
    return x.astype(int), report


def random_mask(instance: Instance, rng: np.random.Generator) -> np.ndarray:
    """Amostra K questões do banco inteiro, sem reposição, e repara a cobertura."""
    mask = np.zeros(instance.n_questions, dtype=int)
    mask[rng.choice(instance.n_questions, size=instance.size, replace=False)] = 1
    return repair(mask, instance, rng)[0]

"""Formulação do problema 44: montagem de prova a partir de banco de questões.

O módulo concentra o que é comum aos três métodos: leitura do banco,
instâncias, cálculo do objetivo original J, violações, custo de busca F e o
comparador com prioridade de viabilidade. Nenhuma função aqui sorteia valores.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIFFICULTY_MIN = 1
DIFFICULTY_MAX = 5
# Pesos e penalidade da formulação, iguais para todos os métodos.
WEIGHT_DIFFICULTY = 0.7
WEIGHT_TOPICS = 0.3
RHO = 10.0
DELTA = 1.0


@dataclass(frozen=True)
class Instance:
    """Dados imutáveis de uma prova; o alvo é calculado antes da busca."""

    name: str
    ids: tuple[str, ...]
    topics: np.ndarray  # índice do tópico de cada questão
    difficulty: np.ndarray
    minutes: np.ndarray
    topic_names: tuple[str, ...]
    proportions: np.ndarray  # p_k
    min_coverage: np.ndarray  # l_k
    size: int  # K
    max_minutes: float  # T
    base_difficulty: float
    extension: float
    target: float

    @property
    def n_questions(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class Evaluation:
    """Resultado do avaliador; J, P e F ficam em campos separados."""

    objective: float  # J, objetivo original
    difficulty_error: float
    topic_error: float
    mean_difficulty: float | None
    total_minutes: float
    topic_counts: tuple[int, ...]
    v_size: float
    v_time: float
    v_coverage: float
    penalty: float  # P
    cost: float  # F = J + rho * P
    feasible: bool


def target_difficulty(base: float, extension: float, delta: float = DELTA) -> float:
    """Conteúdo extenso reduz o alvo; conteúdo curto o eleva."""
    return float(np.clip(base + delta * (1 - 2 * extension), DIFFICULTY_MIN, DIFFICULTY_MAX))


def load_bank(path: str | Path) -> list[dict]:
    """Lê e valida o banco de questões em CSV."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    questions = [
        {
            "id": row["id"],
            "topic": row["topic"],
            "difficulty": int(row["difficulty"]),
            "minutes": float(row["estimated_minutes"]),
        }
        for row in rows
    ]
    _validate_questions(questions)
    return questions


def _validate_questions(questions: list[dict]) -> None:
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("O banco tem IDs repetidos.")
    for q in questions:
        if not DIFFICULTY_MIN <= q["difficulty"] <= DIFFICULTY_MAX:
            raise ValueError(f"Dificuldade fora da escala em {q['id']}.")
        if q["minutes"] <= 0:
            raise ValueError(f"Tempo não positivo em {q['id']}.")


def build_instance(
    name: str,
    questions: list[dict],
    size: int,
    max_minutes: float,
    base_difficulty: float,
    extension: float,
    proportions: dict[str, float],
    min_coverage: dict[str, int],
) -> Instance:
    """Monta e valida uma instância antes de qualquer execução."""
    _validate_questions(questions)
    topic_names = tuple(sorted(proportions))
    if set(min_coverage) != set(topic_names):
        raise ValueError("Proporções e coberturas mínimas devem usar os mesmos tópicos.")
    p = np.array([proportions[t] for t in topic_names], dtype=float)
    low = np.array([min_coverage[t] for t in topic_names], dtype=int)
    if size <= 0 or max_minutes <= 0:
        raise ValueError("K e T devem ser positivos.")
    if not 0 <= extension <= 1:
        raise ValueError("A extensão do conteúdo deve estar em [0, 1].")
    if np.any(p < 0) or not math.isclose(p.sum(), 1.0, abs_tol=1e-9):
        raise ValueError("As proporções devem ser não negativas e somar 1.")
    if np.any(low < 0) or size < low.sum():
        raise ValueError("K precisa comportar as coberturas mínimas.")

    index = {t: k for k, t in enumerate(topic_names)}
    unknown = {q["topic"] for q in questions} - set(index)
    if unknown:
        raise ValueError(f"Questões com tópicos fora da instância: {sorted(unknown)}")
    topics = np.array([index[q["topic"]] for q in questions], dtype=int)
    supply = np.bincount(topics, minlength=len(topic_names))
    if np.any(supply < low) or len(questions) < size:
        raise ValueError("O banco não oferece questões suficientes para a instância.")

    return Instance(
        name=name,
        ids=tuple(q["id"] for q in questions),
        topics=topics,
        difficulty=np.array([q["difficulty"] for q in questions], dtype=float),
        minutes=np.array([q["minutes"] for q in questions], dtype=float),
        topic_names=topic_names,
        proportions=p,
        min_coverage=low,
        size=int(size),
        max_minutes=float(max_minutes),
        base_difficulty=float(base_difficulty),
        extension=float(extension),
        target=target_difficulty(base_difficulty, extension),
    )


def load_instances(config_path: str | Path, bank_path: str | Path) -> dict[str, Instance]:
    """Lê os cenários do arquivo de configuração sobre o banco versionado."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    questions = load_bank(bank_path)
    return {
        item["name"]: build_instance(
            item["name"],
            questions,
            size=item["size"],
            max_minutes=item["max_minutes"],
            base_difficulty=item["base_difficulty"],
            extension=item["extension"],
            proportions=config["proportions"],
            min_coverage=config["min_coverage"],
        )
        for item in config["instances"]
    }


def load_fixture(path: str | Path) -> Instance:
    """Lê o caso controlado de oito questões usado nos testes."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = [
        {"id": q["id"], "topic": q["topico"], "difficulty": q["dificuldade"], "minutes": q["minutos"]}
        for q in data["questoes"]
    ]
    return build_instance(
        "prova_pequena",
        questions,
        size=data["quantidade"],
        max_minutes=data["tempo_maximo"],
        base_difficulty=data["dificuldade_base"],
        extension=data["extensao"],
        proportions=data["proporcoes"],
        min_coverage=data["cobertura_minima"],
    )


def check_mask(mask: np.ndarray, instance: Instance) -> np.ndarray:
    """Rejeita erros de interface em vez de tratá-los como candidatos."""
    mask = np.asarray(mask)
    if mask.shape != (instance.n_questions,):
        raise ValueError("A máscara deve ter um elemento por questão do banco.")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("A máscara deve ser binária.")
    return mask.astype(bool)


def mask_from_ids(ids: list[str], instance: Instance) -> np.ndarray:
    position = {qid: i for i, qid in enumerate(instance.ids)}
    unknown = [qid for qid in ids if qid not in position]
    if unknown or len(set(ids)) != len(ids):
        raise ValueError("IDs desconhecidos ou repetidos.")
    mask = np.zeros(instance.n_questions, dtype=int)
    mask[[position[qid] for qid in ids]] = 1
    return mask


def evaluate(mask: np.ndarray, instance: Instance) -> Evaluation:
    """Calcula J, violações normalizadas, P, F e viabilidade de uma máscara."""
    selected = check_mask(mask, instance)
    n = int(selected.sum())
    counts = np.bincount(instance.topics[selected], minlength=len(instance.topic_names))
    total_minutes = float(instance.minutes[selected].sum())

    if n == 0:
        # Máscara vazia: objetivo máximo definido, sem divisão por zero.
        mean = None
        e_diff = e_topic = 1.0
        objective = 1.0
    else:
        mean = float(instance.difficulty[selected].mean())
        e_diff = abs(mean - instance.target) / (DIFFICULTY_MAX - DIFFICULTY_MIN)
        e_topic = 0.5 * float(np.abs(counts / n - instance.proportions).sum())
        objective = WEIGHT_DIFFICULTY * e_diff + WEIGHT_TOPICS * e_topic

    v_size = abs(n - instance.size) / instance.size
    v_time = max(0.0, total_minutes - instance.max_minutes) / instance.max_minutes
    missing = np.maximum(0, instance.min_coverage - counts).sum()
    v_coverage = float(missing) / max(1, int(instance.min_coverage.sum()))
    penalty = v_size + v_time + v_coverage
    feasible = n == instance.size and v_time == 0 and missing == 0

    return Evaluation(
        objective=objective,
        difficulty_error=e_diff,
        topic_error=e_topic,
        mean_difficulty=mean,
        total_minutes=total_minutes,
        topic_counts=tuple(int(c) for c in counts),
        v_size=v_size,
        v_time=v_time,
        v_coverage=v_coverage,
        penalty=penalty,
        cost=objective + RHO * penalty,
        feasible=bool(feasible),
    )


def sort_key(result: Evaluation) -> tuple[int, float]:
    """Viável antes de inviável; entre viáveis vale J, entre inviáveis vale F."""
    return (0, result.objective) if result.feasible else (1, result.cost)


def is_better(a: Evaluation, b: Evaluation, tol: float = 1e-12) -> bool:
    """Indica se a é estritamente melhor que b; empates mantêm o atual."""
    ka, kb = sort_key(a), sort_key(b)
    if ka[0] != kb[0]:
        return ka[0] < kb[0]
    return ka[1] < kb[1] - tol

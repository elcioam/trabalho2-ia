"""Executor comum dos experimentos do problema 44.

Roda AG, PSO binário, CLONALG e a busca aleatória de referência com o mesmo
avaliador, reparo, orçamento e instâncias. Cada combinação algoritmo x
instância x semente gera uma linha em `runs.csv` e uma curva de convergência
em uma grade fixa de avaliações (`curves.csv`).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import BudgetExhausted, Evaluator
from .genetic import GAConfig, run_ga
from .immune import ClonalgConfig, run_clonalg
from .problem import RHO, WEIGHT_DIFFICULTY, WEIGHT_TOPICS, Instance, evaluate, load_instances
from .repair import random_mask
from .swarm import PSOConfig, run_pso

CONFIG = Path("configs/optimization_instances.json")
BANK = Path("data/optimization/questions.csv")
FINAL_SEEDS = list(range(101, 111))
PILOT_SEEDS = [11, 12]
FINAL_BUDGET = 5000
PILOT_BUDGET = 500
CURVE_STEP = 100  # grade fixa de avaliações para as curvas, declarada antes dos resultados


def run_random(instance: Instance, seed: int, max_evaluations: int) -> Evaluator:
    """Referência simples: máscaras aleatórias com o mesmo reparo, até o orçamento."""
    rng = np.random.default_rng(seed)
    evaluator = Evaluator(instance, max_evaluations)
    try:
        while True:
            evaluator(random_mask(instance, rng))
    except BudgetExhausted:
        pass
    return evaluator


ALGORITHMS = {
    "AG": run_ga,
    "PSO": run_pso,
    "CLONALG": run_clonalg,
    "Aleatoria": run_random,
}


def derived_seed(seed: int, algorithm: str, instance: str) -> int:
    """Fluxo aleatório independente por combinação, a partir do rótulo da semente."""
    keys = [seed, list(ALGORITHMS).index(algorithm), sum(map(ord, instance))]
    return int(np.random.SeedSequence(keys).generate_state(1)[0])


def presentation_order(mask: np.ndarray, instance: Instance, seed: int) -> list[str]:
    """Ordem reproduzível das questões escolhidas; fluxo separado da busca e sem efeito no custo."""
    ids = [instance.ids[i] for i in np.flatnonzero(mask)]
    rng = np.random.default_rng([seed, 999])
    return [ids[i] for i in rng.permutation(len(ids))]


def run_record(algorithm: str, instance: Instance, seed: int, budget: int):
    stream = derived_seed(seed, algorithm, instance.name)
    start = time.perf_counter()
    ev = ALGORITHMS[algorithm](instance, stream, budget)
    elapsed = time.perf_counter() - start

    record = {
        "instance": instance.name, "algorithm": algorithm, "seed": seed, "stream_seed": stream,
        "budget": budget, "evaluations": ev.count, "time_s": round(elapsed, 4),
        "target": instance.target, "found_feasible": ev.best_feasible is not None,
        "first_feasible_at": ev.first_feasible_at,
        "feasible_candidate_ratio": ev.feasible_count / ev.count,
    }
    if ev.best_feasible is not None:
        best, mask = ev.best_feasible, ev.best_feasible_mask
        record.update({
            "best_J": best.objective, "E_difficulty": best.difficulty_error,
            "E_topics": best.topic_error, "mean_difficulty": best.mean_difficulty,
            "total_minutes": best.total_minutes,
            "topic_counts": json.dumps(dict(zip(instance.topic_names, best.topic_counts))),
            "question_ids": " ".join(presentation_order(mask, instance, stream)),
        })
    else:
        # Sem viável: guarda o melhor inviável em campos próprios, nunca como prova válida.
        worst = ev.best
        record.update({"best_infeasible_F": worst.cost, "best_infeasible_P": worst.penalty})

    checkpoints = list(range(CURVE_STEP, budget + 1, CURVE_STEP))
    curve = pd.DataFrame({
        "instance": instance.name, "algorithm": algorithm, "seed": seed,
        "evaluations": checkpoints, "best_feasible_J": ev.curve(checkpoints),
    })
    return record, curve


def run_experiment(seeds: list[int], budget: int, output: Path) -> pd.DataFrame:
    instances = load_instances(CONFIG, BANK)
    records, curves = [], []
    for k, seed in enumerate(seeds):
        # Alterna a ordem dos métodos entre repetições para não favorecer tempos.
        names = list(ALGORITHMS)
        names = names[k % len(names):] + names[: k % len(names)]
        for instance in instances.values():
            for algorithm in names:
                record, curve = run_record(algorithm, instance, seed, budget)
                records.append(record)
                curves.append(curve)
        print(f"Semente {seed} concluída.")

    output.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(records).sort_values(["instance", "algorithm", "seed"])
    runs.to_csv(output / "runs.csv", index=False)
    pd.concat(curves).to_csv(output / "curves.csv", index=False)
    protocol = {
        "seeds": seeds, "budget_per_run": budget, "curve_step": CURVE_STEP,
        "weights": {"difficulty": WEIGHT_DIFFICULTY, "topics": WEIGHT_TOPICS, "rho": RHO},
        "instances": {
            name: {"K": i.size, "T": i.max_minutes, "D_base": i.base_difficulty,
                   "extension": i.extension, "target": i.target, "questions": i.n_questions}
            for name, i in instances.items()
        },
        "parameters": {"AG": vars(GAConfig()), "PSO": vars(PSOConfig()),
                       "CLONALG": vars(ClonalgConfig()), "Aleatoria": {}},
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "python": platform.python_version(), "numpy": np.__version__,
                     "execution": "sequencial, um processo"},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    return runs


def check_runs(runs: pd.DataFrame, budget: int) -> None:
    """Confere o orçamento e recalcula o J de cada melhor prova pelo avaliador."""
    instances = load_instances(CONFIG, BANK)
    if (runs["evaluations"] != budget).any():
        raise AssertionError("Alguma execução não usou exatamente o orçamento.")
    for row in runs[runs["found_feasible"]].itertuples():
        inst = instances[row.instance]
        mask = np.isin(np.array(inst.ids), row.question_ids.split()).astype(int)
        result = evaluate(mask, inst)
        if not result.feasible or abs(result.objective - row.best_J) > 1e-12:
            raise AssertionError(f"Registro inconsistente: {row.instance} {row.algorithm} {row.seed}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa a comparação dos métodos do problema 44.")
    parser.add_argument("--fase", choices=["piloto", "final"], default="final")
    args = parser.parse_args()
    seeds, budget = (PILOT_SEEDS, PILOT_BUDGET) if args.fase == "piloto" else (FINAL_SEEDS, FINAL_BUDGET)
    output = Path("results/runs") / args.fase
    runs = run_experiment(seeds, budget, output)
    check_runs(runs, budget)
    print(f"{len(runs)} execuções conferidas e salvas em {output}.")


if __name__ == "__main__":
    main()

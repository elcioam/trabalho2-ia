"""Diagnósticos citados na discussão da Parte 2, recalculados sem alterar os métodos.

Repete as execuções finais (mesmas sementes, fluxos e orçamento) com
instrumentação que apenas observa: guarda as máscaras avaliadas, o tamanho
das posições sorteadas pelo PSO antes do reparo e as afinidades selecionadas
pelo CLONALG. Também roda o AG sem a regra do filho repetido, para medir as
avaliações repetidas da versão anterior à correção.
Uso: python -m src.optimization.diagnostics
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from . import genetic, immune, swarm
from .evaluation import Evaluator
from .experiment import BANK, CONFIG, FINAL_BUDGET, FINAL_SEEDS, derived_seed
from .problem import load_instances
from .repair import repair

OUT = Path("results/tables/p2_diagnostics.csv")


class RecordingEvaluator(Evaluator):
    """Evaluator comum que também guarda cada máscara avaliada, na ordem."""

    def __init__(self, instance, max_evaluations):
        super().__init__(instance, max_evaluations)
        self.masks: list[bytes] = []

    def __call__(self, mask):
        result = super().__call__(mask)
        self.masks.append(np.asarray(mask, dtype=np.int8).tobytes())
        return result


def repeated_share(masks: list[bytes]) -> float:
    """Fração das avaliações cuja máscara já tinha sido avaliada na mesma execução."""
    seen, repeated = set(), 0
    for m in masks:
        repeated += m in seen
        seen.add(m)
    return repeated / len(masks)


def make_child_sem_regra(p1, p2, instance, config, rng):
    """AG anterior à correção: o filho idêntico a um dos pais é avaliado de novo."""
    child = genetic.uniform_crossover(p1, p2, rng) if rng.random() < config.crossover_rate else p1.copy()
    if rng.random() < config.mutation_rate:
        child = genetic.swap_mutation(child, rng)
    return repair(child, instance, rng)[0]


@contextmanager
def gravando(modulo):
    with mock.patch.object(modulo, "Evaluator", RecordingEvaluator):
        yield


def diagnostico_ag(instance, seed, sem_regra=False):
    with gravando(genetic), mock.patch.object(
        genetic, "make_child", make_child_sem_regra if sem_regra else genetic.make_child
    ):
        ev = genetic.run_ga(instance, derived_seed(seed, "AG", instance.name), FINAL_BUDGET)
    nome = "ag_repetidas_sem_regra" if sem_regra else "ag_repetidas"
    return {nome: repeated_share(ev.masks)}


def diagnostico_pso(instance, seed):
    tamanhos, removidas = [], []
    original_sample, original_repair = swarm.sample_position, swarm.repair

    def sample(v, rng):
        x = original_sample(v, rng)
        tamanhos.append(int(x.sum()))
        return x

    def rep(mask, inst, rng):
        x, report = original_repair(mask, inst, rng)
        removidas.append(report.removed)
        return x, report

    with gravando(swarm), mock.patch.object(swarm, "sample_position", sample), \
            mock.patch.object(swarm, "repair", rep):
        ev = swarm.run_pso(instance, derived_seed(seed, "PSO", instance.name), FINAL_BUDGET)
    n = swarm.PSOConfig().particles
    # Posição de cada partícula comparada com a sua posição anterior (avaliação i - n).
    masks = [np.frombuffer(m, dtype=np.int8) for m in ev.masks]
    mudancas = [int((masks[i] != masks[i - n]).sum()) for i in range(n, len(masks))]
    return {
        "pso_posicoes_alteradas": float(np.mean(mudancas)),
        "pso_tamanho_sorteado": float(np.mean(tamanhos)),
        "pso_removidas_no_reparo": float(np.mean(removidas)),
    }


def diagnostico_clonalg(instance, seed):
    menores, empates, uma_troca_bruta = [], [], []
    original_clone = immune.clone
    h_max = max(2, instance.size // 3)

    def clone(antibodies, scores, indices, copies):
        custos = [scores[i].cost for i in indices]
        afinidades = [immune.affinity(scores[i]) for i in indices]
        menores.append(min(afinidades))
        empates.append(max(custos) - min(custos) < 1e-12)
        # Intensidade com a afinidade bruta, como antes da normalização pela posição.
        uma_troca_bruta.extend(max(1, math.ceil(h_max * (1 - a))) == 1 for a in afinidades)
        return original_clone(antibodies, scores, indices, copies)

    with mock.patch.object(immune, "clone", clone):
        immune.run_clonalg(instance, derived_seed(seed, "CLONALG", instance.name), FINAL_BUDGET)
    return {
        "clonalg_menor_afinidade_selecionada": float(min(menores)),
        "clonalg_ciclos_com_empate": float(np.mean(empates)),
        "clonalg_uma_troca_com_afinidade_bruta": float(np.mean(uma_troca_bruta)),
    }


def main() -> None:
    instances = load_instances(CONFIG, BANK)
    linhas = []
    for instance in instances.values():
        for seed in FINAL_SEEDS:
            linha = {"instance": instance.name, "seed": seed}
            linha |= diagnostico_ag(instance, seed)
            linha |= diagnostico_ag(instance, seed, sem_regra=True)
            linha |= diagnostico_pso(instance, seed)
            linha |= diagnostico_clonalg(instance, seed)
            linhas.append(linha)
        print(f"{instance.name} concluída.")
    tabela = pd.DataFrame(linhas)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(OUT, index=False)

    resumo = tabela.drop(columns="seed").groupby("instance").agg(["mean", "min", "max"])
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(resumo.round(4).T)
    print("Tabela por execução em", OUT)


if __name__ == "__main__":
    main()

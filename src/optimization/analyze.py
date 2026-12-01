"""Tabelas e figuras da comparação do problema 44 a partir dos registros salvos.

Não executa nenhum algoritmo: lê `results/runs/final`. Estatísticas de J usam
apenas execuções que encontraram prova viável, com o denominador explícito.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["AG", "PSO", "CLONALG", "Aleatoria"]
LABELS = {"AG": "AG", "PSO": "PSO binário", "CLONALG": "CLONALG", "Aleatoria": "Busca aleatória"}
COLORS = {"AG": "#1f77b4", "PSO": "#ff7f0e", "CLONALG": "#2ca02c", "Aleatoria": "#7f7f7f"}


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (instance, algorithm), group in runs.groupby(["instance", "algorithm"]):
        ok = group[group["found_feasible"]]
        j = ok["best_J"]
        rows.append({
            "instance": instance, "algorithm": algorithm,
            "runs": len(group), "runs_with_feasible": len(ok),
            "best_J": j.min(), "mean_J": j.mean(), "std_J": j.std(ddof=1),
            "median_J": j.median(), "iqr_J": j.quantile(0.75) - j.quantile(0.25),
            "runs_reaching_best_known": int((j <= runs.loc[runs["instance"] == instance, "best_J"].min() + 1e-12).sum()),
            "mean_first_feasible_at": ok["first_feasible_at"].mean(),
            "mean_feasible_candidate_ratio": group["feasible_candidate_ratio"].mean(),
            "mean_time_s": group["time_s"].mean(), "std_time_s": group["time_s"].std(ddof=1),
            "evaluations_per_run": int(group["evaluations"].iloc[0]),
            "mean_difficulty_of_best": ok["mean_difficulty"].mean(),
            "mean_minutes_of_best": ok["total_minutes"].mean(),
        })
    table = pd.DataFrame(rows)
    table["algorithm"] = pd.Categorical(table["algorithm"], ORDER, ordered=True)
    return table.sort_values(["instance", "algorithm"])


def evaluations_to_reach(curves: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Primeiro ponto da grade em que cada execução atinge o melhor J conhecido do cenário."""
    best = runs.groupby("instance")["best_J"].min()
    rows = []
    for (instance, algorithm, seed), group in curves.groupby(["instance", "algorithm", "seed"]):
        hit = group[group["best_feasible_J"] <= best[instance] + 1e-12]["evaluations"]
        rows.append({"instance": instance, "algorithm": algorithm, "seed": seed,
                     "evaluations_to_best_known": hit.min() if len(hit) else np.nan})
    return pd.DataFrame(rows)


def plot_curves(curves: pd.DataFrame, path: Path) -> None:
    instances = sorted(curves["instance"].unique())
    fig, axes = plt.subplots(1, len(instances), figsize=(15, 4.2), layout="constrained")
    for ax, instance in zip(axes, instances):
        data = curves[curves["instance"] == instance]
        for algorithm in ORDER:
            pivot = data[data["algorithm"] == algorithm].pivot(
                index="evaluations", columns="seed", values="best_feasible_J"
            )
            # Pontos sem viável ficam vazios (NaN): não são tratados como zero.
            median = pivot.median(axis=1, skipna=True)
            q1, q3 = pivot.quantile(0.25, axis=1), pivot.quantile(0.75, axis=1)
            ax.plot(pivot.index, median, label=LABELS[algorithm], color=COLORS[algorithm])
            ax.fill_between(pivot.index, q1, q3, color=COLORS[algorithm], alpha=0.15)
        ax.set(title=instance, xlabel="Avaliações da função objetivo",
               ylabel="Melhor J viável (mediana e IQR, 10 sementes)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Convergência por número de avaliações")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_final_boxplots(runs: pd.DataFrame, path: Path) -> None:
    instances = sorted(runs["instance"].unique())
    fig, axes = plt.subplots(1, len(instances), figsize=(15, 4), layout="constrained")
    for ax, instance in zip(axes, instances):
        data = runs[(runs["instance"] == instance) & runs["found_feasible"]]
        values = [data.loc[data["algorithm"] == a, "best_J"] for a in ORDER]
        ax.boxplot(values)
        for k, v in enumerate(values, start=1):
            ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, s=10,
                       color=COLORS[ORDER[k - 1]], zorder=3)
        ax.set_xticks(range(1, len(ORDER) + 1), [LABELS[a] for a in ORDER])
        ax.set(title=instance, ylabel="Melhor J viável ao fim de 5.000 avaliações")
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Distribuição do resultado final por método (10 sementes)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera tabelas e figuras da Parte 2.")
    parser.add_argument("--execucoes", type=Path, default=Path("results/runs/final"))
    parser.add_argument("--tabelas", type=Path, default=Path("results/tables"))
    parser.add_argument("--figuras", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.tabelas.mkdir(parents=True, exist_ok=True)
    args.figuras.mkdir(parents=True, exist_ok=True)

    runs = pd.read_csv(args.execucoes / "runs.csv")
    curves = pd.read_csv(args.execucoes / "curves.csv")
    summary = summary_table(runs)
    reach = evaluations_to_reach(curves, runs)
    reach_summary = reach.groupby(["instance", "algorithm"])["evaluations_to_best_known"].agg(
        ["median", "count"]
    ).rename(columns={"median": "median_evals_to_best_known", "count": "runs_reaching_best_known_on_grid"})
    summary = summary.merge(reach_summary.reset_index(), on=["instance", "algorithm"], how="left")
    summary.round(6).to_csv(args.tabelas / "p2_summary.csv", index=False)

    plot_curves(curves, args.figuras / "p2_convergence.png")
    plot_final_boxplots(runs, args.figuras / "p2_final_boxplots.png")
    pd.set_option("display.width", 200)
    print(summary[["instance", "algorithm", "runs_with_feasible", "best_J", "mean_J", "std_J",
                   "runs_reaching_best_known", "median_evals_to_best_known", "mean_time_s"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()

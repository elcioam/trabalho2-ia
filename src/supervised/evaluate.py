"""Avaliação única dos cinco modelos escolhidos no teste reservado de Rice.

Lê apenas o protocolo congelado pela validação cruzada: não há escolha de
hiperparâmetros aqui. Cada vencedor é reajustado no treino completo (os
cinco refits do protocolo) e avaliado uma vez no teste. Também gera as
figuras de validação, escala, árvore e matrizes de confusão.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from .data import CLASSES, DEFAULT_DATA, FEATURES, TARGET
from .prepare import load_test_split, load_training_split
from .train_models import FAMILY_LABELS, FROZEN_PROTOCOL, MODEL_SEED, TABLES, model_families

FIGURES = Path("results/figures")
METRIC_LABELS = {
    "accuracy": "Acurácia",
    "precision_macro": "Precisão macro",
    "recall_macro": "Revocação macro",
    "f1_macro": "F1 macro",
}


def classification_metrics(y_true, y_pred) -> tuple[dict, np.ndarray]:
    """As quatro métricas do enunciado e a matriz com linhas = classe real na ordem CLASSES."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(CLASSES), average="macro", zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }
    return metrics, confusion_matrix(y_true, y_pred, labels=list(CLASSES))


def fit_winners(protocol: dict, train: pd.DataFrame) -> dict:
    """Reajusta cada configuração congelada no treino completo."""
    families = model_families()
    fitted = {}
    for name, params in protocol["winners"].items():
        pipeline = families[name]["pipeline"]
        pipeline.set_params(**params)
        fitted[name] = pipeline.fit(train.loc[:, list(FEATURES)], train[TARGET])
    return fitted


def plot_cv_comparison(summary: pd.DataFrame, path: Path) -> None:
    models = summary[summary["family"].isin(FAMILY_LABELS)]
    reference = summary[~summary["family"].isin(FAMILY_LABELS)].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    x = np.arange(len(models))
    width = 0.2
    for k, metric in enumerate(METRIC_LABELS):
        ax.bar(x + (k - 1.5) * width, models[f"mean_{metric}"], width,
               yerr=models[f"std_{metric}"], capsize=2, label=METRIC_LABELS[metric])
    ax.set_xticks(x, models["model"])
    # Eixo ampliado para mostrar as diferenças pequenas; a referência fica fora da escala.
    ax.set(ylim=(0.89, 0.95), ylabel="Média nos 5 folds (barra: desvio-padrão)",
           title="Validação cruzada no treino: configuração escolhida de cada modelo")
    ax.text(0.01, 0.97, "Referência (classe majoritária): acurácia "
            f"{reference['mean_accuracy']:.3f}, F1 macro {reference['mean_f1_macro']:.3f}",
            transform=ax.transAxes, fontsize=8, va="top")
    ax.legend(fontsize=8, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scaling(scaling: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    names = {"knn": "KNN (k=5)", "svm_rbf": "SVM RBF (C=1)"}
    x = np.arange(len(names))
    for offset, scale, label in ((-0.18, False, "Sem padronização"), (0.18, True, "Com StandardScaler")):
        rows = scaling[scaling["standard_scaler"] == scale].set_index("family").loc[list(names)]
        ax.bar(x + offset, rows["mean_f1_macro"], 0.36, yerr=rows["std_f1_macro"],
               capsize=3, label=label)
    ax.set_xticks(x, list(names.values()))
    ax.set(ylim=(0.5, 1.0), ylabel="F1 macro médio nos 5 folds",
           title="Efeito da padronização no treino")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusions(matrices: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(matrices), figsize=(3.2 * len(matrices), 3.4), layout="constrained")
    for ax, (name, matrix) in zip(axes, matrices.items()):
        share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]}\n({100 * share[i, j]:.1f}%)", ha="center",
                        va="center", color="white" if share[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks([0, 1], CLASSES)
        ax.set_yticks([0, 1], CLASSES)
        ax.set(title=FAMILY_LABELS[name], xlabel="Classe prevista")
    axes[0].set_ylabel("Classe real")
    fig.suptitle("Matrizes de confusão no teste (contagem e % da classe real)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def interpret_tree(fitted, train: pd.DataFrame, figures: Path, tables: Path) -> str:
    """Desenha a árvore escolhida; se for profunda, usa uma árvore explicativa de profundidade 3."""
    tree = fitted["tree"].named_steps["model"]
    title = f"Árvore escolhida pela validação (profundidade {tree.get_depth()})"
    if tree.get_depth() > 3:
        # Modelo adicional apenas interpretativo; não recebe as métricas da vencedora.
        tree = DecisionTreeClassifier(max_depth=3, random_state=MODEL_SEED)
        tree.fit(train.loc[:, list(FEATURES)], train[TARGET])
        title = "Árvore explicativa de profundidade 3 (modelo interpretativo adicional)"
    fig, ax = plt.subplots(figsize=(15, 6.5), layout="constrained")
    plot_tree(tree, feature_names=list(FEATURES), class_names=list(tree.classes_), filled=True,
              impurity=False, proportion=False, rounded=True, fontsize=8, ax=ax)
    ax.set_title(title)
    fig.savefig(figures / "p1_tree.png", dpi=150)
    plt.close(fig)
    rules = export_text(tree, feature_names=list(FEATURES), decimals=3)
    (tables / "p1_tree_rules.txt").write_text(title + "\n\n" + rules, encoding="utf-8")
    return title


def plot_importances(fitted, path: Path) -> pd.DataFrame:
    """Importância por redução de impureza; descreve o modelo, não causalidade."""
    table = pd.DataFrame({
        FAMILY_LABELS[name]: fitted[name].named_steps["model"].feature_importances_
        for name in ("tree", "random_forest", "adaboost")
    }, index=list(FEATURES))
    ax = table.plot.barh(figsize=(7, 4))
    ax.set(xlabel="Importância normalizada (soma 1 por modelo)",
           title="Importância dos atributos nos modelos baseados em árvores")
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia os modelos congelados no teste de Rice.")
    parser.add_argument("--protocolo", type=Path, default=FROZEN_PROTOCOL)
    parser.add_argument("--tabelas", type=Path, default=TABLES)
    parser.add_argument("--figuras", type=Path, default=FIGURES)
    args = parser.parse_args()
    args.figuras.mkdir(parents=True, exist_ok=True)

    protocol = json.loads(args.protocolo.read_text(encoding="utf-8"))
    if sha256(Path(DEFAULT_DATA).read_bytes()).hexdigest() != protocol["dataset_sha256"]:
        raise ValueError("O ARFF difere do usado na validação congelada.")

    summary = pd.read_csv(args.tabelas / "p1_cv_summary.csv")
    plot_cv_comparison(summary, args.figuras / "p1_cv_comparison.png")
    plot_scaling(pd.read_csv(args.tabelas / "p1_scaling.csv"), args.figuras / "p1_scaling.png")

    train = load_training_split()
    fitted = fit_winners(protocol, train)
    interpret_tree(fitted, train, args.figuras, args.tabelas)
    plot_importances(fitted, args.figuras / "p1_feature_importance.png").round(4).to_csv(
        args.tabelas / "p1_feature_importance.csv"
    )

    # A partir daqui o teste é usado uma única vez, sem nenhuma escolha posterior.
    test = load_test_split()
    rows, matrices, predictions = [], {}, pd.DataFrame({"row_id": test.index, "true": test[TARGET].to_numpy()})
    for name, model in fitted.items():
        predicted = model.predict(test.loc[:, list(FEATURES)])
        metrics, matrix = classification_metrics(test[TARGET], predicted)
        rows.append({"family": name, "model": FAMILY_LABELS[name], **metrics})
        matrices[name] = matrix
        predictions[name] = predicted
        print(f"{FAMILY_LABELS[name]}: " + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

    pd.DataFrame(rows).to_csv(args.tabelas / "p1_test_metrics.csv", index=False)
    predictions.to_csv(args.tabelas / "p1_test_predictions.csv", index=False)
    pd.DataFrame([
        {"family": name, "real": CLASSES[i], "previsto": CLASSES[j], "contagem": int(m[i, j])}
        for name, m in matrices.items() for i in range(2) for j in range(2)
    ]).to_csv(args.tabelas / "p1_confusion_matrices.csv", index=False)
    plot_confusions(matrices, args.figuras / "p1_confusion_matrices.png")
    print(f"Teste avaliado em {len(test)} registros; tabelas em {args.tabelas}.")


if __name__ == "__main__":
    main()

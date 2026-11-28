"""Validação cruzada das grades dos classificadores no treino de Rice.

Todas as famílias usam as mesmas linhas, os mesmos cinco folds e as mesmas
métricas. O teste reservado não é lido aqui.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from .data import FEATURES, TARGET
from .prepare import load_training_split
from .preprocess import make_pipeline, training_folds

MODEL_SEED = 2028
TIE_TOLERANCE = 1e-6
SCORING = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}
DEFAULT_OUTPUT = Path("results/tables/p1_cv_candidates.csv")


def model_families() -> dict[str, dict]:
    """Pipeline base e grade de cada família, na ordem fixa do planejamento."""
    stump = DecisionTreeClassifier(max_depth=1, random_state=MODEL_SEED)
    return {
        # Árvore e ensembles de árvores usam limiares por atributo: dispensam escala.
        "tree": {
            "pipeline": make_pipeline(DecisionTreeClassifier(random_state=MODEL_SEED)),
            "grid": {
                "model__max_depth": [3, 5, None],
                "model__min_samples_leaf": [1, 5],
                "model__criterion": ["gini", "entropy"],
            },
        },
        # KNN e SVM dependem de distâncias e produtos internos: escala no Pipeline.
        "knn": {
            "pipeline": make_pipeline(KNeighborsClassifier(), scale=True),
            "grid": {"model__n_neighbors": [3, 5, 11], "model__weights": ["uniform", "distance"]},
        },
        "svm": {
            "pipeline": make_pipeline(SVC(), scale=True),
            "grid": [
                {"model__kernel": ["linear"], "model__C": [0.1, 1, 10]},
                {"model__kernel": ["rbf"], "model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.1]},
            ],
        },
        # Random Forest agrega árvores treinadas em amostras bootstrap e
        # subconjuntos aleatórios de atributos em cada divisão.
        "random_forest": {
            "pipeline": make_pipeline(RandomForestClassifier(random_state=MODEL_SEED)),
            "grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 8],
                "model__min_samples_leaf": [1, 3],
            },
        },
        # AdaBoost reajusta os pesos dos exemplos a cada toco de decisão.
        "adaboost": {
            "pipeline": make_pipeline(AdaBoostClassifier(estimator=stump, random_state=MODEL_SEED)),
            "grid": {"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.5, 1.0]},
        },
    }


def select_best(candidates: pd.DataFrame) -> pd.Series:
    """Maior F1 macro médio; empate em 1e-6 vai ao menor desvio e depois à ordem da grade."""
    top = candidates["mean_f1_macro"].max()
    tied = candidates[candidates["mean_f1_macro"] >= top - TIE_TOLERANCE]
    tied = tied.sort_values(["std_f1_macro", "config_order"], kind="stable")
    return tied.iloc[0]


def evaluate_family(name: str, family: dict, train: pd.DataFrame, folds) -> pd.DataFrame:
    """Avalia todas as configurações nos folds comuns, sem refit."""
    search = GridSearchCV(
        family["pipeline"],
        family["grid"],
        scoring=SCORING,
        cv=folds,
        refit=False,
        n_jobs=1,
    )
    search.fit(train.loc[:, list(FEATURES)], train[TARGET])
    cv = search.cv_results_
    rows = []
    for order, params in enumerate(cv["params"]):
        row = {"family": name, "config_order": order, "params": repr(params)}
        for metric in SCORING:
            row[f"mean_{metric}"] = cv[f"mean_test_{metric}"][order]
            row[f"std_{metric}"] = cv[f"std_test_{metric}"][order]
            for k in range(len(folds)):
                row[f"fold{k}_{metric}"] = cv[f"split{k}_test_{metric}"][order]
        rows.append(row)
    return pd.DataFrame(rows)


def explanatory_tree_rules(train: pd.DataFrame) -> str:
    """Regras de uma árvore de profundidade 3, modelo apenas interpretativo.

    Não substitui a árvore escolhida pela validação nem recebe suas métricas.
    """
    tree = DecisionTreeClassifier(max_depth=3, random_state=MODEL_SEED)
    tree.fit(train.loc[:, list(FEATURES)], train[TARGET])
    return export_text(tree, feature_names=list(FEATURES), decimals=3)


def main() -> None:
    families = model_families()
    parser = argparse.ArgumentParser(description="Valida as grades no treino de Rice.")
    parser.add_argument("--modelos", nargs="+", choices=list(families), default=list(families))
    parser.add_argument("--saida", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    train = load_training_split()
    folds = training_folds(train)
    tables = []
    for name in args.modelos:
        table = evaluate_family(name, families[name], train, folds)
        best = select_best(table)
        print(f"{name}: {len(table)} configurações; escolhida {best['params']} "
              f"(F1 macro {best['mean_f1_macro']:.4f} ± {best['std_f1_macro']:.4f})")
        tables.append(table)

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(args.saida, index=False)
    print(f"Candidatos salvos em {args.saida}.")

    if "tree" in args.modelos:
        rules = args.saida.with_name("p1_tree_depth3_rules.txt")
        rules.write_text(explanatory_tree_rules(train), encoding="utf-8")
        print(f"Regras da árvore explicativa salvas em {rules}.")


if __name__ == "__main__":
    main()

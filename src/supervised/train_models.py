"""Validação cruzada das grades dos classificadores no treino de Rice.

Todas as famílias usam as mesmas linhas, os mesmos cinco folds e as mesmas
métricas. O teste reservado não é lido aqui. Ao final, as configurações
escolhidas são congeladas em um arquivo de protocolo, usado depois pela
avaliação única no teste (`evaluate.py`).
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import DEFAULT_DATA, FEATURES, TARGET
from .prepare import DEFAULT_MANIFEST, load_training_split
from .preprocess import CV_SEED, N_FOLDS, make_pipeline, training_folds

MODEL_SEED = 2028
TIE_TOLERANCE = 1e-6
SCORING = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}
FAMILY_LABELS = {
    "tree": "Árvore de Decisão",
    "knn": "KNN",
    "svm": "SVM",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
}
TABLES = Path("results/tables")
FROZEN_PROTOCOL = Path("results/p1_protocolo_congelado.json")


def model_families() -> dict[str, dict]:
    """Pipeline base e grade de cada família, na ordem fixada antes dos experimentos."""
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


def _fold_rows(name: str, params: dict, scores: dict, folds, order: int, prefix: str) -> dict:
    row = {"family": name, "config_order": order, "params": json.dumps(params)}
    for metric in SCORING:
        values = np.array([scores[f"split{k}_{prefix}{metric}"] for k in range(len(folds))])
        row[f"mean_{metric}"] = values.mean()
        row[f"std_{metric}"] = values.std()
        for k, value in enumerate(values):
            row[f"fold{k}_{metric}"] = value
    return row


def evaluate_family(name: str, family: dict, train: pd.DataFrame, folds) -> pd.DataFrame:
    """Avalia todas as configurações nos folds comuns, sem refit."""
    search = GridSearchCV(
        family["pipeline"], family["grid"], scoring=SCORING, cv=folds, refit=False, n_jobs=1
    )
    search.fit(train.loc[:, list(FEATURES)], train[TARGET])
    cv = search.cv_results_
    rows = []
    for order, params in enumerate(cv["params"]):
        scores = {f"split{k}_test_{m}": cv[f"split{k}_test_{m}"][order]
                  for k in range(len(folds)) for m in SCORING}
        rows.append(_fold_rows(name, params, scores, folds, order, "test_"))
    return pd.DataFrame(rows)


def cross_validate_fixed(pipeline, train: pd.DataFrame, folds) -> dict:
    """Valida uma configuração fixa nos mesmos folds e devolve métricas por fold."""
    out = cross_validate(
        pipeline, train.loc[:, list(FEATURES)], train[TARGET], scoring=SCORING, cv=folds
    )
    return {f"split{k}_{m}": out[f"test_{m}"][k] for k in range(len(folds)) for m in SCORING}


def scaling_ablation(train: pd.DataFrame, folds) -> pd.DataFrame:
    """KNN (k=5, uniforme) e SVM RBF (C=1, gamma='scale') com e sem padronização.

    Cada par difere apenas pelo StandardScaler; o restante do pipeline é igual.
    """
    cases = {
        "knn": KNeighborsClassifier(n_neighbors=5, weights="uniform"),
        "svm_rbf": SVC(kernel="rbf", C=1, gamma="scale"),
    }
    rows = []
    for name, estimator in cases.items():
        for scale in (False, True):
            scores = cross_validate_fixed(make_pipeline(estimator, scale=scale), train, folds)
            row = _fold_rows(name, estimator.get_params(), scores, folds, int(scale), "")
            row["standard_scaler"] = scale
            rows.append(row)
    return pd.DataFrame(rows).drop(columns=["config_order", "params"])


def dummy_reference(train: pd.DataFrame, folds) -> dict:
    """Classe majoritária, apenas para contextualizar acurácia e F1 macro."""
    scores = cross_validate_fixed(
        make_pipeline(DummyClassifier(strategy="most_frequent")), train, folds
    )
    return _fold_rows("dummy_most_frequent", {}, scores, folds, 0, "")


def summarize(candidates: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por família com a configuração escolhida pelo critério do protocolo."""
    rows = []
    for name in FAMILY_LABELS:
        table = candidates[candidates["family"] == name]
        if table.empty:
            continue
        best = select_best(table)
        row = {"family": name, "model": FAMILY_LABELS[name], "configurations": len(table),
               "params": best["params"], "config_order": int(best["config_order"])}
        for metric in SCORING:
            row[f"mean_{metric}"] = best[f"mean_{metric}"]
            row[f"std_{metric}"] = best[f"std_{metric}"]
        rows.append(row)
    return pd.DataFrame(rows)


def freeze_protocol(summary: pd.DataFrame, train: pd.DataFrame, path: Path) -> dict:
    """Registra escolhas, critérios, versões e dados antes de qualquer acesso ao teste."""
    protocol = {
        "dataset_sha256": sha256(Path(DEFAULT_DATA).read_bytes()).hexdigest(),
        "manifest_sha256": sha256(Path(DEFAULT_MANIFEST).read_bytes()).hexdigest(),
        "train_rows": len(train),
        "cv": {"folds": N_FOLDS, "seed": CV_SEED, "model_seed": MODEL_SEED},
        "selection": "maior F1 macro médio; empate em 1e-6 pelo menor desvio e depois pela ordem da grade",
        "versions": {"python": ".".join(map(str, __import__("sys").version_info[:3])),
                     "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
        "winners": {row.family: json.loads(row.params) for row in summary.itertuples()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return protocol


def main() -> None:
    families = model_families()
    parser = argparse.ArgumentParser(description="Valida as grades no treino de Rice.")
    parser.add_argument("--modelos", nargs="+", choices=list(families), default=list(families))
    parser.add_argument("--tabelas", type=Path, default=TABLES)
    parser.add_argument("--protocolo", type=Path, default=FROZEN_PROTOCOL)
    args = parser.parse_args()
    args.tabelas.mkdir(parents=True, exist_ok=True)

    train = load_training_split()
    folds = training_folds(train)
    candidates = pd.concat(
        [evaluate_family(name, families[name], train, folds) for name in args.modelos],
        ignore_index=True,
    )
    candidates.to_csv(args.tabelas / "p1_cv_candidates.csv", index=False)

    summary = summarize(candidates)
    reference = pd.DataFrame([dummy_reference(train, folds)])
    reference["model"] = "Referência: classe majoritária"
    pd.concat([summary, reference], ignore_index=True).to_csv(
        args.tabelas / "p1_cv_summary.csv", index=False
    )
    scaling_ablation(train, folds).to_csv(args.tabelas / "p1_scaling.csv", index=False)

    for row in summary.itertuples():
        print(f"{row.model}: {row.configurations} configurações; escolhida {row.params} "
              f"(F1 macro {row.mean_f1_macro:.4f} ± {row.std_f1_macro:.4f})")

    if set(args.modelos) == set(families):
        freeze_protocol(summary, train, args.protocolo)
        print(f"Protocolo congelado em {args.protocolo}.")


if __name__ == "__main__":
    main()

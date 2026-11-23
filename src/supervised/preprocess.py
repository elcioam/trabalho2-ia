"""Validação cruzada e pipelines do experimento de classificação."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import CLASSES, FEATURES, TARGET
from .prepare import rice_groups

CV_SEED = 2027
N_FOLDS = 5


def training_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Gera as partições posicionais comuns a todos os modelos."""
    features = train.loc[:, list(FEATURES)]
    labels = train[TARGET]
    groups = rice_groups(train)
    settings = {"n_splits": N_FOLDS, "shuffle": True, "random_state": CV_SEED}

    if groups.is_unique:
        splitter = StratifiedKFold(**settings)
        folds = list(splitter.split(features, labels))
    else:
        splitter = StratifiedGroupKFold(**settings)
        folds = list(splitter.split(features, labels, groups))

    for fit_positions, validation_positions in folds:
        if any(
            set(labels.iloc[positions]) != set(CLASSES)
            for positions in (fit_positions, validation_positions)
        ):
            raise ValueError("Há um fold sem as duas classes. Revise a divisão do treino.")
    return folds


def make_pipeline(
    estimator: BaseEstimator, *, scale: bool = False, impute: bool = False
) -> Pipeline:
    """Monta um pipeline que ajusta as transformações junto com o modelo."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median") if impute else "passthrough"),
            ("scaler", StandardScaler() if scale else "passthrough"),
            ("model", estimator),
        ]
    )

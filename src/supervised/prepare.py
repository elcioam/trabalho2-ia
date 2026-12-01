"""Audita os dados e registra a divisão inicial de treino e teste."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .data import CLASSES, DEFAULT_DATA, FEATURES, TARGET, load_rice

DEFAULT_MANIFEST = Path("data/processed/split_manifest.json")
SPLIT_SEED = 2026


def audit_rice(frame: pd.DataFrame) -> dict:
    features = frame.loc[:, list(FEATURES)]
    return {
        "linhas": len(frame),
        "atributos": list(FEATURES),
        "classes": frame[TARGET].value_counts().sort_index().to_dict(),
        "ausencias_por_coluna": frame.isna().sum().to_dict(),
        "entradas_infinitas": int(np.isinf(features.to_numpy()).sum()),
        "linhas_duplicadas": int(frame.duplicated().sum()),
        "entradas_duplicadas": int(features.duplicated().sum()),
    }


def rice_groups(frame: pd.DataFrame) -> pd.Series:
    """Agrupa linhas com as mesmas medidas, independentemente do rótulo."""
    return frame.groupby(list(FEATURES), sort=False, dropna=False).ngroup()


def split_rice(frame: pd.DataFrame) -> dict:
    labels = frame[TARGET]
    features = frame.loc[:, list(FEATURES)]

    groups = rice_groups(frame)
    if not groups.is_unique:
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=SPLIT_SEED
        )
        train_pos, test_pos = next(splitter.split(features, labels, groups))
        train_ids = frame.index[train_pos]
        test_ids = frame.index[test_pos]
        strategy = "StratifiedGroupKFold"
    else:
        train_ids, test_ids = train_test_split(
            frame.index, test_size=0.2, stratify=labels, random_state=SPLIT_SEED
        )
        strategy = "train_test_split"

    for name, ids in (("treino", train_ids), ("teste", test_ids)):
        if set(labels.loc[ids]) != set(CLASSES):
            raise ValueError(f"O conjunto de {name} não contém as duas classes.")

    return {
        "estrategia": strategy,
        "semente": SPLIT_SEED,
        "treino": sorted(train_ids.tolist()),
        "teste": sorted(test_ids.tolist()),
    }


def prepare_rice(path: Path, output: Path) -> dict:
    frame = load_rice(path)
    audit = audit_rice(frame)
    if audit["entradas_infinitas"]:
        raise ValueError("A base contém valores infinitos. Confira o arquivo antes da divisão.")
    manifest = {
        "arquivo": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "auditoria": audit,
        "particao": split_rice(frame),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_split(name: str, path: Path, manifest_path: Path) -> pd.DataFrame:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("O ARFF e o manifesto não correspondem. Gere as partições de novo.")

    partition = manifest["particao"]
    train_ids, test_ids = partition["treino"], partition["teste"]
    if len(set(train_ids)) != len(train_ids) or set(train_ids) & set(test_ids):
        raise ValueError("O manifesto tem IDs repetidos no treino ou sobreposição com o teste.")
    return load_rice(path).loc[partition[name]]


def load_training_split(
    path: Path = DEFAULT_DATA, manifest_path: Path = DEFAULT_MANIFEST
) -> pd.DataFrame:
    """Retorna somente as linhas de treino registradas para este ARFF."""
    return _load_split("treino", path, manifest_path)


def load_test_split(
    path: Path = DEFAULT_DATA, manifest_path: Path = DEFAULT_MANIFEST
) -> pd.DataFrame:
    """Linhas do teste reservado; usado apenas pela avaliação final."""
    return _load_split("teste", path, manifest_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audita Rice e reserva o teste.")
    parser.add_argument("--entrada", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--saida", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    manifest = prepare_rice(args.entrada, args.saida)
    split = manifest["particao"]
    print(f"{args.saida}: {len(split['treino'])} no treino e {len(split['teste'])} no teste.")


if __name__ == "__main__":
    main()

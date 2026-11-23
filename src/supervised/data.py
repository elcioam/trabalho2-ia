"""Obtenção e leitura da base Rice do UCI."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from scipy.io import arff

SOURCE_URL = (
    "https://archive.ics.uci.edu/static/public/545/"
    "rice%2Bcammeo%2Band%2Bosmancik.zip"
)
DATA_FILE = "Rice_Cammeo_Osmancik.arff"
DATA_SHA256 = "1af97883100c89de2ea2972f7a28d428f4f1c14711a61defc0b0569e9eb65665"
DEFAULT_DATA = Path("data/raw/rice") / DATA_FILE
FEATURES = (
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent",
)
TARGET = "Class"
CLASSES = ("Cammeo", "Osmancik")


def download_rice(directory: Path = DEFAULT_DATA.parent) -> Path:
    """Baixa o ARFF oficial e preserva o aviso de citação."""
    with urlopen(SOURCE_URL, timeout=30) as response:
        archive = BytesIO(response.read())

    citation_file = "Citation_Request.txt"
    with ZipFile(archive) as bundle:
        dataset = bundle.read(DATA_FILE)
        citation = bundle.read(citation_file)

    if sha256(dataset).hexdigest() != DATA_SHA256:
        raise ValueError("O ARFF baixado difere da versão registrada no projeto.")

    directory.mkdir(parents=True, exist_ok=True)
    data_path = directory / DATA_FILE
    if data_path.exists() and sha256(data_path.read_bytes()).hexdigest() != DATA_SHA256:
        raise FileExistsError(f"Já existe um ARFF diferente em {data_path}.")

    (directory / citation_file).write_bytes(citation)
    if not data_path.exists():
        data_path.write_bytes(dataset)
    return data_path


def load_rice(path: Path = DEFAULT_DATA) -> pd.DataFrame:
    """Carrega as medidas e os rótulos, preservando a ordem do ARFF."""
    with path.open(encoding="utf-8-sig") as stream:
        records, metadata = arff.loadarff(stream)

    if set(metadata.names()) != set(FEATURES) | {TARGET}:
        raise ValueError("Colunas do ARFF não correspondem ao esquema de Rice.")
    if any(metadata[column][0] != "numeric" for column in FEATURES):
        raise ValueError("Os sete atributos de entrada devem ser numéricos.")
    if metadata[TARGET][0] != "nominal":
        raise ValueError("A coluna Class deve ser nominal.")

    frame = pd.DataFrame.from_records(records).loc[:, [*FEATURES, TARGET]]
    frame[TARGET] = frame[TARGET].str.decode("ascii")
    if frame[TARGET].isna().any() or set(frame[TARGET]) != set(CLASSES):
        raise ValueError("A coluna Class deve conter somente Cammeo e Osmancik.")
    frame.index.name = "row_id"
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Baixa e confere a base Rice do UCI.")
    parser.add_argument("--destino", type=Path, default=DEFAULT_DATA.parent)
    args = parser.parse_args()
    path = download_rice(args.destino)
    frame = load_rice(path)
    print(f"{path}: {len(frame)} registros e {len(FEATURES)} atributos de entrada.")


if __name__ == "__main__":
    main()

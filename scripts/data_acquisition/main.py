"""Download the pinned Telco Customer Churn dataset version from Kaggle."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "raw"
DATASET_HANDLE = "blastchar/telco-customer-churn/versions/1"
DATASET_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def sha256(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    login: bool = False,
) -> Path:
    """Download the dataset and copy its CSV into ``output_dir``.

    KaggleHub uses locally configured credentials when the dataset requires
    authentication. Set ``login=True`` when running this function from a
    terminal to be prompted for a Kaggle API token.
    """
    try:
        import kagglehub
    except ImportError as error:
        raise RuntimeError(
            "Falta kagglehub. Instálalo con `python -m pip install -e \".[download]\"`."
        ) from error

    if login:
        kagglehub.login()

    downloaded_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
    if downloaded_path.is_file():
        candidates = [downloaded_path] if downloaded_path.name == DATASET_FILENAME else []
    else:
        candidates = list(downloaded_path.rglob(DATASET_FILENAME))

    if len(candidates) != 1:
        found = sorted(path.name for path in downloaded_path.rglob("*.csv")) if downloaded_path.is_dir() else []
        raise FileNotFoundError(
            f"Se esperaba {DATASET_FILENAME} en {downloaded_path}; CSV encontrados: {found}"
        )

    source_file = candidates[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / DATASET_FILENAME

    if destination.exists():
        if sha256(destination) == sha256(source_file):
            print(f"El CSV ya existe y coincide con Kaggle: {destination}")
            return destination
        raise FileExistsError(
            f"Ya existe {destination} con contenido diferente. Revísalo o muévelo antes de reemplazarlo."
        )

    shutil.copy2(source_file, destination)
    print(f"Dataset Kaggle {DATASET_HANDLE} descargado en: {destination}")
    return destination


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Carpeta donde se guardará el CSV (por defecto: data/raw).",
    )
    parser.add_argument(
        "--login",
        action="store_true",
        help="Solicita el token de Kaggle de forma interactiva antes de descargar.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Path:
    args = parse_args(argv)
    return download_dataset(args.output_dir, login=args.login)


if __name__ == "__main__":
    main()

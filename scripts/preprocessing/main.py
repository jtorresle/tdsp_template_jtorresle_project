"""Clean the Telco Customer Churn CSV and create a stratified train/test split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "processed"
TARGET = "Churn"
ID_COLUMN = "customerID"
TEST_SIZE = 0.20
RANDOM_STATE = 42

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

CATEGORICAL_VALUES = {
    "gender": {"Female", "Male"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
    TARGET: {"Yes", "No"},
}


def sha256(path: Path) -> str:
    """Return a SHA-256 checksum without loading the whole file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stratified_split(
    frame: pd.DataFrame,
    target: str = TARGET,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows by class with a fixed seed, preserving each class proportion."""
    if not 0 < test_size < 1:
        raise ValueError("test_size debe estar entre 0 y 1.")

    rng = np.random.default_rng(random_state)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for _, group in frame.groupby(target, sort=True):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        n_test = int(round(len(indices) * test_size))
        if n_test == 0 or n_test == len(indices):
            raise ValueError("Cada clase debe tener filas suficientes para dividirse.")
        test_indices.extend(indices[:n_test].tolist())
        train_indices.extend(indices[n_test:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    train = frame.loc[train_indices].reset_index(drop=True)
    test = frame.loc[test_indices].reset_index(drop=True)
    return train, test


def prepare_data(input_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate source columns, normalize types and handle known blank charges."""
    if not input_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el CSV de entrada: {input_path}\n"
            "Descárgalo desde Kaggle usando el notebook del charter."
        )

    frame = pd.read_csv(input_path, dtype={ID_COLUMN: "string", "TotalCharges": "string"})
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(frame.columns))
    extra_columns = sorted(set(frame.columns) - set(EXPECTED_COLUMNS))
    if missing_columns or extra_columns:
        raise ValueError(
            f"Esquema inesperado. Faltan columnas: {missing_columns}; "
            f"columnas adicionales: {extra_columns}."
        )
    frame = frame[EXPECTED_COLUMNS].copy()

    missing_before: dict[str, int] = {}
    for column in frame.columns:
        values = frame[column]
        missing_mask = values.isna()
        if pd.api.types.is_string_dtype(values.dtype) or pd.api.types.is_object_dtype(values.dtype):
            blank_mask = values.astype("string").str.strip().eq("").fillna(False)
            missing_mask = missing_mask | blank_mask
        missing_before[column] = int(missing_mask.sum())
    frame[ID_COLUMN] = frame[ID_COLUMN].astype("string").str.strip()
    if frame[ID_COLUMN].isna().any() or frame[ID_COLUMN].eq("").any():
        raise ValueError("Hay identificadores customerID vacíos.")
    duplicate_ids = int(frame[ID_COLUMN].duplicated().sum())
    if duplicate_ids:
        raise ValueError(f"Se encontraron {duplicate_ids} customerID duplicados.")

    for column in CATEGORICAL_VALUES:
        frame[column] = frame[column].astype("string").str.strip()
        if frame[column].isna().any():
            raise ValueError(f"La columna {column} contiene valores faltantes.")
        observed = set(frame[column].dropna().unique())
        unexpected = sorted(observed - CATEGORICAL_VALUES[column])
        if unexpected:
            raise ValueError(f"Valores inesperados en {column}: {unexpected}")

    frame["SeniorCitizen"] = pd.to_numeric(frame["SeniorCitizen"], errors="raise")
    if not set(frame["SeniorCitizen"].unique()).issubset({0, 1}):
        raise ValueError("SeniorCitizen solo puede tomar los valores 0 y 1.")
    frame["SeniorCitizen"] = frame["SeniorCitizen"].astype("int8")

    frame["tenure"] = pd.to_numeric(frame["tenure"], errors="raise")
    if frame["tenure"].isna().any() or not frame["tenure"].between(0, 72).all():
        raise ValueError("tenure debe ser un entero entre 0 y 72 meses.")
    if not np.equal(frame["tenure"], np.floor(frame["tenure"])).all():
        raise ValueError("tenure debe contener valores enteros.")
    frame["tenure"] = frame["tenure"].astype("int16")

    frame["MonthlyCharges"] = pd.to_numeric(frame["MonthlyCharges"], errors="raise")
    if frame["MonthlyCharges"].isna().any() or frame["MonthlyCharges"].lt(0).any():
        raise ValueError("MonthlyCharges contiene valores faltantes o negativos.")

    total_text = frame["TotalCharges"].astype("string").str.strip()
    blank_total = total_text.isna() | total_text.eq("")
    total_numeric = pd.to_numeric(total_text.mask(blank_total), errors="coerce")
    invalid_total = (~blank_total) & total_numeric.isna()
    if invalid_total.any():
        raise ValueError("TotalCharges contiene valores no numéricos distintos de vacío.")
    if total_numeric[~blank_total].lt(0).any():
        raise ValueError("TotalCharges no puede ser negativo.")
    if (blank_total & frame["tenure"].ne(0)).any():
        raise ValueError(
            "Hay TotalCharges vacío para clientes con tenure distinto de cero; "
            "revísalo antes de imputar."
        )

    # En la fuente inspeccionada, los valores vacíos de TotalCharges solo ocurren
    # cuando tenure = 0; se representan como cero cargos acumulados.
    imputed_total_charges = int(blank_total.sum())
    frame["TotalCharges"] = total_numeric.fillna(0.0).astype("float64")
    frame["MonthlyCharges"] = frame["MonthlyCharges"].astype("float64")

    if frame.isna().any().any():
        remaining = frame.isna().sum()
        raise ValueError(f"Quedaron valores faltantes después de la preparación: {remaining[remaining > 0].to_dict()}")

    quality = {
        "source_file": input_path.name,
        "source_sha256": sha256(input_path),
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "column_names": list(frame.columns),
        "duplicate_customer_ids": duplicate_ids,
        "missing_before_by_column": {
            column: count for column, count in missing_before.items() if count
        },
        "missing_after_by_column": {
            column: int(count)
            for column, count in frame.isna().sum().items()
            if count
        },
        "total_charges_blank_imputed_to_zero": imputed_total_charges,
        "imputation_rule": "TotalCharges vacío se lleva a 0 únicamente cuando tenure = 0.",
        "target_distribution": {
            str(value): int(count) for value, count in frame[TARGET].value_counts().items()
        },
    }
    return frame, quality


def save_outputs(
    cleaned: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    quality: dict[str, Any],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Path]:
    """Persist processed tables and the reproducibility/quality report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "cleaned": output_dir / "telco_customer_churn.csv",
        "train": output_dir / "train.csv",
        "test": output_dir / "test.csv",
        "quality": output_dir / "quality_report.json",
    }
    cleaned.to_csv(paths["cleaned"], index=False)
    train.to_csv(paths["train"], index=False)
    test.to_csv(paths["test"], index=False)

    quality = dict(quality)
    quality["split"] = {
        "strategy": "estratificada por Churn",
        "test_size": test_size,
        "random_state": random_state,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_target_distribution": {
            str(value): int(count) for value, count in train[TARGET].value_counts().items()
        },
        "test_target_distribution": {
            str(value): int(count) for value, count in test[TARGET].value_counts().items()
        },
    }
    paths["quality"].write_text(
        json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return paths


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Ruta al CSV original.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Carpeta donde se escribirán el conjunto limpio y las particiones.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cleaned, quality = prepare_data(args.input)
    train, test = stratified_split(cleaned)
    paths = save_outputs(cleaned, train, test, quality, args.output_dir)

    print(f"Datos limpios: {paths['cleaned']} ({len(cleaned):,} filas)")
    print(f"Entrenamiento: {paths['train']} ({len(train):,} filas)")
    print(f"Prueba: {paths['test']} ({len(test):,} filas)")
    print(f"Informe de calidad: {paths['quality']}")


if __name__ == "__main__":
    main()

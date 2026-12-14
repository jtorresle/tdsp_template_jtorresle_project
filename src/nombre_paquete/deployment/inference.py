"""Load a trained model bundle and score one or more prepared customer rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from nombre_paquete.features.engineering import MODEL_FEATURES


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """Load and validate the serialized model bundle produced by training."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"No se encontró el artefacto del modelo: {model_path}")

    bundle = joblib.load(model_path)
    required = {"pipeline", "decision_threshold", "model_name", "target_mapping"}
    missing = sorted(required - set(bundle))
    if missing:
        raise ValueError(f"El artefacto no incluye los campos requeridos: {missing}")
    if not 0 <= float(bundle["decision_threshold"]) <= 1:
        raise ValueError("El umbral de decisión del artefacto debe estar entre 0 y 1.")
    return bundle


def score_customers(bundle: dict[str, Any], features: pd.DataFrame) -> pd.DataFrame:
    """Return model score and threshold-based label without persisting input rows."""
    missing = sorted(set(MODEL_FEATURES) - set(features.columns))
    if missing:
        raise ValueError(f"Faltan predictores requeridos: {missing}")
    if features[MODEL_FEATURES].isna().any().any():
        raise ValueError("Completa todos los predictores antes de solicitar una predicción.")

    pipeline = bundle["pipeline"]
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError("El modelo cargado no contiene la clase positiva Churn=Yes.")
    positive_position = classes.index(1)
    scores = pipeline.predict_proba(features[MODEL_FEATURES])[:, positive_position]
    threshold = float(bundle["decision_threshold"])

    result = pd.DataFrame(index=features.index)
    result["churn_score"] = scores.astype(float)
    predictions = pd.Series((scores >= threshold).astype(int), index=features.index)
    result["predicted_churn"] = predictions.map({0: "No", 1: "Yes"})
    result["threshold"] = threshold
    return result

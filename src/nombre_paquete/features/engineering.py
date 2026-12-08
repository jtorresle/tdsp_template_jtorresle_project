"""Leakage-safe feature preparation and selection for Telco Customer Churn."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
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
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
SELECTION_METHODS = {"none", "anova_f_top15", "l1_logistic"}


def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate the schema, exclude the ID, and encode the target as 0/1.

    Predictor missing values are left for the fold-fitted pipeline imputers.
    """
    required = {ID_COLUMN, TARGET, *MODEL_FEATURES}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Faltan columnas requeridas para modelar: {missing}")

    unexpected_target_values = sorted(set(frame[TARGET].dropna().unique()) - {"Yes", "No"})
    if unexpected_target_values or frame[TARGET].isna().any():
        raise ValueError(
            "Churn debe contener únicamente 'Yes' y 'No'; "
            f"valores inesperados: {unexpected_target_values}."
        )

    X = frame[MODEL_FEATURES].copy()
    y = frame[TARGET].map({"No": 0, "Yes": 1}).astype("int8")
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Encode categories and scale numeric values inside each training fold."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_selector(method: str):
    """Create a filter or embedded selector to be fitted only on training rows."""
    if method not in SELECTION_METHODS:
        raise ValueError(
            f"Método de selección '{method}' no reconocido. "
            f"Opciones: {sorted(SELECTION_METHODS)}"
        )
    if method == "none":
        return None
    if method == "anova_f_top15":
        # F-statistics rank each transformed feature independently; k is capped
        # at fit time by SelectKBest when the encoded feature count is smaller.
        return SelectKBest(score_func=f_classif, k=15)
    version = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
    penalty_config = {"l1_ratio": 1.0} if version >= (1, 8) else {"penalty": "l1"}
    return SelectFromModel(
        estimator=LogisticRegression(
            C=0.1,
            class_weight="balanced",
            solver="liblinear",
            max_iter=5000,
            random_state=RANDOM_STATE,
            **penalty_config,
        ),
        threshold=1e-5,
    )


def build_model_pipeline(selection: str, estimator) -> Pipeline:
    """Build a complete pipeline so preprocessing and selection cannot leak folds."""
    steps = [("preprocessor", build_preprocessor())]
    selector = build_selector(selection)
    if selector is not None:
        steps.append(("selector", selector))
    steps.append(("classifier", estimator))
    return Pipeline(steps=steps)


def get_selected_feature_names(pipeline: Pipeline) -> list[str]:
    """Return transformed feature names retained by a fitted pipeline."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    selector = pipeline.named_steps.get("selector")
    if selector is not None:
        support = selector.get_support()
        names = [name for name, keep in zip(names, support) if keep]
    return names

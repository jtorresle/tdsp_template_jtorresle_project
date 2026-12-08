"""Candidate model definitions and reproducible stratified cross-validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from nombre_paquete.evaluation.metrics import calculate_metrics
from nombre_paquete.features.engineering import RANDOM_STATE, build_model_pipeline


def build_candidate_models() -> dict[str, Any]:
    """Return the naive reference and model candidates with fixed parameters."""
    return {
        "dummy_majority": build_model_pipeline(
            "none", DummyClassifier(strategy="most_frequent")
        ),
        "logistic_all": build_model_pipeline(
            "none",
            LogisticRegression(
                C=1.0,
                class_weight=None,
                solver="liblinear",
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),
        ),
        "logistic_balanced_all": build_model_pipeline(
            "none",
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="liblinear",
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),
        ),
        "logistic_anova_top15": build_model_pipeline(
            "anova_f_top15",
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="liblinear",
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),
        ),
        "logistic_l1_selection": build_model_pipeline(
            "l1_logistic",
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="liblinear",
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),
        ),
        "random_forest": build_model_pipeline(
            "none",
            RandomForestClassifier(
                n_estimators=300,
                max_features="sqrt",
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    }


MODEL_LABELS = {
    "dummy_majority": "Referencia ingenua: clase mayoritaria",
    "logistic_all": "Regresión logística: todas las variables",
    "logistic_balanced_all": "Regresión logística balanceada: todas las variables",
    "logistic_anova_top15": "Regresión logística balanceada + ANOVA F (15 variables)",
    "logistic_l1_selection": "Regresión logística balanceada + selección L1",
    "random_forest": "Random Forest balanceado: todas las variables",
}


def cross_validate_candidates(
    X: pd.DataFrame,
    y: pd.Series,
    folds: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Evaluate candidates using fold-wise OOF scores, without touching the test set."""
    class_counts = y.value_counts()
    if len(class_counts) != 2 or int(class_counts.min()) < folds:
        raise ValueError(
            f"Se requieren al menos {folds} ejemplos de cada clase para "
            "la validación cruzada estratificada."
        )

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    candidates = build_candidate_models()
    summaries: dict[str, dict] = {}
    oof_scores: dict[str, np.ndarray] = {}

    for name, candidate in candidates.items():
        scores = np.full(len(y), np.nan, dtype=float)
        fold_metrics: list[dict] = []
        for train_indices, validation_indices in cv.split(X, y):
            estimator = clone(candidate)
            estimator.fit(X.iloc[train_indices], y.iloc[train_indices])
            positive_class_position = list(estimator.classes_).index(1)
            fold_scores = estimator.predict_proba(X.iloc[validation_indices])[
                :, positive_class_position
            ]
            scores[validation_indices] = fold_scores
            fold_metrics.append(
                calculate_metrics(
                    y.iloc[validation_indices], fold_scores, threshold=0.5
                )
            )

        if np.isnan(scores).any():
            raise RuntimeError(f"Quedaron predicciones OOF faltantes para {name}.")

        metric_names = [
            "average_precision",
            "roc_auc",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
        ]
        means = {
            metric: float(np.mean([item[metric] for item in fold_metrics]))
            for metric in metric_names
        }
        standard_deviations = {
            metric: float(np.std([item[metric] for item in fold_metrics], ddof=1))
            for metric in metric_names
        }
        pooled_oof = calculate_metrics(y, scores, threshold=0.5)
        summaries[name] = {
            "mean": means,
            "std": standard_deviations,
            "oof": pooled_oof,
            "fold_metrics": fold_metrics,
        }
        oof_scores[name] = scores

    return summaries, oof_scores


def select_best_model(summaries: dict[str, dict]) -> str:
    """Choose the candidate with the highest mean 5-fold Average Precision."""
    return max(
        summaries,
        key=lambda name: (
            summaries[name]["mean"]["average_precision"],
            summaries[name]["mean"]["roc_auc"],
        ),
    )

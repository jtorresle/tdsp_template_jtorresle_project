"""Evaluate the selected Telco churn model once on the reserved test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nombre_paquete.evaluation.metrics import calculate_metrics  # noqa: E402
from nombre_paquete.features.engineering import prepare_features  # noqa: E402
from nombre_paquete.models.experiments import MODEL_LABELS  # noqa: E402


DEFAULT_TEST = ROOT / "data" / "processed" / "test.csv"
DEFAULT_ARTIFACT_DIR = ROOT / "data" / "processed" / "modeling"
DEFAULT_REPORT_DIR = ROOT / "docs" / "modeling"


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def write_final_report(
    bundle: dict,
    reference_metrics: dict,
    metrics_at_half: dict,
    metrics_at_selected: dict,
    test_rows: int,
    report_path: Path,
) -> None:
    model_name = bundle["model_name"]
    cm = metrics_at_selected["confusion_matrix"]
    selected_features = bundle["selected_features"]
    feature_lines = [f"- `{feature}`" for feature in selected_features]
    if not feature_lines:
        feature_lines = ["- El pipeline no aplicó selección explícita de variables."]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Reporte del modelo final",
        "",
        "## Resumen ejecutivo",
        "",
        f"El candidato seleccionado es **{MODEL_LABELS[model_name]}**. Se eligió por el "
        "mayor promedio de PR-AUC en validación cruzada estratificada de cinco pliegues "
        "sobre `train.csv`. La evaluación que sigue se realiza en `test.csv`, que no se "
        "utilizó para ajustar transformaciones, seleccionar el modelo ni elegir el umbral.",
        "",
        f"Con el umbral seleccionado en entrenamiento (**{bundle['decision_threshold']:.4f}**), "
        f"el test contiene {metrics_at_selected['support']['churn']:,} clientes con `Churn=Yes` "
        f"de {test_rows:,}. El PR-AUC (Average Precision) es "
        f"{pct(metrics_at_selected['average_precision'])}; el recall es "
        f"{pct(metrics_at_selected['recall'])} y la precisión es "
        f"{pct(metrics_at_selected['precision'])}.",
        "",
        "## Problema y alcance",
        "",
        "Se resuelve una clasificación binaria de la etiqueta observada `Churn`: `Yes` es la "
        "clase positiva (abandono) y `No` la negativa. El conjunto Telco Customer Churn es "
        "una muestra pública de Kaggle atribuida a IBM Sample Data Sets. Este ejercicio mide "
        "asociación predictiva en los datos; no estima causalidad ni valida una campaña de "
        "retención o el desempeño en clientes actuales de una empresa.",
        "",
        "`customerID` se mantiene fuera de los predictores. La partición de prueba conserva "
        "la estratificación 80/20 definida durante el preprocesamiento (semilla 42).",
        "",
        "## Descripción del modelo y extracción de características",
        "",
        f"La receta elegida es `{model_name}`. El preprocesador imputa numéricas con mediana "
        "y categóricas con moda, escala numéricas con `StandardScaler` y convierte las "
        "categorías a indicadores mediante `OneHotEncoder(handle_unknown='ignore')`. "
        "Cuando corresponde, la selección se hace dentro del mismo pipeline con ANOVA F o "
        "regresión logística L1. En inferencia se reutiliza el preprocesador ajustado con "
        "todo el entrenamiento.",
        "",
        f"Se conservaron **{len(selected_features)} variables transformadas** en el ajuste final:",
        "",
        *feature_lines,
        "",
        "## Evaluación en test",
        "",
        "PR-AUC (Average Precision) y ROC-AUC evalúan el orden de los puntajes y no dependen "
        "del umbral. Las demás métricas de la tabla dependen del umbral indicado.",
        "",
        "| Umbral | PR-AUC | ROC-AUC | Accuracy | Balanced accuracy | Precisión | Recall | F1 | TN | FP | FN | TP |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| 0.5000 (referencia) | "
        + " | ".join(
            [
                pct(metrics_at_half["average_precision"]),
                pct(metrics_at_half["roc_auc"]),
                pct(metrics_at_half["accuracy"]),
                pct(metrics_at_half["balanced_accuracy"]),
                pct(metrics_at_half["precision"]),
                pct(metrics_at_half["recall"]),
                pct(metrics_at_half["f1"]),
                *[str(metrics_at_half["confusion_matrix"][key]) for key in ("tn", "fp", "fn", "tp")],
            ]
        )
        + " |",
        f"| {bundle['decision_threshold']:.4f} (F1 seleccionado con OOF de train) | "
        + " | ".join(
            [
                pct(metrics_at_selected["average_precision"]),
                pct(metrics_at_selected["roc_auc"]),
                pct(metrics_at_selected["accuracy"]),
                pct(metrics_at_selected["balanced_accuracy"]),
                pct(metrics_at_selected["precision"]),
                pct(metrics_at_selected["recall"]),
                pct(metrics_at_selected["f1"]),
                *[str(cm[key]) for key in ("tn", "fp", "fn", "tp")],
            ]
        )
        + " |",
        "",
        "### Comparación con el clasificador de referencia en el mismo test",
        "",
        "La referencia predice siempre la clase mayoritaria observada en entrenamiento "
        f"(`{bundle['majority_class_label']}`). Ambos modelos se evaluaron sobre las mismas "
        "filas de prueba; para la referencia, el umbral `0.50` equivale a predecir esa clase.",
        "",
        "| Modelo | PR-AUC | ROC-AUC | Accuracy | Balanced accuracy | Precisión | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| Referencia: clase mayoritaria | "
        + " | ".join(
            pct(reference_metrics[key])
            for key in (
                "average_precision", "roc_auc", "accuracy", "balanced_accuracy",
                "precision", "recall", "f1"
            )
        )
        + " |",
        "| Modelo final (umbral elegido con train) | "
        + " | ".join(
            pct(metrics_at_selected[key])
            for key in (
                "average_precision", "roc_auc", "accuracy", "balanced_accuracy",
                "precision", "recall", "f1"
            )
        )
        + " |",
        "",
        "La mejora de PR-AUC del modelo final frente a la referencia en este test es "
        f"{100 * (metrics_at_selected['average_precision'] - reference_metrics['average_precision']):.2f} "
        "puntos porcentuales. No se interpreta como garantía de rendimiento en otra población.",
        "",
        "La matriz de confusión y la curva Precision-Recall se guardan junto a este reporte:",
        "",
        "![Matriz de confusión en test](figures/confusion_matrix_final.png)",
        "",
        "![Curva Precision-Recall en test](figures/precision_recall_final.png)",
        "",
        "## Interpretación, limitaciones y recomendaciones",
        "",
        "El umbral se eligió para maximizar F1 en predicciones out-of-fold del entrenamiento; "
        "no se ajustó mirando `test.csv`. Equilibrar precisión y recall mediante F1 es una "
        "decisión académica, pues no hay costos de falsos positivos/falsos negativos ni "
        "capacidad de contacto definidos por un negocio. Los puntajes no se calibraron y no "
        "deben leerse como riesgos individuales exactos.",
        "",
        "El conjunto es una muestra de corte transversal sin un origen temporal explícito para "
        "cada predictor. Por ello, la evaluación no representa una validación prospectiva. "
        "Antes de cualquier uso externo habría que comprobar la calidad de los datos actuales, "
        "definir costos y capacidad operativa, validar calibración y estabilidad temporal, y "
        "evaluar sesgos y generalización con datos pertinentes. No se recomienda usar este "
        "prototipo para tomar decisiones reales sobre clientes.",
        "",
        "## Reproducción",
        "",
        "```bash",
        "python scripts/training/main.py",
        "python scripts/evaluation/main.py",
        "```",
        "",
        "El resumen de métricas queda en `data/processed/modeling/final_metrics.json`; "
        "los artefactos locales están excluidos de Git.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation(
    test_path: Path = DEFAULT_TEST,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
) -> dict:
    """Load the saved training bundle and evaluate it once on the reserved test split."""
    test_path = Path(test_path)
    artifact_dir = Path(artifact_dir)
    report_dir = Path(report_dir)
    artifact_path = artifact_dir / "final_model.joblib"
    if not test_path.is_file():
        raise FileNotFoundError(
            f"No se encontró {test_path}. Primero ejecuta scripts/preprocessing/main.py."
        )
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"No se encontró {artifact_path}. Primero ejecuta scripts/training/main.py."
        )

    frame = pd.read_csv(test_path, dtype={"customerID": "string"})
    X, y = prepare_features(frame)
    bundle = joblib.load(artifact_path)
    pipeline = bundle["pipeline"]
    positive_position = list(pipeline.classes_).index(1)
    y_score = pipeline.predict_proba(X)[:, positive_position]
    reference_score = np.full(len(y), bundle["majority_class"], dtype=float)
    reference_metrics = calculate_metrics(y, reference_score, threshold=0.5)
    metrics_at_half = calculate_metrics(y, y_score, threshold=0.5)
    metrics_at_selected = calculate_metrics(
        y, y_score, threshold=bundle["decision_threshold"]
    )

    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (y_score >= bundle["decision_threshold"]).astype(int)
    matrix = confusion_matrix(y, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(5.5, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_title(f"Matriz de confusión · umbral {bundle['decision_threshold']:.3f}")
    axis.set_xlabel("Predicción")
    axis.set_ylabel("Valor observado")
    axis.set_xticks([0, 1], labels=["No churn", "Churn"])
    axis.set_yticks([0, 1], labels=["No churn", "Churn"])
    midpoint = matrix.max() / 2 if matrix.size else 0
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > midpoint else "black",
                fontsize=12,
            )
    figure.colorbar(image, ax=axis, label="Número de clientes")
    figure.tight_layout()
    figure.savefig(figures_dir / "confusion_matrix_final.png", dpi=160)
    plt.close(figure)

    precision, recall, _ = precision_recall_curve(y, y_score)
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    axis.plot(recall, precision, color="#1f77b4", linewidth=2, label="Modelo final")
    prevalence = float(y.mean())
    axis.axhline(
        prevalence,
        color="#777777",
        linestyle="--",
        label=f"Referencia aleatoria ({prevalence:.1%})",
    )
    axis.set_title("Curva Precision-Recall en test")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precisión")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(figures_dir / "precision_recall_final.png", dpi=160)
    plt.close(figure)

    result = {
        "test_rows": int(len(frame)),
        "test_target_distribution": {
            "No": int((y == 0).sum()),
            "Yes": int((y == 1).sum()),
        },
        "selected_model": bundle["model_name"],
        "selected_model_label": MODEL_LABELS[bundle["model_name"]],
        "decision_threshold": float(bundle["decision_threshold"]),
        "threshold_selection_metric": bundle["threshold_selection_metric"],
        "reference_model": {
            "name": "DummyClassifier(strategy='most_frequent')",
            "majority_class": bundle["majority_class_label"],
            "metrics_at_0_5": reference_metrics,
        },
        "metrics_at_0_5": metrics_at_half,
        "metrics_at_selected_threshold": metrics_at_selected,
    }
    metrics_path = artifact_dir / "final_metrics.json"
    metrics_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_path = report_dir / "model_report.md"
    write_final_report(
        bundle, reference_metrics, metrics_at_half, metrics_at_selected, len(frame), report_path
    )
    return {"metrics": result, "metrics_path": metrics_path, "report_path": report_path}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST, help="CSV de prueba reservado.")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = run_evaluation(args.test, args.artifact_dir, args.report_dir)
    metrics = result["metrics"]["metrics_at_selected_threshold"]
    print(f"PR-AUC (Average Precision): {metrics['average_precision']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"Precisión: {metrics['precision']:.4f}; recall: {metrics['recall']:.4f}; F1: {metrics['f1']:.4f}")
    print(f"Reporte final: {result['report_path']}")
    print(f"Métricas: {result['metrics_path']}")


if __name__ == "__main__":
    main()

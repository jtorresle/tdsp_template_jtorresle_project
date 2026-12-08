"""Compare baseline classifiers and fit the selected Telco churn model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import joblib
import pandas as pd
from sklearn.base import clone


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nombre_paquete.evaluation.metrics import select_threshold_by_f1  # noqa: E402
from nombre_paquete.features.engineering import (  # noqa: E402
    RANDOM_STATE,
    get_selected_feature_names,
    prepare_features,
)
from nombre_paquete.models.experiments import (  # noqa: E402
    MODEL_LABELS,
    build_candidate_models,
    cross_validate_candidates,
    select_best_model,
)


DEFAULT_TRAIN = ROOT / "data" / "processed" / "train.csv"
DEFAULT_ARTIFACT_DIR = ROOT / "data" / "processed" / "modeling"
DEFAULT_REPORT_DIR = ROOT / "docs" / "modeling"
SELECTION_LABELS = {
    "dummy_majority": "Sin selección; referencia por clase mayoritaria",
    "logistic_all": "Codificación one-hot y escalado numérico; sin selección",
    "logistic_balanced_all": "Codificación one-hot y escalado numérico; sin selección",
    "logistic_anova_top15": "Filtro univariado ANOVA F; conserva hasta 15 variables transformadas",
    "logistic_l1_selection": "Selección embebida mediante regresión logística con regularización L1",
    "random_forest": "Codificación one-hot y escalado numérico; sin selección",
}


def percent(value: float, standard_deviation: float | None = None) -> str:
    mean_text = f"{value * 100:.2f}%"
    if standard_deviation is None:
        return mean_text
    return f"{mean_text} ± {standard_deviation * 100:.2f}%"


def write_baseline_report(
    summaries: dict,
    selected_model: str,
    threshold: float,
    threshold_f1: float,
    selected_feature_count: int,
    train_rows: int,
    class_counts: dict[str, int],
    report_path: Path,
) -> None:
    """Write the reproducible cross-validation comparison as Markdown."""
    ordered = sorted(
        summaries,
        key=lambda name: summaries[name]["mean"]["average_precision"],
        reverse=True,
    )
    table_rows = []
    for name in ordered:
        mean = summaries[name]["mean"]
        std = summaries[name]["std"]
        cells = [
            MODEL_LABELS[name],
            percent(mean["average_precision"], std["average_precision"]),
            percent(mean["roc_auc"], std["roc_auc"]),
            percent(mean["precision"], std["precision"]),
            percent(mean["recall"], std["recall"]),
            percent(mean["f1"], std["f1"]),
            percent(mean["accuracy"], std["accuracy"]),
        ]
        table_rows.append("| " + " | ".join(cells) + " |")

    selected = summaries[selected_model]
    selected_oof = selected["oof"]
    lines = [
        "# Reporte de modelos baseline",
        "",
        "## Objetivo y variable objetivo",
        "",
        "Se compara la capacidad de ordenar clientes según su etiqueta observada `Churn`; "
        "la clase positiva es `Yes` (abandono) y la negativa es `No`. `customerID` se "
        "excluye de las variables de entrada.",
        "",
        "La referencia ingenua predice siempre la clase mayoritaria. Los modelos candidatos "
        "se comparan con validación cruzada estratificada de cinco particiones dentro de "
        "`train.csv` (" + f"{train_rows:,}" + " filas; semilla 42). `test.csv` no se usa "
        "en esta etapa.",
        "",
        f"Distribución de entrenamiento: {class_counts['No']:,} clientes `No` y "
        f"{class_counts['Yes']:,} clientes `Yes`.",
        "",
        "## Extracción y preparación de características",
        "",
        "Las transformaciones viven dentro de cada `Pipeline`, por lo que la imputación, "
        "el escalado, la codificación y la selección se ajustan únicamente con el pliegue "
        "de entrenamiento correspondiente.",
        "",
        "| Etapa | Implementación | Justificación |",
        "| --- | --- | --- |",
        "| Variables numéricas | Imputación por mediana y `StandardScaler` | Pone las magnitudes numéricas en una escala comparable; la imputación es una protección si una futura entrada trae faltantes. |",
        "| Variables categóricas | Imputación por moda y `OneHotEncoder(handle_unknown='ignore')` | Evita imponer un orden artificial y permite categorías nuevas en inferencia. |",
        "| Filtro | `SelectKBest(f_classif, k=15)` | Selecciona variables transformadas con mayor asociación univariada según ANOVA F. |",
        "| Método embebido | `SelectFromModel` con regresión logística L1 | Conserva variables con coeficientes no nulos tras regularización L1. |",
        "",
        "El código está en `src/nombre_paquete/features/engineering.py`. Los selectores "
        "ANOVA F y L1 son alternativas comparadas dentro de validación cruzada; no se "
        "calculan antes de separar los pliegues.",
        "",
        "## Comparación de modelos",
        "",
        "Las métricas de la tabla son el promedio y la desviación estándar entre los cinco "
        "pliegues. Las métricas dependientes del umbral usan `0.50`. PR-AUC se reporta como "
        "Average Precision; es la métrica primaria por el desbalance observado de clases.",
        "",
        "| Modelo | PR-AUC | ROC-AUC | Precisión | Recall | F1 | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *table_rows,
        "",
        "### Configuración de los candidatos",
        "",
        "| Modelo | Configuración principal |",
        "| --- | --- |",
        "| Referencia ingenua | `DummyClassifier(strategy='most_frequent')`; predice la clase mayoritaria. |",
        "| Regresión logística sin balanceo | `C=1.0`, `solver='liblinear'`, todas las variables transformadas. |",
        "| Regresión logística balanceada | `class_weight='balanced'`, `C=1.0`, `solver='liblinear'`. |",
        "| Regresión logística + ANOVA F | Selecciona 15 variables transformadas; clasificador balanceado con `C=1.0`. |",
        "| Regresión logística + selección L1 | Selector logístico con `C=0.1`; clasificador balanceado con `C=1.0`. |",
        "| Random Forest balanceado | 300 árboles, `max_features='sqrt'`, `min_samples_leaf=5`, `class_weight='balanced_subsample'`. |",
        "",
        "## Candidato seleccionado",
        "",
        f"Se selecciona **{MODEL_LABELS[selected_model]}** por obtener el mayor PR-AUC "
        "promedio en validación cruzada. Su PR-AUC OOF agrupado es "
        f"{percent(selected_oof['average_precision'])} y su ROC-AUC OOF es "
        f"{percent(selected_oof['roc_auc'])}.",
        "",
        f"Para construir las etiquetas de decisión se seleccionó el umbral **{threshold:.4f}** "
        f"que maximiza F1 ({percent(threshold_f1)}) sobre las predicciones out-of-fold "
        "del conjunto de entrenamiento. En caso de empate se conserva el umbral más alto. "
        "Esta selección no utiliza el conjunto de prueba.",
        "",
        "| Característica del modelo seleccionado | Detalle |",
        "| --- | --- |",
        f"| Método de extracción | {SELECTION_LABELS[selected_model]} |",
        f"| Variables transformadas retenidas al ajustar todo `train.csv` | {selected_feature_count} |",
        "| Criterio de selección de modelo | Mayor promedio de PR-AUC en 5-fold CV; desempate por ROC-AUC. |",
        "",
        "## Interpretación y limitaciones",
        "",
        "La comparación estima el rendimiento sobre pliegues del mismo conjunto de muestra. "
        "Como se selecciona el candidato usando estas métricas, el resultado de validación "
        "puede ser optimista; la comprobación final se realiza una sola vez en el test "
        "estratificado reservado. El umbral optimiza F1, no costos reales de retención. "
        "Los puntajes no se consideran probabilidades calibradas ni evidencia causal, y "
        "el conjunto de muestra no demuestra generalización a una empresa actual.",
        "",
        "## Reproducción",
        "",
        "```bash",
        "python scripts/training/main.py",
        "```",
        "",
        "El script guarda el artefacto y las métricas de validación en `data/processed/modeling/` "
        "(carpeta excluida de Git) y genera este reporte.",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_training(
    train_path: Path = DEFAULT_TRAIN,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    folds: int = 5,
) -> dict:
    """Cross-validate candidates, fit the winner on train, and persist its bundle."""
    train_path = Path(train_path)
    artifact_dir = Path(artifact_dir)
    report_dir = Path(report_dir)
    if not train_path.is_file():
        raise FileNotFoundError(
            f"No se encontró {train_path}. Primero ejecuta scripts/preprocessing/main.py."
        )

    frame = pd.read_csv(train_path, dtype={"customerID": "string"})
    X, y = prepare_features(frame)
    summaries, oof_scores = cross_validate_candidates(X, y, folds=folds)
    selected_model = select_best_model(summaries)
    threshold, threshold_f1 = select_threshold_by_f1(y, oof_scores[selected_model])

    best_pipeline = clone(build_candidate_models()[selected_model])
    best_pipeline.fit(X, y)
    selected_features = get_selected_feature_names(best_pipeline)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "final_model.joblib"
    bundle = {
        "pipeline": best_pipeline,
        "model_name": selected_model,
        "decision_threshold": threshold,
        "threshold_selection_metric": "F1 maximizado con predicciones OOF de train.csv",
        "selected_features": selected_features,
        "feature_count": len(selected_features),
        "target_mapping": {"No": 0, "Yes": 1},
        "majority_class": int(y.value_counts().idxmax()),
        "majority_class_label": "Yes" if int(y.value_counts().idxmax()) == 1 else "No",
        "random_state": RANDOM_STATE,
        "cv_folds": folds,
    }
    joblib.dump(bundle, artifact_path)

    metrics_path = artifact_dir / "baseline_metrics.json"
    metrics_payload = {
        "training_rows": int(len(frame)),
        "training_target_distribution": {
            "No": int((y == 0).sum()),
            "Yes": int((y == 1).sum()),
        },
        "cv_folds": folds,
        "random_state": RANDOM_STATE,
        "primary_metric": "average_precision",
        "selected_model": selected_model,
        "selected_model_label": MODEL_LABELS[selected_model],
        "decision_threshold": threshold,
        "threshold_selection_f1_oof": threshold_f1,
        "selected_features": selected_features,
        "models": summaries,
    }
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path = report_dir / "baseline_models.md"
    write_baseline_report(
        summaries,
        selected_model,
        threshold,
        threshold_f1,
        len(selected_features),
        len(frame),
        {"No": int((y == 0).sum()), "Yes": int((y == 1).sum())},
        report_path,
    )

    return {
        "selected_model": selected_model,
        "selected_model_label": MODEL_LABELS[selected_model],
        "decision_threshold": threshold,
        "threshold_selection_f1_oof": threshold_f1,
        "selected_features": selected_features,
        "artifact_path": artifact_path,
        "metrics_path": metrics_path,
        "report_path": report_path,
        "summaries": summaries,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN, help="CSV de entrenamiento.")
    parser.add_argument(
        "--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR, help="Carpeta para artefactos locales."
    )
    parser.add_argument(
        "--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="Carpeta para reportes versionables."
    )
    parser.add_argument("--folds", type=int, default=5, help="Número de pliegues estratificados.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = run_training(args.train, args.artifact_dir, args.report_dir, args.folds)
    print(f"Modelo seleccionado: {result['selected_model_label']}")
    print(f"Umbral para clasificación: {result['decision_threshold']:.4f}")
    print(f"Variables transformadas retenidas: {len(result['selected_features'])}")
    print(f"Artefacto: {result['artifact_path']}")
    print(f"Reporte baseline: {result['report_path']}")


if __name__ == "__main__":
    main()

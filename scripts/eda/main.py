"""Run exploratory analysis and generate the data summary and figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "processed" / "telco_customer_churn.csv"
DEFAULT_QUALITY = ROOT / "data" / "processed" / "quality_report.json"
DEFAULT_REPORT = ROOT / "docs" / "data" / "data_summary.md"
DEFAULT_FIGURES = ROOT / "docs" / "data" / "figures"
DEFAULT_METRICS = ROOT / "data" / "processed" / "eda_metrics.json"
TARGET = "Churn"
TARGET_ORDER = ["No", "Yes"]
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV limpio de entrada.")
    parser.add_argument("--quality-report", type=Path, default=DEFAULT_QUALITY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    return parser.parse_args(argv)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a small Markdown table without a dependency on tabulate."""
    def clean(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    header_line = "| " + " | ".join(clean(value) for value in headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    row_lines = ["| " + " | ".join(clean(value) for value in row) + " |" for row in rows]
    return "\n".join([header_line, divider, *row_lines])


def save_target_plot(data: pd.DataFrame, output: Path) -> None:
    counts = data[TARGET].value_counts().reindex(TARGET_ORDER, fill_value=0)
    percentages = counts / len(data) * 100
    labels = ["No abandono", "Abandono"]
    colors = ["#4C78A8", "#F58518"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, counts.values, color=colors)
    ax.bar_label(
        bars,
        labels=[f"{count:,}\n{percentage:.1f}%" for count, percentage in zip(counts, percentages)],
        padding=4,
    )
    ax.set_title("Distribución de la variable objetivo")
    ax.set_ylabel("Número de clientes")
    ax.set_ylim(0, max(counts.values) * 1.18)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def save_tenure_plot(data: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.arange(-0.5, 75, 3)
    colors = {"No": "#4C78A8", "Yes": "#F58518"}
    for label in TARGET_ORDER:
        values = data.loc[data[TARGET].eq(label), "tenure"]
        ax.hist(
            values,
            bins=bins,
            density=True,
            alpha=0.58,
            label="Abandonó" if label == "Yes" else "No abandonó",
            color=colors[label],
        )
    ax.set_title("Distribución de antigüedad por estado de abandono")
    ax.set_xlabel("Antigüedad (meses)")
    ax.set_ylabel("Densidad")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def save_monthly_charges_plot(data: pd.DataFrame, output: Path) -> None:
    groups = [data.loc[data[TARGET].eq(label), "MonthlyCharges"] for label in TARGET_ORDER]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    boxes = ax.boxplot(groups, patch_artist=True, showfliers=False)
    for box, color in zip(boxes["boxes"], ["#4C78A8", "#F58518"]):
        box.set_facecolor(color)
        box.set_alpha(0.65)
    ax.set_xticks([1, 2], ["No abandonó", "Abandonó"])
    ax.set_title("Cargos mensuales según estado de abandono")
    ax.set_ylabel("Cargo mensual (unidades de la fuente)")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def churn_by_category(data: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = data.groupby(column, dropna=False)[TARGET].agg(
        clientes="size",
        abandonos=lambda values: int(values.eq("Yes").sum()),
        tasa_abandono=lambda values: float(values.eq("Yes").mean()),
    )
    grouped["tasa_abandono_pct"] = grouped["tasa_abandono"] * 100
    return grouped.reset_index().sort_values("tasa_abandono", ascending=False)


def save_category_churn_plot(
    summary: pd.DataFrame, category_column: str, title: str, output: Path
) -> None:
    ordered = summary.sort_values("tasa_abandono_pct")
    fig, ax = plt.subplots(figsize=(8, max(4, 0.45 * len(ordered))))
    bars = ax.barh(
        ordered[category_column].astype(str),
        ordered["tasa_abandono_pct"],
        color="#E45756",
    )
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_title(title)
    ax.set_xlabel("Clientes con Churn = Yes (%)")
    ax.set_xlim(0, min(100, max(ordered["tasa_abandono_pct"].max() * 1.22, 10)))
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.input.is_file():
        raise FileNotFoundError(
            f"No existe {args.input}. Ejecuta primero scripts/preprocessing/main.py."
        )
    if not args.quality_report.is_file():
        raise FileNotFoundError(
            f"No existe {args.quality_report}. Ejecuta primero scripts/preprocessing/main.py."
        )

    data = pd.read_csv(args.input)
    quality = json.loads(args.quality_report.read_text(encoding="utf-8"))
    if TARGET not in data or data.empty:
        raise ValueError("El CSV limpio debe tener filas y la columna Churn.")
    if set(data[TARGET].dropna().unique()) - set(TARGET_ORDER):
        raise ValueError("La columna Churn contiene clases distintas de Yes/No.")
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)

    figure_files = {
        "target": "churn_distribution.png",
        "tenure": "tenure_by_churn.png",
        "charges": "monthly_charges_by_churn.png",
        "contract": "churn_rate_by_contract.png",
        "internet": "churn_rate_by_internet_service.png",
    }
    save_target_plot(data, args.figures_dir / figure_files["target"])
    save_tenure_plot(data, args.figures_dir / figure_files["tenure"])
    save_monthly_charges_plot(data, args.figures_dir / figure_files["charges"])

    contract_summary = churn_by_category(data, "Contract")
    internet_summary = churn_by_category(data, "InternetService")
    save_category_churn_plot(
        contract_summary,
        "Contract",
        "Tasa observada de abandono por tipo de contrato",
        args.figures_dir / figure_files["contract"],
    )
    save_category_churn_plot(
        internet_summary,
        "InternetService",
        "Tasa observada de abandono por servicio de internet",
        args.figures_dir / figure_files["internet"],
    )

    target_counts = data[TARGET].value_counts().reindex(TARGET_ORDER, fill_value=0)
    target_rows = [
        [
            "Abandonó" if label == "Yes" else "No abandonó",
            f"{int(target_counts[label]):,}",
            f"{target_counts[label] / len(data) * 100:.2f}%",
        ]
        for label in TARGET_ORDER
    ]

    numeric_rows: list[list[str]] = []
    numeric_labels = {
        "tenure": "Antigüedad (meses)",
        "MonthlyCharges": "Cargo mensual",
        "TotalCharges": "Cargos acumulados",
    }
    for column in NUMERIC_COLUMNS:
        series = data[column]
        numeric_rows.append(
            [
                numeric_labels[column],
                f"{series.mean():.2f}",
                f"{series.median():.2f}",
                f"{series.std():.2f}",
                f"{series.min():.2f}–{series.max():.2f}",
            ]
        )

    by_target_rows: list[list[str]] = []
    for label in TARGET_ORDER:
        subset = data.loc[data[TARGET].eq(label)]
        by_target_rows.append(
            [
                "Abandonó" if label == "Yes" else "No abandonó",
                f"{subset['tenure'].median():.1f}",
                f"{subset['MonthlyCharges'].median():.2f}",
                f"{subset['TotalCharges'].median():.2f}",
            ]
        )

    def categorical_rows(summary: pd.DataFrame, column: str) -> list[list[str]]:
        return [
            [
                str(row[column]),
                f"{int(row['clientes']):,}",
                f"{int(row['abandonos']):,}",
                f"{row['tasa_abandono_pct']:.2f}%",
            ]
            for _, row in summary.sort_values(column).iterrows()
        ]

    raw_missing = quality.get("missing_before_by_column", {})
    raw_missing_total = sum(int(value) for value in raw_missing.values())
    processed_missing_total = sum(int(value) for value in quality.get("missing_after_by_column", {}).values())
    class_rates = {label: float(target_counts[label] / len(data)) for label in TARGET_ORDER}
    metrics = {
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "target_counts": {label: int(target_counts[label]) for label in TARGET_ORDER},
        "churn_rate": class_rates["Yes"],
        "raw_missing_total": raw_missing_total,
        "processed_missing_total": processed_missing_total,
        "median_tenure_by_churn": {
            label: float(data.loc[data[TARGET].eq(label), "tenure"].median())
            for label in TARGET_ORDER
        },
        "churn_rate_by_contract": {
            str(row["Contract"]): float(row["tasa_abandono"])
            for _, row in contract_summary.iterrows()
        },
        "churn_rate_by_internet_service": {
            str(row["InternetService"]): float(row["tasa_abandono"])
            for _, row in internet_summary.iterrows()
        },
    }
    args.metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = f"""# Reporte de datos: Telco Customer Churn

## Resumen general de los datos

El archivo limpio tiene **{len(data):,} filas** y **{len(data.columns)} variables** (una fila por cliente). La fuente es el conjunto [Telco Customer Churn de Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), atribuido a IBM Sample Data Sets. El archivo examinado incluye datos demográficos, servicios, condiciones de cuenta y la etiqueta `Churn`.

Las variables numéricas continuas/discretas analizadas son `tenure`, `MonthlyCharges` y `TotalCharges`. `SeniorCitizen` es un indicador binario; las demás columnas son categóricas o identificadoras. `customerID` se conserva para trazabilidad y se excluye de los predictores.

### Distribución de la variable objetivo

{markdown_table(["Clase", "Clientes", "Porcentaje"], target_rows)}

![Distribución de Churn](figures/{figure_files['target']})

## Resumen de calidad de los datos

- El CSV original tenía **{raw_missing_total:,} celdas vacías**, todas en `TotalCharges` ({int(raw_missing.get('TotalCharges', 0)):,} registros). No se encontraron IDs duplicados.
- Los **{int(quality.get('total_charges_blank_imputed_to_zero', 0)):,}** valores vacíos de `TotalCharges` correspondían a clientes con `tenure = 0`; la preparación los convierte a `0.0` bajo esa regla documentada. El archivo preparado queda con **{processed_missing_total:,} valores vacíos**.
- No se eliminaron filas. Se validaron esquema, categorías esperadas, `customerID` únicos y rangos de `SeniorCitizen` y `tenure`.
- El target está desbalanceado: **{class_rates['Yes']:.2%}** de los registros tienen `Churn = Yes`. Por eso, el análisis posterior debe mirar métricas como PR-AUC, recall y precisión además de accuracy.

## Variables individuales

### Resumen numérico

{markdown_table(["Variable", "Media", "Mediana", "Desv. estándar", "Mín.–máx."], numeric_rows)}

![Distribución de antigüedad por churn](figures/{figure_files['tenure']})

![Cargos mensuales por churn](figures/{figure_files['charges']})

### Relaciones observadas con la variable objetivo

Medianas de variables numéricas por etiqueta:

{markdown_table(["Clase", "Mediana de antigüedad (meses)", "Mediana de cargo mensual", "Mediana de cargos acumulados"], by_target_rows)}

Tasa de `Churn = Yes` por contrato:

{markdown_table(["Contrato", "Clientes", "Abandonos", "Tasa observada"], categorical_rows(contract_summary, "Contract"))}

![Tasa de abandono por contrato](figures/{figure_files['contract']})

Tasa de `Churn = Yes` por servicio de internet:

{markdown_table(["Servicio de internet", "Clientes", "Abandonos", "Tasa observada"], categorical_rows(internet_summary, "InternetService"))}

![Tasa de abandono por servicio de internet](figures/{figure_files['internet']})

Estas tasas describen asociaciones dentro de este conjunto; no demuestran que el tipo de contrato o servicio cause el abandono.

## Ranking de variables

No se calcula un ranking de importancia en esta etapa porque todavía no se ha entrenado un modelo. La importancia se estimará y validará durante el modelamiento, usando datos de entrenamiento.

## Relación entre variables explicativas y variable objetivo

En el archivo observado, los clientes con `Churn = Yes` tienen una mediana de antigüedad de {metrics['median_tenure_by_churn']['Yes']:.1f} meses; en `Churn = No` es {metrics['median_tenure_by_churn']['No']:.1f} meses. La tabla y las figuras comparan además cargos y tasas de abandono por contrato y tipo de internet. Son resúmenes descriptivos y no deben interpretarse como efectos causales ni como garantía de desempeño en datos reales.

## Limitaciones

El conjunto es una muestra de corte transversal y no incluye una fecha explícita de predicción ni una secuencia temporal de clientes. Por ello, el problema se plantea como clasificación exploratoria de la etiqueta disponible, no como una predicción validada de abandono en un periodo futuro. La representatividad para una compañía actual no está establecida.

## Reproducción

Desde la raíz del repositorio, ejecutar:

```bash
python -m pip install -e ".[download]"
python scripts/data_acquisition/main.py --login
python scripts/preprocessing/main.py
python scripts/eda/main.py
```

`--login` solo es necesario si Kaggle requiere autenticación; puede omitirse cuando las credenciales ya están configuradas.

Para seguir el flujo celda por celda, también están disponibles `scripts/preprocessing/preprocessing.ipynb` y `scripts/eda/eda.ipynb`.

Las figuras se escriben en `docs/data/figures/`; las tablas y métricas generadas se calculan a partir de `data/processed/telco_customer_churn.csv`.
"""
    args.report.write_text(report, encoding="utf-8")

    print(f"Reporte EDA: {args.report}")
    print(f"Figuras: {args.figures_dir}")
    print(f"Métricas: {args.metrics}")


if __name__ == "__main__":
    main()

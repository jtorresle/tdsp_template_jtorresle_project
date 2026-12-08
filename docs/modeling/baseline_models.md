# Reporte de modelos baseline

## Objetivo y variable objetivo

Se compara la capacidad de ordenar clientes según su etiqueta observada `Churn`; la clase positiva es `Yes` (abandono) y la negativa es `No`. `customerID` se excluye de las variables de entrada.

La referencia ingenua predice siempre la clase mayoritaria. Los modelos candidatos se comparan con validación cruzada estratificada de cinco particiones dentro de `train.csv` (5,634 filas; semilla 42). `test.csv` no se usa en esta etapa.

Distribución de entrenamiento: 4,139 clientes `No` y 1,495 clientes `Yes`.

## Extracción y preparación de características

Las transformaciones viven dentro de cada `Pipeline`, por lo que la imputación, el escalado, la codificación y la selección se ajustan únicamente con el pliegue de entrenamiento correspondiente.

| Etapa | Implementación | Justificación |
| --- | --- | --- |
| Variables numéricas | Imputación por mediana y `StandardScaler` | Pone las magnitudes numéricas en una escala comparable; la imputación es una protección si una futura entrada trae faltantes. |
| Variables categóricas | Imputación por moda y `OneHotEncoder(handle_unknown='ignore')` | Evita imponer un orden artificial y permite categorías nuevas en inferencia. |
| Filtro | `SelectKBest(f_classif, k=15)` | Selecciona variables transformadas con mayor asociación univariada según ANOVA F. |
| Método embebido | `SelectFromModel` con regresión logística L1 | Conserva variables con coeficientes no nulos tras regularización L1. |

El código está en `src/nombre_paquete/features/engineering.py`. Los selectores ANOVA F y L1 son alternativas comparadas dentro de validación cruzada; no se calculan antes de separar los pliegues.

## Comparación de modelos

Las métricas de la tabla son el promedio y la desviación estándar entre los cinco pliegues. Las métricas dependientes del umbral usan `0.50`. PR-AUC se reporta como Average Precision; es la métrica primaria por el desbalance observado de clases.

| Modelo | PR-AUC | ROC-AUC | Precisión | Recall | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest balanceado: todas las variables | 65.35% ± 0.97% | 84.35% ± 0.64% | 55.96% ± 0.39% | 73.11% ± 1.81% | 63.39% ± 0.82% | 77.60% ± 0.30% |
| Regresión logística: todas las variables | 65.13% ± 1.54% | 84.52% ± 0.92% | 65.35% ± 1.38% | 55.45% ± 3.11% | 59.95% ± 1.98% | 80.37% ± 0.64% |
| Regresión logística balanceada + selección L1 | 64.96% ± 1.71% | 84.50% ± 0.95% | 51.52% ± 1.25% | 80.13% ± 3.40% | 62.71% ± 1.84% | 74.72% ± 1.06% |
| Regresión logística balanceada: todas las variables | 64.95% ± 1.66% | 84.50% ± 0.91% | 51.64% ± 0.83% | 79.80% ± 3.56% | 62.68% ± 1.58% | 74.81% ± 0.71% |
| Regresión logística balanceada + ANOVA F (15 variables) | 63.66% ± 0.74% | 83.94% ± 0.82% | 50.42% ± 1.17% | 78.86% ± 3.38% | 61.50% ± 1.83% | 73.82% ± 0.99% |
| Referencia ingenua: clase mayoritaria | 26.54% ± 0.01% | 50.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 73.46% ± 0.01% |

### Configuración de los candidatos

| Modelo | Configuración principal |
| --- | --- |
| Referencia ingenua | `DummyClassifier(strategy='most_frequent')`; predice la clase mayoritaria. |
| Regresión logística sin balanceo | `C=1.0`, `solver='liblinear'`, todas las variables transformadas. |
| Regresión logística balanceada | `class_weight='balanced'`, `C=1.0`, `solver='liblinear'`. |
| Regresión logística + ANOVA F | Selecciona 15 variables transformadas; clasificador balanceado con `C=1.0`. |
| Regresión logística + selección L1 | Selector logístico con `C=0.1`; clasificador balanceado con `C=1.0`. |
| Random Forest balanceado | 300 árboles, `max_features='sqrt'`, `min_samples_leaf=5`, `class_weight='balanced_subsample'`. |

## Candidato seleccionado

Se selecciona **Random Forest balanceado: todas las variables** por obtener el mayor PR-AUC promedio en validación cruzada. Su PR-AUC OOF agrupado es 64.96% y su ROC-AUC OOF es 84.31%.

Para construir las etiquetas de decisión se seleccionó el umbral **0.4838** que maximiza F1 (63.61%) sobre las predicciones out-of-fold del conjunto de entrenamiento. En caso de empate se conserva el umbral más alto. Esta selección no utiliza el conjunto de prueba.

| Característica del modelo seleccionado | Detalle |
| --- | --- |
| Método de extracción | Codificación one-hot y escalado numérico; sin selección |
| Variables transformadas retenidas al ajustar todo `train.csv` | 45 |
| Criterio de selección de modelo | Mayor promedio de PR-AUC en 5-fold CV; desempate por ROC-AUC. |

## Interpretación y limitaciones

La comparación estima el rendimiento sobre pliegues del mismo conjunto de muestra. Como se selecciona el candidato usando estas métricas, el resultado de validación puede ser optimista; la comprobación final se realiza una sola vez en el test estratificado reservado. El umbral optimiza F1, no costos reales de retención. Los puntajes no se consideran probabilidades calibradas ni evidencia causal, y el conjunto de muestra no demuestra generalización a una empresa actual.

## Reproducción

```bash
python scripts/training/main.py
```

El script guarda el artefacto y las métricas de validación en `data/processed/modeling/` (carpeta excluida de Git) y genera este reporte.

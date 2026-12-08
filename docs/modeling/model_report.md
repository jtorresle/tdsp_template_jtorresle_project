# Reporte del modelo final

## Resumen ejecutivo

El candidato seleccionado es **Random Forest balanceado: todas las variables**. Se eligió por el mayor promedio de PR-AUC en validación cruzada estratificada de cinco pliegues sobre `train.csv`. La evaluación que sigue se realiza en `test.csv`, que no se utilizó para ajustar transformaciones, seleccionar el modelo ni elegir el umbral.

Con el umbral seleccionado en entrenamiento (**0.4838**), el test contiene 374 clientes con `Churn=Yes` de 1,409. El PR-AUC (Average Precision) es 67.90%; el recall es 75.40% y la precisión es 52.61%.

## Problema y alcance

Se resuelve una clasificación binaria de la etiqueta observada `Churn`: `Yes` es la clase positiva (abandono) y `No` la negativa. El conjunto Telco Customer Churn es una muestra pública de Kaggle atribuida a IBM Sample Data Sets. Este ejercicio mide asociación predictiva en los datos; no estima causalidad ni valida una campaña de retención o el desempeño en clientes actuales de una empresa.

`customerID` se mantiene fuera de los predictores. La partición de prueba conserva la estratificación 80/20 definida durante el preprocesamiento (semilla 42).

## Descripción del modelo y extracción de características

La receta elegida es `random_forest`. El preprocesador imputa numéricas con mediana y categóricas con moda, escala numéricas con `StandardScaler` y convierte las categorías a indicadores mediante `OneHotEncoder(handle_unknown='ignore')`. Cuando corresponde, la selección se hace dentro del mismo pipeline con ANOVA F o regresión logística L1. En inferencia se reutiliza el preprocesador ajustado con todo el entrenamiento.

Se conservaron **45 variables transformadas** en el ajuste final:

- `numeric__SeniorCitizen`
- `numeric__tenure`
- `numeric__MonthlyCharges`
- `numeric__TotalCharges`
- `categorical__gender_Female`
- `categorical__gender_Male`
- `categorical__Partner_No`
- `categorical__Partner_Yes`
- `categorical__Dependents_No`
- `categorical__Dependents_Yes`
- `categorical__PhoneService_No`
- `categorical__PhoneService_Yes`
- `categorical__MultipleLines_No`
- `categorical__MultipleLines_No phone service`
- `categorical__MultipleLines_Yes`
- `categorical__InternetService_DSL`
- `categorical__InternetService_Fiber optic`
- `categorical__InternetService_No`
- `categorical__OnlineSecurity_No`
- `categorical__OnlineSecurity_No internet service`
- `categorical__OnlineSecurity_Yes`
- `categorical__OnlineBackup_No`
- `categorical__OnlineBackup_No internet service`
- `categorical__OnlineBackup_Yes`
- `categorical__DeviceProtection_No`
- `categorical__DeviceProtection_No internet service`
- `categorical__DeviceProtection_Yes`
- `categorical__TechSupport_No`
- `categorical__TechSupport_No internet service`
- `categorical__TechSupport_Yes`
- `categorical__StreamingTV_No`
- `categorical__StreamingTV_No internet service`
- `categorical__StreamingTV_Yes`
- `categorical__StreamingMovies_No`
- `categorical__StreamingMovies_No internet service`
- `categorical__StreamingMovies_Yes`
- `categorical__Contract_Month-to-month`
- `categorical__Contract_One year`
- `categorical__Contract_Two year`
- `categorical__PaperlessBilling_No`
- `categorical__PaperlessBilling_Yes`
- `categorical__PaymentMethod_Bank transfer (automatic)`
- `categorical__PaymentMethod_Credit card (automatic)`
- `categorical__PaymentMethod_Electronic check`
- `categorical__PaymentMethod_Mailed check`

## Evaluación en test

PR-AUC (Average Precision) y ROC-AUC evalúan el orden de los puntajes y no dependen del umbral. Las demás métricas de la tabla dependen del umbral indicado.

| Umbral | PR-AUC | ROC-AUC | Accuracy | Balanced accuracy | Precisión | Recall | F1 | TN | FP | FN | TP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5000 (referencia) | 67.90% | 84.50% | 76.44% | 75.59% | 54.12% | 73.80% | 62.44% | 801 | 234 | 98 | 276 |
| 0.4838 (F1 seleccionado con OOF de train) | 67.90% | 84.50% | 75.44% | 75.43% | 52.61% | 75.40% | 61.98% | 781 | 254 | 92 | 282 |

### Comparación con el clasificador de referencia en el mismo test

La referencia predice siempre la clase mayoritaria observada en entrenamiento (`No`). Ambos modelos se evaluaron sobre las mismas filas de prueba; para la referencia, el umbral `0.50` equivale a predecir esa clase.

| Modelo | PR-AUC | ROC-AUC | Accuracy | Balanced accuracy | Precisión | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Referencia: clase mayoritaria | 26.54% | 50.00% | 73.46% | 50.00% | 0.00% | 0.00% | 0.00% |
| Modelo final (umbral elegido con train) | 67.90% | 84.50% | 75.44% | 75.43% | 52.61% | 75.40% | 61.98% |

La mejora de PR-AUC del modelo final frente a la referencia en este test es 41.35 puntos porcentuales. No se interpreta como garantía de rendimiento en otra población.

La matriz de confusión y la curva Precision-Recall se guardan junto a este reporte:

![Matriz de confusión en test](figures/confusion_matrix_final.png)

![Curva Precision-Recall en test](figures/precision_recall_final.png)

## Interpretación, limitaciones y recomendaciones

El umbral se eligió para maximizar F1 en predicciones out-of-fold del entrenamiento; no se ajustó mirando `test.csv`. Equilibrar precisión y recall mediante F1 es una decisión académica, pues no hay costos de falsos positivos/falsos negativos ni capacidad de contacto definidos por un negocio. Los puntajes no se calibraron y no deben leerse como riesgos individuales exactos.

El conjunto es una muestra de corte transversal sin un origen temporal explícito para cada predictor. Por ello, la evaluación no representa una validación prospectiva. Antes de cualquier uso externo habría que comprobar la calidad de los datos actuales, definir costos y capacidad operativa, validar calibración y estabilidad temporal, y evaluar sesgos y generalización con datos pertinentes. No se recomienda usar este prototipo para tomar decisiones reales sobre clientes.

## Reproducción

```bash
python scripts/training/main.py
python scripts/evaluation/main.py
```

El resumen de métricas queda en `data/processed/modeling/final_metrics.json`; los artefactos locales están excluidos de Git.

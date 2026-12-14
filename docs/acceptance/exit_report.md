# Informe de aceptación y cierre

## Resumen ejecutivo

El proyecto implementa un flujo reproducible de ciencia de datos para estimar qué clientes de telecomunicaciones presentan la etiqueta observada de abandono (`Churn=Yes`). Se completaron las fases de entendimiento del negocio, datos, preparación, modelamiento, despliegue y aceptación. El modelo seleccionado es un Random Forest balanceado. Su evaluación final se hizo una vez sobre una partición estratificada reservada y se compara con una referencia que siempre predice la clase mayoritaria.

El modelo ordena los casos mejor que la referencia: obtuvo Average Precision (AP), una métrica de la curva Precision-Recall, de **67,90%**, frente a **26,54%** de la referencia, y ROC-AUC de **84,50%**. Al umbral de **0,4838**, detectó 282 de 374 casos positivos del test (**recall de 75,40%**). Entre los 536 casos señalados, 282 eran positivos (**precisión de 52,61%**). Estos resultados describen el conjunto público utilizado; no demuestran impacto comercial ni preparan el modelo para decidir sobre clientes reales.

## Resultados del proyecto

### Entregables por fase

- **Entendimiento del negocio:** propuesta, objetivo, alcance y criterios del proyecto en `docs/business_understanding/`.
- **Datos:** adquisición desde Kaggle, definición/diccionario, controles de calidad, preprocesamiento y análisis exploratorio en `scripts/data_acquisition/`, `scripts/preprocessing/`, `scripts/eda/` y `docs/data/`.
- **Modelamiento:** extracción y selección de características, comparación de modelos, entrenamiento reproducible y artefacto final en `scripts/`, `src/`, `docs/modeling/` y `models/`.
- **Despliegue:** aplicación Streamlit, instrucciones de publicación e infraestructura en `scripts/deployment/` y `docs/deployment/`. La demo publicada se encuentra en [Streamlit Community Cloud](https://tdsptemplatejtorresleproject-xmwh9e9w4mhzebcxg6ufmi.streamlit.app/).
- **Aceptación:** código de evaluación en [`scripts/evaluation/main.py`](../../scripts/evaluation/main.py), resultados e interpretación en [`docs/modeling/model_report.md`](../modeling/model_report.md), este informe y el [video de presentación](project_presentation.mp4) con su [guion y transcripción](video_narration.md).

### Evaluación e interpretación

El conjunto contiene 7.043 registros y 21 columnas; 26,54% de las etiquetas son `Yes`. Se separaron los datos de forma estratificada en entrenamiento (5.634 filas) y prueba (1.409 filas). La selección del modelo se hizo con validación cruzada de cinco pliegues sobre entrenamiento. El conjunto de prueba no se usó para ajustar el pipeline, escoger el candidato ni seleccionar el umbral. `customerID` quedó excluido de los predictores.

| Métrica en test | Referencia: clase mayoritaria | Random Forest balanceado |
| --- | ---: | ---: |
| Average Precision (PR-AUC) | 26,54% | **67,90%** |
| ROC-AUC | 50,00% | **84,50%** |
| Accuracy | 73,46% | **75,44%** |
| Balanced accuracy | 50,00% | **75,43%** |
| Precisión al umbral seleccionado | 0,00% | **52,61%** |
| Recall al umbral seleccionado | 0,00% | **75,40%** |
| F1 al umbral seleccionado | 0,00% | **61,98%** |

La exactitud de la referencia parece alta porque 73,46% de la muestra pertenece a `No`; sin embargo, al predecir siempre `No`, no encuentra ningún abandono. Average Precision aumenta 41,35 puntos porcentuales frente a esa referencia, mostrando una mejor capacidad de ordenar positivos por encima de negativos en esta muestra. ROC-AUC también mejora de 0,50 a 0,845.

Con umbral 0,4838, la matriz de confusión es: 781 verdaderos negativos, 254 falsos positivos, 92 falsos negativos y 282 verdaderos positivos. En términos prácticos de esta partición, se encontraron cerca de tres de cada cuatro positivos, pero alrededor de la mitad de las alertas fueron falsos positivos. Por lo tanto, contactar cada caso señalado tendría una carga operativa relevante. El umbral se eligió maximizando F1 con predicciones out-of-fold de entrenamiento, no con el test; en el test el umbral 0,50 obtuvo F1 de 62,44%, ligeramente mayor que el 61,98% con 0,4838. La diferencia ilustra que una selección en entrenamiento no garantiza el mejor valor puntual en una muestra nueva.

La tabla completa, las métricas con umbral 0,50 y las figuras de evaluación están en [`docs/modeling/model_report.md`](../modeling/model_report.md). El evaluador puede reproducirse, una vez disponibles las dependencias y los datos preparados, con:

```bash
python scripts/preprocessing/main.py
python scripts/training/main.py
python scripts/evaluation/main.py
```

### Presentación

El archivo [`project_presentation.mp4`](project_presentation.mp4) resume el problema, los datos, el enfoque, los resultados, su interpretación y los siguientes pasos. La transcripción completa y las instrucciones para regenerar los materiales están en [`video_narration.md`](video_narration.md).

## Lecciones aprendidas

- La exactitud por sí sola oculta el desempeño nulo de un clasificador que predice siempre la clase mayoritaria. Average Precision, recall, precisión, F1 y matriz de confusión ofrecen una lectura más útil para este problema desbalanceado.
- Las transformaciones y la selección de características deben ajustarse dentro del pipeline de cada pliegue para reducir filtraciones entre entrenamiento y validación.
- El umbral depende del equilibrio entre casos positivos no detectados y alertas incorrectas. F1 es solo un criterio académico mientras no haya costos, capacidad de contacto y objetivos de negocio definidos.
- Una partición aleatoria de un conjunto público permite comparar modelos, pero no sustituye una validación temporal o externa. Los puntajes tampoco están calibrados como probabilidades de riesgo individuales.
- Un demo desplegado prueba el recorrido de inferencia y la comunicación del resultado. No acredita monitoreo, seguridad, calidad de datos operativos ni utilidad de una intervención de retención.

## Impacto del proyecto

El impacto comercial **no fue medido**. Como prototipo educativo, el flujo muestra cómo priorizar una revisión exploratoria de clientes potencialmente vulnerables al abandono y cómo documentar decisiones desde la adquisición hasta una interfaz demostrativa. El mayor aporte verificable es técnico y formativo: código organizado, datos definidos, evaluación reproducible, artefacto versionado y demo pública.

Antes de considerar cualquier uso en un negocio, se necesitarían datos recientes y representativos, una definición operativa de abandono, revisión de privacidad y permisos, pruebas de sesgo, calibración y estabilidad, y una política de umbral que refleje costos y capacidad. Después se requeriría un piloto controlado para medir si una acción de retención produce mejora incremental frente a no intervenir.

## Conclusiones y recomendaciones

En el test reservado, el Random Forest balanceado superó claramente a la referencia en ranking y detección de la clase positiva. El resultado respalda el cumplimiento de los objetivos académicos de modelamiento y evaluación en esta muestra, con las limitaciones descritas. La demo publicada permite explorar el flujo como prototipo.

Se recomienda conservar la evaluación con datos nuevos e independientes, definir el costo de cada tipo de error antes de elegir un umbral de operación, calibrar los puntajes si se interpretarán como probabilidades y validar temporalmente el pipeline. No se recomienda emplear la aplicación actual para decisiones reales sobre personas.

## Agradecimientos

Se reconoce el uso del conjunto público Telco Customer Churn atribuido a IBM Sample Data Sets y distribuido mediante Kaggle, así como la plantilla de proyecto Team Data Science Process de MindLab-UNAL. La presentación y la demo son materiales académicos desarrollados para este proyecto.

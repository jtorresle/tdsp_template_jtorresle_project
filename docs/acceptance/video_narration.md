# Video de presentación: guion y transcripción

El video de presentación dura aproximadamente cuatro minutos y recorre el problema, los datos, la evaluación y las limitaciones del prototipo. Se incluye una narración en español y las diapositivas de referencia en [`slides/`](slides/).

## Guion

### 1. Problema y objetivo

Este proyecto aplicado desarrolla un flujo de machine learning para estudiar el abandono de clientes de telecomunicaciones. La pregunta es si la información disponible sobre un cliente permite estimar la etiqueta histórica de abandono. El resultado es un prototipo educativo: no demuestra que una campaña de retención vaya a funcionar ni que el modelo pueda usarse directamente en una empresa.

### 2. Datos

Se trabajó con el conjunto público Telco Customer Churn, con 7.043 clientes y 21 columnas. La etiqueta positiva representa 26,54 por ciento de los registros. Esa diferencia entre clases hace que la exactitud pueda ser engañosa: un modelo que siempre responde que el cliente no abandonó alcanza 73,46 por ciento de exactitud, pero no detecta ningún caso positivo. Por eso la evaluación considera también Average Precision, recall, precisión y la matriz de confusión.

### 3. Preparación y modelamiento

La partición se hizo de forma estratificada: 80 por ciento para entrenamiento y 20 por ciento para prueba. Las transformaciones se integraron al pipeline: imputación, escalado de variables numéricas y codificación de categorías. El identificador del cliente no se usó como predictor. Se compararon modelos con validación cruzada de cinco pliegues en entrenamiento y se seleccionó un Random Forest balanceado. El umbral de decisión se fijó con predicciones out-of-fold del entrenamiento, dejando el conjunto de prueba fuera de esas decisiones.

### 4. Resultados

En las 1.409 filas de prueba, el modelo obtuvo Average Precision de 67,90 por ciento y ROC-AUC de 84,50 por ciento. La referencia mayoritaria obtuvo 26,54 por ciento y 50 por ciento, respectivamente. Al umbral elegido de 0,4838, el recall fue 75,40 por ciento, la precisión 52,61 por ciento y F1 61,98 por ciento. El modelo mejora claramente el ordenamiento de casos respecto de la referencia en esta muestra.

### 5. Lectura práctica

De los 374 casos de abandono en el test, el modelo encontró 282 y dejó pasar 92. También señaló 536 clientes; 254 de esas alertas fueron falsas. Así, si cada alerta implicara una llamada, aproximadamente la mitad de las llamadas se dirigiría a clientes que no abandonaron según la etiqueta observada. Al umbral 0,50 el F1 de test fue apenas mayor, aunque el umbral seleccionado encontró seis casos positivos adicionales y generó veinte falsas alarmas más. La elección operativa debe depender del costo y la capacidad disponibles, que este ejercicio no define.

### 6. Despliegue y cierre

El proyecto incluye una aplicación demostrativa en Streamlit Community Cloud y documentación del flujo y de la infraestructura. La interfaz permite explorar predicciones con valores de ejemplo; no debe recibir ni guiar decisiones sobre clientes reales. Antes de un uso externo hacen falta datos actuales y representativos, pruebas de calibración, estabilidad y sesgo, y un piloto controlado para medir el efecto de una intervención. En conclusión, el objetivo académico de construir y evaluar un pipeline reproducible se cumple en este conjunto público; el impacto de negocio sigue siendo una hipótesis por validar.

## Regenerar el video

En Windows, con Python, las dependencias opcionales de `scripts/acceptance/requirements.txt` y una voz española de SAPI instalada, ejecutar desde la raíz del repositorio:

```powershell
python -m pip install -r scripts/acceptance/requirements.txt
python scripts/acceptance/build_presentation.py
```

El script genera las seis diapositivas PNG en `docs/acceptance/slides/` y el MP4 en `docs/acceptance/project_presentation.mp4`. La narración usa la voz española disponible en Windows; la voz puede variar entre equipos.

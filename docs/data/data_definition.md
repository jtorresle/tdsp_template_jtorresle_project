# Definición de los datos

## Origen de los datos

El proyecto utiliza el conjunto [Telco Customer Churn publicado en Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), atribuido en la ficha de la fuente a IBM Sample Data Sets. Cada fila representa un cliente de una compañía de telecomunicaciones de muestra; la variable `Churn` marca a los clientes que dejaron el servicio en el último mes según la descripción del conjunto.

La implementación de la descarga está en `scripts/data_acquisition/main.py` y usa KaggleHub para recuperar la versión 1 del conjunto. El notebook [`project_charter.ipynb`](../../scripts/data_acquisition/project_charter.ipynb) instala la dependencia, permite configurar la autenticación y llama a esa implementación; no mantiene una copia del código de descarga. La descarga puede requerir una cuenta Kaggle y aceptar las condiciones de uso. Las credenciales se configuran localmente y no se almacenan en el repositorio.

## Scripts de carga, preparación y análisis

| Etapa | Script o recurso | Ejecución | Resultado |
| --- | --- | --- | --- |
| Descarga | `scripts/data_acquisition/main.py`, [`project_charter.ipynb`](../../scripts/data_acquisition/project_charter.ipynb) | `python scripts/data_acquisition/main.py` (añadir `--login` si se requiere autenticar) o ejecutar el notebook | CSV original en `data/raw/` |
| Preprocesamiento | `scripts/preprocessing/main.py`, [`preprocessing.ipynb`](../../scripts/preprocessing/preprocessing.ipynb) | `python scripts/preprocessing/main.py` o ejecutar el notebook celda por celda | CSV limpio, particiones y reporte de calidad en `data/processed/` |
| Análisis exploratorio | `scripts/eda/main.py`, [`eda.ipynb`](../../scripts/eda/eda.ipynb) | `python scripts/eda/main.py` o ejecutar el notebook celda por celda | Reporte en `docs/data/data_summary.md`, gráficos en `docs/data/figures/` y métricas en `data/processed/` |
| Extracción y entrenamiento | `src/nombre_paquete/features/engineering.py`, `scripts/training/main.py`, [`modeling.ipynb`](../../scripts/training/modeling.ipynb) | `python scripts/training/main.py` o ejecutar el notebook celda por celda | Comparación baseline en `docs/modeling/baseline_models.md`; modelo y métricas intermedias en `data/processed/modeling/` |
| Evaluación final | `scripts/evaluation/main.py`, [`modeling.ipynb`](../../scripts/training/modeling.ipynb) | `python scripts/evaluation/main.py` después del entrenamiento | Reporte en `docs/modeling/model_report.md`, figuras en `docs/modeling/figures/` y métricas en `data/processed/modeling/` |

Los notebooks están organizados por etapas y reutilizan las funciones de los scripts Python; los scripts también se pueden ejecutar de forma directa desde terminal.

Las dependencias de análisis (`pandas`, `matplotlib` y `numpy`) se declaran en `pyproject.toml`. KaggleHub se incluye en la opción `download`; se puede instalar con `python -m pip install -e ".[download]"`. El notebook instala KaggleHub e ipywidgets en el kernel activo.

## Rutas y estructura de los datos

### Datos de origen

- **Ruta local:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
- **Versión de Kaggle:** 1, fijada en el script de adquisición para que las ejecuciones no dependan de la última versión publicada.
- **Formato:** CSV UTF-8 con encabezado; 7.043 filas y 21 columnas en la copia inspeccionada.
- **Unidad de observación:** un cliente por fila.
- **Identificador:** `customerID`; es único en la copia examinada y no se usa como predictor.
- **Variable objetivo:** `Churn`, con categorías `Yes` y `No`.
- **Descripción detallada de campos:** consultar [`data_dictionary.md`](data_dictionary.md).

El directorio `data/raw/` está excluido de Git para no subir el archivo de datos. La versión fuente debe poder recuperarse desde Kaggle bajo sus condiciones de acceso.

### Datos preparados

El script `scripts/preprocessing/main.py` crea:

- `data/processed/telco_customer_churn.csv`: tabla limpia completa para análisis exploratorio.
- `data/processed/train.csv`: partición de entrenamiento estratificada (80 %).
- `data/processed/test.csv`: partición de prueba estratificada (20 %).
- `data/processed/quality_report.json`: checksum SHA-256 del CSV fuente, valores faltantes, distribución del target y detalle de la partición.
- `data/processed/modeling/`: pipeline serializado, métricas de validación cruzada y métricas finales. Estos artefactos se generan con los scripts de modelamiento y no se versionan con Git.

El directorio `data/processed/` también se excluye de Git. Los scripts y los documentos que describen cómo recrear estos archivos sí se versionan en Git. El repositorio todavía no tiene configurado un remoto de almacenamiento DVC.

## Procedimientos de transformación y limpieza

El preprocesamiento valida que estén presentes las 21 columnas esperadas, conserva sus nombres originales y falla si encuentra columnas faltantes o adicionales, categorías desconocidas, valores numéricos inválidos o identificadores duplicados.

1. Se recortan espacios al inicio y al final de los campos de texto.
2. `SeniorCitizen` se convierte a entero binario (`0` o `1`); `tenure` a entero entre 0 y 72; `MonthlyCharges` y `TotalCharges` a números decimales.
3. En el CSV original, `TotalCharges` contiene 11 celdas vacías. En la copia revisada, las 11 filas tienen `tenure = 0`. El script convierte esos valores vacíos a `0.0`, bajo la interpretación de que no hay cargos acumulados cuando la antigüedad es cero; cualquier vacío con `tenure` distinto de cero detiene el proceso para revisión.
4. No se eliminan registros ni se imputan silenciosamente valores faltantes en otros campos. Si se encuentran, el proceso se detiene para que la regla se defina explícitamente.
5. Se generan particiones de entrenamiento y prueba con proporción 80/20, estratificadas por `Churn` y con semilla fija `42`. La tabla completa se conserva para el análisis descriptivo.
6. Durante la preparación no se codifican variables categóricas ni se escalan predictores. Esas transformaciones se implementan dentro de las canalizaciones de modelamiento y se ajustan en cada pliegue de entrenamiento para evitar fuga de información.

## Modelamiento y extracción de características

El entrenamiento utiliza `train.csv` y reserva `test.csv` para la evaluación final. El pipeline codifica variables categóricas con one-hot encoding, imputa y escala campos numéricos, y ofrece dos alternativas de selección: filtro ANOVA F y selección embebida con regresión logística L1. Todos esos pasos se ajustan dentro de la validación cruzada estratificada. La selección de umbral se basa en F1 sobre predicciones out-of-fold del entrenamiento; el test solo se evalúa después de fijar el candidato y el umbral.

Para reproducir el modelamiento y la evaluación se ejecutan `python scripts/training/main.py` y `python scripts/evaluation/main.py`. La comparación de modelos está en [`baseline_models.md`](../modeling/baseline_models.md) y los resultados de test en [`model_report.md`](../modeling/model_report.md).

## Almacenamiento de destino

El destino es un conjunto de archivos CSV y JSON en el sistema de archivos del proyecto; no se utiliza una base de datos. El reporte de EDA y sus figuras se guardan en `docs/data/` para que puedan revisarse y versionarse junto con el código. Las rutas de datos generados están en `.gitignore` y se reproducen ejecutando los scripts en el orden indicado en la sección de carga.

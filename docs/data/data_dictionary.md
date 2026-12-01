# Diccionario de datos

## Base de datos 1: Telco Customer Churn

### Descripción de la fuente

El archivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` contiene una fila por cliente y 21 columnas: datos demográficos, servicios contratados, información de cuenta y la variable objetivo `Churn`. La fuente del proyecto es el conjunto [Telco Customer Churn en Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), atribuido a IBM Sample Data Sets. Según la descripción de Kaggle, `Churn` identifica clientes que abandonaron el servicio en el último mes.

El archivo CSV no define tipos de datos. La columna **Tipo de dato** indica el tipo semántico recomendado al cargarla. Los rangos numéricos y categorías listados como observados corresponden al CSV descargado y podrían cambiar si se obtiene otra versión del conjunto.

### Variables

| Variable | Descripción | Tipo de dato recomendado | Rango o valores observados | Fuente de datos |
| --- | --- | --- | --- | --- |
| `customerID` | Identificador del cliente. Es único en el archivo y no debe usarse como predictor. | Texto / identificador | 7.043 identificadores alfanuméricos únicos; no aplica rango numérico. | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| `gender` | Categoría de género registrada para el cliente. | Categórica nominal | `Female`, `Male` | CSV de Kaggle (IBM Sample Data Sets) |
| `SeniorCitizen` | Indicador de si el cliente está clasificado como adulto mayor en el conjunto. | Entero binario | `0` = no; `1` = sí | CSV de Kaggle (IBM Sample Data Sets) |
| `Partner` | Indica si el cliente tiene pareja. | Categórica binaria | `Yes`, `No` | CSV de Kaggle (IBM Sample Data Sets) |
| `Dependents` | Indica si el cliente tiene personas dependientes. | Categórica binaria | `Yes`, `No` | CSV de Kaggle (IBM Sample Data Sets) |
| `tenure` | Antigüedad del cliente con la compañía, medida en meses. | Entero discreto (meses) | De `0` a `72` meses | CSV de Kaggle (IBM Sample Data Sets) |
| `PhoneService` | Indica si el cliente tiene servicio telefónico. | Categórica binaria | `Yes`, `No` | CSV de Kaggle (IBM Sample Data Sets) |
| `MultipleLines` | Estado del servicio de múltiples líneas telefónicas. | Categórica nominal | `Yes`, `No`, `No phone service` | CSV de Kaggle (IBM Sample Data Sets) |
| `InternetService` | Tipo de servicio de internet contratado. | Categórica nominal | `DSL`, `Fiber optic`, `No` | CSV de Kaggle (IBM Sample Data Sets) |
| `OnlineSecurity` | Indica si tiene el servicio adicional de seguridad en línea. | Categórica nominal | `Yes`, `No`, `No internet service` | CSV de Kaggle (IBM Sample Data Sets) |
| `OnlineBackup` | Indica si tiene el servicio adicional de respaldo en línea. | Categórica nominal | `Yes`, `No`, `No internet service` | CSV de Kaggle (IBM Sample Data Sets) |
| `DeviceProtection` | Indica si tiene el servicio adicional de protección de dispositivos. | Categórica nominal | `Yes`, `No`, `No internet service` | CSV de Kaggle (IBM Sample Data Sets) |
| `TechSupport` | Indica si tiene el servicio adicional de soporte técnico. | Categórica nominal | `Yes`, `No`, `No internet service` | CSV de Kaggle (IBM Sample Data Sets) |
| `StreamingTV` | Indica si tiene el servicio de streaming de televisión. | Categórica nominal | `Yes`, `No`, `No internet service` | CSV de Kaggle (IBM Sample Data Sets) |
| `StreamingMovies` | Indica si tiene el servicio de streaming de películas. | Categórica nominal | `Yes`, `No`, `No internet service` | CSV de Kaggle (IBM Sample Data Sets) |
| `Contract` | Duración o modalidad del contrato del cliente. | Categórica ordinal | `Month-to-month`, `One year`, `Two year` | CSV de Kaggle (IBM Sample Data Sets) |
| `PaperlessBilling` | Indica si el cliente recibe facturación electrónica sin papel. | Categórica binaria | `Yes`, `No` | CSV de Kaggle (IBM Sample Data Sets) |
| `PaymentMethod` | Método de pago registrado para la cuenta. | Categórica nominal | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` | CSV de Kaggle (IBM Sample Data Sets) |
| `MonthlyCharges` | Cargo mensual asociado a los servicios del cliente. La columna no especifica explícitamente la moneda. | Numérico decimal | De `18.25` a `118.75` en el archivo descargado | CSV de Kaggle (IBM Sample Data Sets) |
| `TotalCharges` | Cargos acumulados registrados para el cliente. En el CSV los valores vienen como texto y deben convertirse a numérico durante la preparación. La moneda no está especificada explícitamente en la columna. | Numérico decimal; texto en el CSV original | De `18.80` a `8684.80`; 11 valores vacíos observados | CSV de Kaggle (IBM Sample Data Sets) |
| `Churn` | Indica si el cliente abandonó el servicio en el último mes; es la variable objetivo del proyecto. | Categórica binaria | `Yes` = abandonó; `No` = no abandonó. En el archivo: 1.869 `Yes` y 5.174 `No`. | CSV de Kaggle (IBM Sample Data Sets) |

### Observaciones de calidad y uso

- El archivo inspeccionado tiene **7.043 filas y 21 columnas**. No se encontraron valores vacíos en las columnas distintas de `TotalCharges`.
- `TotalCharges` tiene **11 valores vacíos**. En el archivo inspeccionado, los 11 corresponden a registros con `tenure = 0`; deben revisarse y tratarse explícitamente durante la preparación, no asumirse como cero sin documentar esa decisión.
- `customerID` tiene 7.043 valores únicos y funciona como identificador. Se excluye de las variables predictoras.
- `No internet service` y `No phone service` son categorías explícitas del conjunto para servicios que no aplican; no deben confundirse automáticamente con valores faltantes.
- La distribución observada de `Churn` está desbalanceada: 1.869 `Yes` frente a 5.174 `No`. La evaluación debe incluir métricas sensibles al desbalance, como PR-AUC, precisión y recall.
- Los rangos y conteos anteriores describen la copia local examinada; deben actualizarse si cambia la versión descargada.

### Referencia de columnas

- **Variable:** nombre exacto de la columna en el archivo fuente; se conserva mayúscula/minúscula.
- **Descripción:** significado operativo inferido de la documentación de la fuente.
- **Tipo de dato recomendado:** representación semántica para la preparación y el análisis; no implica que el CSV incluya un esquema tipado.
- **Rango o valores observados:** categorías documentadas o valores encontrados en la copia inspeccionada.
- **Fuente de datos:** archivo fuente de la variable.

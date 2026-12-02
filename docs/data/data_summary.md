# Reporte de datos: Telco Customer Churn

## Resumen general de los datos

El archivo limpio tiene **7,043 filas** y **21 variables** (una fila por cliente). La fuente es el conjunto [Telco Customer Churn de Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), atribuido a IBM Sample Data Sets. El archivo examinado incluye datos demográficos, servicios, condiciones de cuenta y la etiqueta `Churn`.

Las variables numéricas continuas/discretas analizadas son `tenure`, `MonthlyCharges` y `TotalCharges`. `SeniorCitizen` es un indicador binario; las demás columnas son categóricas o identificadoras. `customerID` se conserva para trazabilidad y se excluye de los predictores.

### Distribución de la variable objetivo

| Clase | Clientes | Porcentaje |
| --- | --- | --- |
| No abandonó | 5,174 | 73.46% |
| Abandonó | 1,869 | 26.54% |

![Distribución de Churn](figures/churn_distribution.png)

## Resumen de calidad de los datos

- El CSV original tenía **11 celdas vacías**, todas en `TotalCharges` (11 registros). No se encontraron IDs duplicados.
- Los **11** valores vacíos de `TotalCharges` correspondían a clientes con `tenure = 0`; la preparación los convierte a `0.0` bajo esa regla documentada. El archivo preparado queda con **0 valores vacíos**.
- No se eliminaron filas. Se validaron esquema, categorías esperadas, `customerID` únicos y rangos de `SeniorCitizen` y `tenure`.
- El target está desbalanceado: **26.54%** de los registros tienen `Churn = Yes`. Por eso, el análisis posterior debe mirar métricas como PR-AUC, recall y precisión además de accuracy.

## Variables individuales

### Resumen numérico

| Variable | Media | Mediana | Desv. estándar | Mín.–máx. |
| --- | --- | --- | --- | --- |
| Antigüedad (meses) | 32.37 | 29.00 | 24.56 | 0.00–72.00 |
| Cargo mensual | 64.76 | 70.35 | 30.09 | 18.25–118.75 |
| Cargos acumulados | 2279.73 | 1394.55 | 2266.79 | 0.00–8684.80 |

![Distribución de antigüedad por churn](figures/tenure_by_churn.png)

![Cargos mensuales por churn](figures/monthly_charges_by_churn.png)

### Relaciones observadas con la variable objetivo

Medianas de variables numéricas por etiqueta:

| Clase | Mediana de antigüedad (meses) | Mediana de cargo mensual | Mediana de cargos acumulados |
| --- | --- | --- | --- |
| No abandonó | 38.0 | 64.43 | 1679.53 |
| Abandonó | 10.0 | 79.65 | 703.55 |

Tasa de `Churn = Yes` por contrato:

| Contrato | Clientes | Abandonos | Tasa observada |
| --- | --- | --- | --- |
| Month-to-month | 3,875 | 1,655 | 42.71% |
| One year | 1,473 | 166 | 11.27% |
| Two year | 1,695 | 48 | 2.83% |

![Tasa de abandono por contrato](figures/churn_rate_by_contract.png)

Tasa de `Churn = Yes` por servicio de internet:

| Servicio de internet | Clientes | Abandonos | Tasa observada |
| --- | --- | --- | --- |
| DSL | 2,421 | 459 | 18.96% |
| Fiber optic | 3,096 | 1,297 | 41.89% |
| No | 1,526 | 113 | 7.40% |

![Tasa de abandono por servicio de internet](figures/churn_rate_by_internet_service.png)

Estas tasas describen asociaciones dentro de este conjunto; no demuestran que el tipo de contrato o servicio cause el abandono.

## Ranking de variables

No se calcula un ranking de importancia en esta etapa porque todavía no se ha entrenado un modelo. La importancia se estimará y validará durante el modelamiento, usando datos de entrenamiento.

## Relación entre variables explicativas y variable objetivo

En el archivo observado, los clientes con `Churn = Yes` tienen una mediana de antigüedad de 10.0 meses; en `Churn = No` es 38.0 meses. La tabla y las figuras comparan además cargos y tasas de abandono por contrato y tipo de internet. Son resúmenes descriptivos y no deben interpretarse como efectos causales ni como garantía de desempeño en datos reales.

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

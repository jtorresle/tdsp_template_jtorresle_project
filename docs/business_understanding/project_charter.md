# Project Charter — Predicción de abandono de clientes de telecomunicaciones

## Estado de la propuesta

**Versión:** 1.0 | **Estado:** propuesta inicial; equipo, patrocinador y aprobación por confirmar.

## Nombre del proyecto

**ChurnTelco: modelo reproducible para identificar clientes con riesgo de abandono.**

## Resumen ejecutivo

Se construirá un prototipo de clasificación que estime si un cliente de telecomunicaciones abandonará el servicio (`Churn`). El trabajo usará el conjunto de muestra **Telco Customer Churn** publicado en Kaggle y atribuido a IBM Sample Data Sets. El objetivo es practicar un flujo completo de machine learning y gestionar los datos y resultados con DVC para poder reproducir cada versión del experimento.

El conjunto contiene 7.043 registros y 21 columnas, incluida la variable objetivo. Es un conjunto de muestra para análisis y aprendizaje; sus resultados no se asumirán representativos de una empresa real ni se usarán para tomar decisiones sobre clientes reales. [Fuente del conjunto en Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

## Contexto y oportunidad

La pérdida de clientes puede afectar los ingresos de una empresa de telecomunicaciones. Un modelo de clasificación puede servir como ejercicio para ordenar casos según su probabilidad estimada de abandono y discutir cómo se evaluaría una estrategia de retención. El conjunto de datos disponible permite desarrollar y documentar el prototipo sin recopilar información privada de clientes.

La pregunta de análisis es: **¿qué características disponibles en el conjunto de muestra ayudan a distinguir clientes que abandonaron el servicio de aquellos que continuaron?** El proyecto evalúa asociación predictiva; no identifica causas del abandono ni demuestra que una intervención de retención vaya a funcionar.

## Objetivo del proyecto

En cinco semanas estimadas, desarrollar un prototipo reproducible de clasificación binaria para predecir `Churn` a partir de las características del conjunto Telco Customer Churn. El proyecto entregará datos y etapas del flujo versionados con DVC, un modelo de referencia y al menos un modelo candidato, métricas de evaluación y documentación para repetir el experimento.

## Datos y fuente

- **Fuente propuesta:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), publicado como IBM Sample Data Sets.
- **Descarga:** desde Kaggle mediante su interfaz o API. Se requiere una cuenta Kaggle y aceptar las condiciones aplicables al conjunto. Las credenciales de API se configurarán localmente y no se incluirán en el repositorio.
- **Formato y tamaño esperado:** archivo CSV; 7.043 filas y 21 columnas según la ficha del conjunto. La estructura se verificará después de la descarga.
- **Variable objetivo:** `Churn`, indicador de abandono (`Yes`/`No`).
- **Predictores esperados:** antigüedad, tipo de contrato, servicios contratados, forma de pago y cargos, entre otros campos. `customerID` se conservará solo como identificador y se excluirá de las variables del modelo.
- **Tratamiento:** los archivos descargados y derivados se almacenarán fuera del control de versiones Git y se rastrearán con DVC. No se publicarán datos ni credenciales en el repositorio. La disponibilidad de almacenamiento remoto DVC queda por definir; inicialmente se podrá trabajar con almacenamiento local.

## Alcance del proyecto

### Incluye

- Descargar y documentar la fuente, validar esquema, tipos, valores faltantes, duplicados y distribución de la clase objetivo.
- Preparar datos con separación estratificada de entrenamiento y prueba, semilla fija y transformaciones ajustadas solo con los datos de entrenamiento.
- Construir un clasificador de referencia y comparar modelos tabulares interpretables, por ejemplo regresión logística y árboles/ensambles.
- Medir ROC-AUC, PR-AUC, precisión, recall, F1 y matriz de confusión; documentar el umbral de decisión y sus efectos.
- Definir etapas reproducibles para preparación, entrenamiento y evaluación; rastrear datos, parámetros, métricas y artefactos con DVC.
- Entregar documentación y una demostración local de inferencia sobre registros de ejemplo.

### No incluye

- Despliegue en producción, integración con sistemas de una empresa o ejecución de campañas de retención.
- Recolección o uso de datos privados o identificables de clientes reales.
- Afirmaciones causales sobre motivos del abandono, medición de ROI de una campaña o garantías de desempeño en otra población.
- Infraestructura paga, monitoreo continuo o actualización automática del modelo.

## Criterios de éxito

1. Una persona con el entorno documentado puede ejecutar `dvc repro` y regenerar las salidas del flujo a partir de sus entradas y parámetros registrados.
2. La evaluación usa una partición de prueba no empleada para ajustar el modelo y reporta como mínimo PR-AUC, ROC-AUC, precisión, recall, F1 y matriz de confusión.
3. Al menos un modelo candidato supera al clasificador ingenuo de referencia en PR-AUC sobre la misma partición de prueba. Si no lo logra, se documentan el resultado y las limitaciones, sin presentar el prototipo como útil para priorizar clientes.
4. El repositorio incluye instrucciones de descarga, configuración de credenciales, ejecución del flujo y reproducción de resultados, sin incluir el archivo de datos ni secretos.

## Metodología

Se seguirá un ciclo iterativo inspirado en TDSP:

1. **Entendimiento del negocio:** acordar la pregunta, alcance, usuarios previstos y límites de interpretación.
2. **Adquisición y entendimiento de datos:** descargar el CSV de Kaggle, registrar su procedencia con DVC y auditar calidad y distribución.
3. **Preparación:** definir objetivo y predictores, tratar tipos y valores faltantes, codificar variables categóricas y crear particiones reproducibles.
4. **Modelamiento:** establecer un clasificador ingenuo de referencia; entrenar y comparar modelos candidatos con parámetros registrados.
5. **Evaluación:** comparar en el conjunto de prueba, estudiar la curva precision-recall y reportar el rendimiento junto con las limitaciones del conjunto.
6. **Entrega:** documentar el flujo DVC, los resultados, las instrucciones de reproducción y una demostración local.

## Cronograma estimado

Duraciones relativas al inicio del proyecto; se ajustarán cuando se confirme el calendario académico.

| Etapa | Duración estimada | Resultado |
|---|---:|---|
| Definición del alcance y descarga del conjunto | 1 semana | Charter acordado, fuente y esquema verificados |
| Auditoría, análisis exploratorio y preparación | 1 semana | Informe de datos y particiones reproducibles |
| Pipeline DVC y modelos de referencia/candidatos | 2 semanas | Flujo reproducible y métricas preliminares |
| Evaluación, documentación y demostración | 1 semana | Informe final, instrucciones y demo local |

## Equipo del proyecto

- **Líder del proyecto / responsable de ML:** por asignar (presuntamente el estudiante autor del repositorio).
- **Revisión académica:** docente o tutor por confirmar.
- **Apoyo en datos y revisión de resultados:** por asignar; puede asumirlo el líder si el proyecto es individual.

## Presupuesto y recursos

Presupuesto monetario estimado: **COP $0**, sujeto a que se use un equipo personal, herramientas de código abierto y el acceso gratuito disponible en Kaggle. Se requiere conexión a internet y espacio local para datos y artefactos. Cualquier almacenamiento remoto DVC o cómputo de pago queda fuera del presupuesto de esta propuesta y requeriría revisión.

## Stakeholders

- **Estudiante/líder del proyecto:** implementa el flujo y responde por la documentación y reproducibilidad.
- **Docente o tutor:** revisa el alcance y los entregables académicos; nombre por confirmar.
- **Usuario hipotético del resultado:** analista de retención de una empresa de telecomunicaciones, usado solo para enmarcar el caso. No representa a una empresa participante ni tendrá acceso a decisiones operativas.

## Riesgos, supuestos y limitaciones

- El conjunto se distribuye en Kaggle y puede requerir cuenta, aceptación de condiciones y configuración de API; si la descarga no está disponible, se debe acordar otra fuente antes de cambiar el conjunto.
- Es un conjunto de muestra asociado a IBM, no datos operativos de una empresa vinculada al proyecto. Su distribución y antigüedad pueden limitar la generalización a clientes o servicios actuales.
- Puede haber desbalance de clases, campos con valores faltantes o detalles de calidad que exijan ajustar la preparación. Se confirmarán durante la auditoría.
- El resultado estima asociaciones predictivas. No prueba causalidad, impacto financiero ni eficacia de acciones de retención.
- Se asume que el proyecto se ejecutará localmente y que los archivos de datos y credenciales permanecerán fuera de Git.

## Aprobaciones

- **Aprobador académico:** por confirmar.
- **Fecha de aprobación:** pendiente.
- **Estado:** no aprobado todavía.

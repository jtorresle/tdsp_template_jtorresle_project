# Despliegue del modelo ChurnTelco

## Estado

El código y el artefacto están versionados en GitHub. La app fue publicada en Streamlit Community Cloud: [abrir ChurnTelco](https://tdsptemplatejtorresleproject-xmwh9e9w4mhzebcxg6ufmi.streamlit.app/). La documentación de infraestructura está en [`infrastructure.md`](infrastructure.md).

## Infraestructura

- **Modelo:** ChurnTelco Random Forest.
- **Plataforma:** Streamlit Community Cloud, para una demo educativa.
- **URL pública:** [https://tdsptemplatejtorresleproject-xmwh9e9w4mhzebcxg6ufmi.streamlit.app/](https://tdsptemplatejtorresleproject-xmwh9e9w4mhzebcxg6ufmi.streamlit.app/).
- **Código de la app:** `scripts/deployment/app.py`.
- **Artefacto versionado:** `models/final_model.joblib` (16.8 MB).
- **Runtime:** Python 3.13.
- **Dependencias:** `scripts/deployment/requirements.txt` fija NumPy 2.3.0, pandas 2.3.0, scikit-learn 1.8.0 y joblib 1.5.3; también instala Streamlit.
- **Autenticación de usuarios:** la app no autentica ni persiste los datos ingresados. Usa solo registros ficticios. Si se requiere acceso limitado, configura una lista de espectadores en Streamlit.

## Código de despliegue

- **Archivo principal:** [`scripts/deployment/app.py`](../../scripts/deployment/app.py).
- **Lógica de inferencia:** [`src/nombre_paquete/deployment/inference.py`](../../src/nombre_paquete/deployment/inference.py).
- **Ruta del modelo por defecto:** `models/final_model.joblib`.
- **Variable opcional:** `CHURNTELCO_MODEL_PATH` permite indicar otra ruta. Para la app publicada se deja sin definir y se usa el archivo incluido en el repositorio.
- **Entrada:** las 19 variables de `MODEL_FEATURES`; `customerID` se excluye.
- **Salida:** puntaje del modelo entre 0 y 1 y etiqueta `Churn=Yes/No` según el umbral guardado. El puntaje no está calibrado.
- **Persistencia:** las entradas del formulario no se exportan ni se guardan en archivos.

## Instalación y ejecución local

Desde la raíz del repositorio y con Python 3.13:

```bash
python -m pip install -r scripts/deployment/requirements.txt
streamlit run scripts/deployment/app.py
```

La aplicación carga el modelo versionado en `models/final_model.joblib`. Si se entrena una versión nueva, primero revisa los reportes y luego reemplaza el archivo versionado con el resultado de `scripts/training/main.py`.

## Pasos usados para publicar en Streamlit Community Cloud

1. Abre [share.streamlit.io](https://share.streamlit.io/) e inicia sesión con GitHub.
2. Autoriza a Streamlit Community Cloud a leer el repositorio `jtorresle/tdsp_template_jtorresle_project`.
3. Selecciona **Create app** y luego **Yup, I have an app**.
4. Configura estos valores:
   - **Repository:** `jtorresle/tdsp_template_jtorresle_project`
   - **Branch:** `master`
   - **Main file path:** `scripts/deployment/app.py`
5. Abre **Advanced settings** y selecciona Python **3.13**. No agregues secretos ni variables de entorno para esta configuración por defecto.
6. Selecciona **Deploy** y espera a que finalicen la instalación y el inicio de la aplicación.
7. Abre la URL asignada, prueba el formulario con un registro ficticio y revisa los logs de la app si aparece algún error.
8. Comparte la URL pública indicada en el estado de despliegue. La aplicación queda pública salvo que limites quién puede verla desde la configuración de Streamlit.

Community Cloud permite desplegar seleccionando repositorio, rama y archivo de entrada; su guía también describe la selección de Python y configuración avanzada. Consulta la [guía oficial de publicación](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Las dependencias se leen desde el archivo `requirements.txt` ubicado junto a la app ([guía de dependencias](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)).

## Uso

1. Ingresa valores ficticios de perfil, cuenta, servicios y cargos.
2. Selecciona **Evaluar registro**.
3. Revisa el puntaje y la clase estimada. El resultado es una salida académica: no es una probabilidad calibrada, una explicación causal ni una recomendación de contacto.

## Mantenimiento

- Para publicar un modelo nuevo, ejecuta entrenamiento y evaluación, revisa los resultados y actualiza `models/final_model.joblib`.
- Mantén Python y las bibliotecas serializadas alineadas con `scripts/deployment/requirements.txt`.
- Tras cada cambio, abre la URL publicada y verifica inferencia con entradas ficticias.
- Si cambian columnas o categorías, actualiza `features/engineering.py`, el formulario y esta documentación junto con el artefacto.
- No reemplaces el bundle por un archivo `joblib` de una fuente no confiable.

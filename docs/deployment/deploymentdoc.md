# Despliegue del modelo ChurnTelco

## Estado de despliegue

Se implementó una app Streamlit para ejecutar localmente el pipeline final. La publicación en Streamlit Community Cloud está pendiente de configurar el acceso al artefacto DVC y de crear la app desde una cuenta conectada a GitHub. No hay todavía una URL alojada; los pasos que faltan están en [`infrastructure.md`](infrastructure.md).

## Infraestructura

- **Nombre del modelo:** ChurnTelco Random Forest.
- **Plataforma objetivo:** Streamlit Community Cloud para una demo educativa.
- **Runtime:** Python 3.13 con las dependencias fijadas en `scripts/deployment/requirements.txt`.
- **Artefacto:** `data/processed/modeling/final_model.joblib`, generado por `scripts/training/main.py`. La ruta se puede cambiar con `CHURNTELCO_MODEL_PATH`.
- **Fuente del artefacto alojado:** remoto DVC por definir. El archivo está en una carpeta ignorada por Git, por lo que la app alojada no lo encuentra hasta configurar el remoto y la descarga.
- **Requisitos de seguridad:** no introducir datos personales ni de clientes reales; no guardar entradas; no publicar credenciales; restringir espectadores desde Streamlit si se requiere.
- **Diagrama y detalles de costos:** consultar [`infrastructure.md`](infrastructure.md).

## Código de despliegue

- **Aplicación principal:** [`scripts/deployment/app.py`](../../scripts/deployment/app.py).
- **Lógica de inferencia:** [`src/nombre_paquete/deployment/inference.py`](../../src/nombre_paquete/deployment/inference.py).
- **Columnas de entrada:** las 19 variables de `MODEL_FEATURES`; `customerID` queda excluida.
- **Respuesta:** puntaje del modelo entre 0 y 1, clasificación `Churn=Yes/No` y umbral de decisión del modelo. El puntaje no está calibrado.
- **Variables de entorno:** `CHURNTELCO_MODEL_PATH` es opcional; si no se define, la app usa `data/processed/modeling/final_model.joblib` relativo a la raíz del repositorio.
- **Persistencia de entradas:** la app no exporta ni escribe las entradas del formulario.

## Instalación local

Desde la raíz del repositorio, en un entorno compatible con Python 3.13:

```bash
python -m pip install -r scripts/deployment/requirements.txt
python scripts/training/main.py
streamlit run scripts/deployment/app.py
```

El entrenamiento genera el artefacto local que carga la aplicación. Para usar otro archivo:

```powershell
$env:CHURNTELCO_MODEL_PATH = "C:\ruta\al\final_model.joblib"
streamlit run scripts/deployment/app.py
```

En macOS o Linux:

```bash
export CHURNTELCO_MODEL_PATH="/ruta/al/final_model.joblib"
streamlit run scripts/deployment/app.py
```

## Configuración de Streamlit Community Cloud

Una vez configurado el remoto DVC y disponible el artefacto para el entorno alojado:

1. Inicia sesión en Streamlit Community Cloud con GitHub y autoriza el acceso al repositorio.
2. Crea una app con repositorio `jtorresle/tdsp_template_jtorresle_project`, rama `master` y archivo `scripts/deployment/app.py`.
3. En opciones avanzadas, selecciona Python 3.13. Community Cloud instala las dependencias desde `scripts/deployment/requirements.txt`, que está junto al archivo de entrada.
4. Configura el acceso de solo lectura al remoto DVC en los secretos de Streamlit. No guardes tokens en Git.
5. Asegúrate de que el modelo esté disponible en la ruta definida por `CHURNTELCO_MODEL_PATH` antes de que la app intente cargarlo. La integración de recuperación DVC al iniciar queda pendiente hasta conocer el proveedor y su autenticación.
6. Espera a que termine la construcción; abre la URL asignada y prueba el formulario con datos ficticios.

Streamlit Community Cloud permite escoger el repositorio, la rama y el archivo de entrada, y configurar Python y secretos durante el despliegue. Consulta la [guía oficial de publicación](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Instrucciones de uso

1. Completa las opciones de perfil, cuenta y servicios usando un ejemplo ficticio.
2. Indica antigüedad, cargo mensual y cargos acumulados. La fuente no define explícitamente la moneda.
3. Selecciona **Evaluar registro**.
4. Interpreta el puntaje solo como una salida del modelo. La etiqueta indica si ese puntaje supera el umbral guardado; no representa una probabilidad calibrada ni una recomendación de contacto.

## Mantenimiento

- Para reemplazar el modelo, ejecuta de nuevo entrenamiento y evaluación; revisa el reporte antes de publicar la nueva versión.
- Versiona el nuevo bundle con DVC y actualiza el acceso de lectura desde la app.
- Mantén las versiones indicadas en `scripts/deployment/requirements.txt` alineadas con las usadas para serializar el modelo.
- Revisa los registros de construcción y ejecución en Streamlit después de cada actualización. No registres datos personales en mensajes de error.
- Si cambian las categorías o columnas, actualiza `features/engineering.py`, el formulario, el artefacto y esta documentación en conjunto.

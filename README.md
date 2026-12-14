# Team Data Science Project Template

Esta plantilla es una implementación de la plantilla de proyecto de Team Data Science Process que actualmente se utiliza en el "Programa de Formación en Machine Learning y Data Science" en la Universidad Nacional de Colombia.

Esta plantilla proporciona las siguientes carpetas y archivos:

* `src`: acá debe ir el código o implementación del proyecto en Python.
* `docs`: en esta carpeta se encuentran las plantillas de los documentos definidos en la metodología.
* `scripts`: esta carpeta debe contener los scripts/notebooks que se ejecutarán.
* `pyproject.toml`: archivo de definición del proyecto en Python.

## Modelamiento

Instala las dependencias del proyecto con `python -m pip install -e .`. Luego de descargar
y preparar los datos, ejecuta el entrenamiento y la evaluación final:

```bash
python scripts/preprocessing/main.py
python scripts/training/main.py
python scripts/evaluation/main.py
```

La comparación de modelos se documenta en `docs/modeling/baseline_models.md`; el resultado
de la partición de prueba, en `docs/modeling/model_report.md`. También está disponible el
notebook seccionado `scripts/training/modeling.ipynb`. Los artefactos y métricas generados
se guardan en `data/processed/modeling/`, carpeta excluida de Git.

## Demo del modelo

Instala las dependencias de despliegue y ejecuta la interfaz local:

```bash
python -m pip install -r scripts/deployment/requirements.txt
python scripts/training/main.py
streamlit run scripts/deployment/app.py
```

La aplicación y las instrucciones para prepararla en Streamlit Community Cloud están en
`scripts/deployment/` y `docs/deployment/`.

El modelo de `models/final_model.joblib` se versiona en Git para que la app alojada lo cargue
sin configurar un remoto DVC. La demo está publicada en [Streamlit Community Cloud](https://tdsptemplatejtorresleproject-xmwh9e9w4mhzebcxg6ufmi.streamlit.app/); la guía de despliegue está en
`docs/deployment/deploymentdoc.md`.

## Aceptación

Con las dependencias instaladas y los datos preparados, reproduce la evaluación del modelo:

```bash
python scripts/evaluation/main.py
```

El [informe de aceptación](docs/acceptance/exit_report.md) resume las fases, los resultados y
sus limitaciones. La [presentación en video](docs/acceptance/project_presentation.mp4) y su
[guion con transcripción](docs/acceptance/video_narration.md) están en `docs/acceptance/`.

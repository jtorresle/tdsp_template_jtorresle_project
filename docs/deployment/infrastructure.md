# Infraestructura de despliegue — ChurnTelco

## Estado

La interfaz de demostración está implementada para ejecución local. El despliegue público en Streamlit Community Cloud aún no está creado: el artefacto del modelo vive en `data/processed/`, carpeta excluida de Git, y el proyecto todavía no tiene un remoto DVC. La URL pública y la configuración de almacenamiento se completarán cuando se defina ese acceso.

## Componentes

| Componente | Selección | Configuración / estado |
| --- | --- | --- |
| Aplicación | Streamlit | `scripts/deployment/app.py`; formulario de un registro y respuesta de clasificación. |
| Plataforma | Streamlit Community Cloud | Hospedaje de la app conectada al repositorio GitHub. Plataforma gratuita según la documentación vigente; sin garantía de servicio de producción. |
| Código fuente | GitHub | `jtorresle/tdsp_template_jtorresle_project`, rama `master`. |
| Modelo | Random Forest del reporte final | Bundle `final_model.joblib`, 16.8 MB; actualmente se genera en `data/processed/modeling/` y no se versiona en Git. |
| Almacenamiento del modelo | Remoto DVC por definir | No hay `.dvc/config` ni remoto configurado. Se necesita seleccionar proveedor y crear la ruta remota antes de que la app alojada pueda recuperar el modelo. |
| Runtime | Python 3.13 | Seleccionarlo en la configuración avanzada del despliegue para coincidir con el entorno que generó el artefacto. |
| Dependencias de inferencia | Ver `scripts/deployment/requirements.txt` | NumPy 2.3.0, pandas 2.3.0, scikit-learn 1.8.0, joblib 1.5.3 y Streamlit 1.41 o posterior (menor que 2). |
| Cómputo | CPU, sin GPU | Adecuado para una demo interactiva de predicción por registro. No hay carga por lotes ni servicio de API. |

Streamlit Community Cloud construye la aplicación desde un repositorio, rama y archivo de entrada, y toma las dependencias de un `requirements.txt` junto a la app o en la raíz. La plataforma permite seleccionar una versión de Python compatible. [Guía oficial de despliegue](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) y [guía de dependencias](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Arquitectura

```mermaid
flowchart LR
    U[Usuario con datos ficticios] -->|HTTPS| C[Streamlit Community Cloud]
    G[GitHub: código y dependencias] -->|build desde master| C
    D[DVC remote: artefacto del modelo<br/>pendiente de configurar] -.->|recuperar al iniciar| C
    C --> A[app.py valida el formulario]
    A --> P[Pipeline scikit-learn<br/>final_model.joblib]
    P --> R[Puntaje y etiqueta según umbral]
    R --> U
```

La aplicación no escribe las entradas del formulario en archivos ni las conserva entre sesiones. El modelo devuelve un puntaje sin calibrar y una etiqueta basada en el umbral guardado durante el entrenamiento. El diagrama muestra la recuperación DVC como una dependencia pendiente, no como una integración ya configurada.

## Seguridad y privacidad

- La app es una demostración académica; no se deben ingresar datos personales o registros reales de clientes.
- No implementa autenticación propia. El enlace de Community Cloud puede ser público; restringe los espectadores desde la plataforma si la presentación requiere acceso limitado.
- No hay secretos de aplicación mientras el artefacto sea local. Las credenciales del remoto DVC, cuando se elija, deben almacenarse en la configuración de secretos del despliegue o en el almacén seguro del proveedor, nunca en Git ni en este documento.
- El repositorio no contiene el archivo de datos ni el artefacto del modelo. El acceso remoto al artefacto debe tener permisos de solo lectura para la app.
- La dependencia `joblib` carga un artefacto serializado propio del proyecto. No se debe reemplazar por archivos de terceros no confiables.

## Costos y mantenimiento

Streamlit Community Cloud se ofrece sin costo para apps comunitarias y educativas, según su [documentación oficial](https://docs.streamlit.io/deploy/streamlit-community-cloud). El costo de almacenamiento y transferencia del remoto DVC depende del proveedor que se elija; DVC no impone ni recomienda un proveedor específico ([documentación de almacenamiento remoto](https://doc.dvc.org/user-guide/data-management/remote-storage)). Por eso no se estima ese costo hasta configurar el remoto.

Para actualizar el modelo, se debe ejecutar el entrenamiento y la evaluación, revisar `docs/modeling/model_report.md`, publicar la nueva versión del artefacto en DVC y actualizar el código/configuración de despliegue. Mantén sincronizadas las versiones de Python y scikit-learn con `scripts/deployment/requirements.txt`; después de cada actualización, verifica carga e inferencia antes de compartir la app.

## Pendientes para publicar

1. Elegir y configurar un proveedor para el remoto DVC, con acceso de lectura desde Streamlit Community Cloud.
2. Versionar el modelo final con DVC y subirlo al remoto.
3. Habilitar la recuperación del artefacto desde la app alojada y definir las credenciales necesarias en los secretos de Community Cloud.
4. Crear la app desde la cuenta Streamlit conectada al repositorio GitHub y validar su URL pública o restringida.

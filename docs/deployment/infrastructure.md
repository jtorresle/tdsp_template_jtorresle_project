# Infraestructura de despliegue — ChurnTelco

## Estado

El código de la app y el modelo están en GitHub. Solo falta crear y activar la app desde la cuenta de Streamlit Community Cloud; la URL pública se asigna al completar ese paso.

## Componentes

| Componente | Selección | Configuración |
| --- | --- | --- |
| Aplicación | Streamlit | `scripts/deployment/app.py`; formulario para un registro y respuesta de clasificación. |
| Plataforma | Streamlit Community Cloud | Hospeda la app conectada al repositorio GitHub. La plataforma Community Cloud se ofrece sin costo para apps comunitarias y educativas. |
| Código fuente | GitHub | `jtorresle/tdsp_template_jtorresle_project`, rama `master`. |
| Artefacto | Random Forest entrenado | `models/final_model.joblib`, aprox. 16.8 MB, versionado junto al código. |
| Runtime | Python 3.13 | Seleccionar esta versión en las opciones avanzadas para mantener compatibilidad con el artefacto. |
| Dependencias | `scripts/deployment/requirements.txt` | NumPy 2.3.0, pandas 2.3.0, scikit-learn 1.8.0, joblib 1.5.3 y Streamlit. |
| Cómputo | CPU, sin GPU | La app puntúa un registro por envío; no incluye API ni procesamiento por lotes. |

Streamlit Community Cloud toma el código de un repositorio, rama y archivo de entrada; instala las dependencias declaradas en un `requirements.txt` junto a la app. La versión de Python se escoge desde las opciones avanzadas. Ver las guías oficiales de [despliegue](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) y [dependencias](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Arquitectura

```mermaid
flowchart LR
    U[Usuario ingresa datos ficticios] -->|HTTPS| C[Streamlit Community Cloud]
    G[GitHub: código, dependencias y modelo] -->|build desde master| C
    C --> A[app.py valida el formulario]
    A --> P[Pipeline scikit-learn<br/>models/final_model.joblib]
    P --> R[Puntaje y etiqueta según umbral]
    R --> U
```

El modelo no necesita una descarga desde DVC al iniciar: el archivo está versionado con la app. La app no guarda las entradas del formulario ni las conserva en un almacenamiento persistente.

## Seguridad y privacidad

- Usar solo datos ficticios; el modelo fue desarrollado con un conjunto de muestra y no debe decidir acciones sobre clientes reales.
- La app no agrega autenticación propia. El enlace es público a menos que se restrinja desde la configuración de espectadores de Streamlit.
- No requiere tokens ni secretos para cargar el código y el artefacto del repositorio.
- El archivo de datos original y los splits de entrenamiento/prueba siguen excluidos de Git; solo se publica el modelo entrenado.
- `joblib` carga un objeto serializado ejecutable: conserva el artefacto generado por este repositorio y evita sustituirlo por archivos de fuentes no confiables.

## Costos

Streamlit Community Cloud se ofrece sin costo para apps comunitarias y educativas, según la [documentación oficial](https://docs.streamlit.io/deploy/streamlit-community-cloud). El modelo se almacena en GitHub y no requiere un servicio de almacenamiento adicional. La capacidad y disponibilidad son las ofrecidas por la plataforma comunitaria; no se establece un SLA de producción.

## Mantenimiento

Para actualizar el servicio, entrena y evalúa el nuevo candidato, revisa `docs/modeling/model_report.md`, copia el bundle aprobado a `models/final_model.joblib`, actualiza las versiones de `scripts/deployment/requirements.txt` si el entorno de entrenamiento cambió y publica los cambios en GitHub. Community Cloud reconstruye la app al actualizar la rama conectada.

## Pendiente

La app todavía no tiene URL pública. Se debe completar la conexión con la cuenta Streamlit Community Cloud del propietario y ejecutar los pasos documentados en [`deploymentdoc.md`](deploymentdoc.md).

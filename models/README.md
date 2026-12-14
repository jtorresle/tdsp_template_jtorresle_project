# Modelo publicado para la demo

`final_model.joblib` es el pipeline Random Forest seleccionado y evaluado en la tercera fase. La app de despliegue lo carga desde esta carpeta.

El archivo se mantiene en Git para que Streamlit Community Cloud lo reciba junto con el código. Tamaño actual: aproximadamente 16.8 MB. No contiene el dataset ni datos personales.

Para sustituirlo por un modelo nuevo:

```bash
python scripts/training/main.py
```

Después copia `data/processed/modeling/final_model.joblib` sobre `models/final_model.joblib`, revisa los reportes de modelamiento y haz commit del nuevo artefacto junto con los cambios correspondientes.

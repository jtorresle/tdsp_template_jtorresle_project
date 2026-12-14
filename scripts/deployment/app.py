"""Interactive Streamlit demo for the ChurnTelco model."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nombre_paquete.deployment.inference import load_model_bundle, score_customers  # noqa: E402
from nombre_paquete.features.engineering import MODEL_FEATURES  # noqa: E402


DEFAULT_MODEL_PATH = ROOT / "data" / "processed" / "modeling" / "final_model.joblib"
MODEL_PATH = Path(os.environ.get("CHURNTELCO_MODEL_PATH", DEFAULT_MODEL_PATH))

st.set_page_config(page_title="ChurnTelco · demo", page_icon="📡", layout="wide")
st.title("ChurnTelco: demo del modelo de abandono")
st.write(
    "Ingresa características de un registro ficticio para ver cómo lo clasifica el modelo. "
    "El formulario no guarda los valores ingresados."
)
st.info(
    "Demostración académica con datos de muestra. El puntaje no está calibrado y no debe "
    "interpretarse como una probabilidad exacta ni usarse para tomar decisiones sobre clientes reales."
)


@st.cache_resource(show_spinner="Cargando modelo...")
def get_bundle(model_path: str) -> dict:
    return load_model_bundle(Path(model_path))


try:
    bundle = get_bundle(str(MODEL_PATH))
except FileNotFoundError:
    st.error(
        f"No se encontró el modelo en `{MODEL_PATH}`. "
        "Para una ejecución local, primero genera el artefacto con `python scripts/training/main.py`. "
        "En un despliegue alojado, configura una fuente accesible para este artefacto."
    )
    st.stop()
except Exception as error:
    st.error(f"No fue posible cargar el modelo: {error}")
    st.stop()

with st.form("churn-input"):
    demographic, account, services, charges = st.columns(4)

    with demographic:
        st.subheader("Perfil")
        gender = st.selectbox("Género registrado", ["Female", "Male"])
        senior_label = st.selectbox("Adulto mayor", ["No", "Sí"])
        partner = st.selectbox("Tiene pareja", ["No", "Yes"], format_func=lambda x: "Sí" if x == "Yes" else "No")
        dependents = st.selectbox(
            "Tiene dependientes", ["No", "Yes"], format_func=lambda x: "Sí" if x == "Yes" else "No"
        )
        tenure = st.number_input("Antigüedad (meses)", min_value=0, max_value=72, value=32, step=1)

    with account:
        st.subheader("Cuenta")
        contract = st.selectbox("Contrato", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox(
            "Facturación electrónica", ["No", "Yes"], format_func=lambda x: "Sí" if x == "Yes" else "No"
        )
        payment_method = st.selectbox(
            "Método de pago",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    with services:
        st.subheader("Servicios")
        phone_service = st.selectbox(
            "Servicio telefónico", ["Yes", "No"], format_func=lambda x: "Sí" if x == "Yes" else "No"
        )
        multiple_lines_options = ["No phone service"] if phone_service == "No" else ["No", "Yes"]
        multiple_lines = st.selectbox("Líneas múltiples", multiple_lines_options)
        internet_service = st.selectbox("Servicio de internet", ["DSL", "Fiber optic", "No"])
        internet_add_on_options = ["No internet service"] if internet_service == "No" else ["No", "Yes"]
        online_security = st.selectbox("Seguridad en línea", internet_add_on_options)
        online_backup = st.selectbox("Respaldo en línea", internet_add_on_options)
        device_protection = st.selectbox("Protección de dispositivos", internet_add_on_options)
        tech_support = st.selectbox("Soporte técnico", internet_add_on_options)
        streaming_tv = st.selectbox("Streaming de TV", internet_add_on_options)
        streaming_movies = st.selectbox("Streaming de películas", internet_add_on_options)

    with charges:
        st.subheader("Cargos")
        monthly_charges = st.number_input(
            "Cargo mensual (moneda no especificada)", min_value=0.0, value=64.76, step=0.5
        )
        total_charges = st.number_input(
            "Cargos acumulados (moneda no especificada)", min_value=0.0, value=1394.55, step=10.0
        )
        submitted = st.form_submit_button("Evaluar registro", type="primary", use_container_width=True)

if submitted:
    input_values = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Sí" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }
    input_frame = pd.DataFrame([{column: input_values[column] for column in MODEL_FEATURES}])
    prediction = score_customers(bundle, input_frame).iloc[0]
    score = float(prediction["churn_score"])
    threshold = float(prediction["threshold"])
    predicted_churn = prediction["predicted_churn"]

    st.divider()
    score_column, label_column = st.columns(2)
    score_column.metric("Puntaje del modelo (0–1, no calibrado)", f"{score:.3f}")
    label_column.metric("Umbral del proyecto", f"{threshold:.3f}")
    if predicted_churn == "Yes":
        st.warning("La clasificación estimada supera el umbral: Churn = Yes.")
    else:
        st.success("La clasificación estimada no supera el umbral: Churn = No.")

st.caption(f"Modelo: {bundle['model_name']} · Sin almacenamiento de entradas · Artefacto: {MODEL_PATH.name}")

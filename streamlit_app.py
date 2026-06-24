"""Interactive churn predictor.

Run from the project root:

    streamlit run app/streamlit_app.py

Lets a non-technical user fill in a customer's details and see the predicted
churn probability live. This is the demo a reviewer or interviewer clicks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make `src` importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predict import predict  # noqa: E402

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="centered")

st.title("📉 Telco Customer Churn Predictor")
st.caption("Fill in the customer profile and get the probability they churn.")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", [0, 1])
    partner = st.selectbox("Has partner", ["Yes", "No"])
    dependents = st.selectbox("Has dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone service", ["Yes", "No"])
    multilines = st.selectbox("Multiple lines", ["Yes", "No", "No phone service"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])

with col2:
    online_sec = st.selectbox("Online security", ["Yes", "No", "No internet service"])
    online_bak = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
    device = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
    tech = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
    stream_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    stream_mov = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])

payment = st.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0, step=1.0)
total = st.number_input("Total charges", 0.0, 10000.0, 800.0, step=10.0)

customer = {
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multilines,
    "InternetService": internet,
    "OnlineSecurity": online_sec,
    "OnlineBackup": online_bak,
    "DeviceProtection": device,
    "TechSupport": tech,
    "StreamingTV": stream_tv,
    "StreamingMovies": stream_mov,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
}

if st.button("Predict churn", type="primary"):
    try:
        result = predict(customer)[0]
    except FileNotFoundError as exc:
        st.error(str(exc))
    else:
        prob = result["churn_probability"]
        st.metric("Churn probability", f"{prob:.1%}")
        if result["churn"]:
            st.error("High risk: this customer is likely to churn.")
        else:
            st.success("Low risk: this customer is likely to stay.")
        st.progress(prob)

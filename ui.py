import pickle
from pathlib import Path
import os

import pandas as pd
import streamlit as st

THRESHOLD = 0.4
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = BASE_DIR / "model.pkl"

st.set_page_config(page_title="Telecom Churn Predictor",page_icon="📉", layout="centered")
st.title("Telecom Churn Predictor")



@st.cache_resource
def load_model(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


if not MODEL_PATH.exists():
    st.error(f"`model.pkl` nahi mila: {MODEL_PATH}")
    st.stop()

model = load_model(MODEL_PATH)

col1, col2 = st.columns(2)

with col1:
    account_weeks = st.number_input("AccountWeeks", min_value=1, max_value=300, value=100)
    contract_renewal = st.selectbox("ContractRenewal", options=[1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    data_plan = st.selectbox("DataPlan", options=[1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    data_usage = st.number_input("DataUsage (GB)", min_value=0.0, max_value=10.0, value=0.8, step=0.1)
    cust_serv_calls = st.number_input("CustServCalls", min_value=0, max_value=15, value=1)

with col2:
    day_mins = st.number_input("DayMins", min_value=0.0, max_value=500.0, value=180.0, step=1.0)
    day_calls = st.number_input("DayCalls", min_value=0, max_value=250, value=100)
    monthly_charge = st.number_input("MonthlyCharge", min_value=0.0, max_value=200.0, value=55.0, step=1.0)
    overage_fee = st.number_input("OverageFee", min_value=0.0, max_value=50.0, value=9.0, step=0.5)
    roam_mins = st.number_input("RoamMins", min_value=0.0, max_value=50.0, value=10.0, step=0.5)

input_df = pd.DataFrame([{
    "AccountWeeks": account_weeks,
    "ContractRenewal": contract_renewal,
    "DataPlan": data_plan,
    "DataUsage": data_usage,
    "CustServCalls": cust_serv_calls,
    "DayMins": day_mins,
    "DayCalls": day_calls,
    "MonthlyCharge": monthly_charge,
    "OverageFee": overage_fee,
    "RoamMins": roam_mins,
}])

if st.button("Predict Churn", type="primary"):
    try:
        prob = float(model.predict_proba(input_df)[:, 1][0])
        pred = int(prob >= THRESHOLD)

        st.metric("Churn Probability", f"{prob:.2%}")
        if pred == 1:
            st.error(f"High Churn Risk 🚨 (Threshold >= {THRESHOLD})")
        else:
            st.success(f"Low Churn Risk 🟢 (Threshold < {THRESHOLD})")
    except Exception as e:
        st.error(f"Prediction error (columns/order check karo): {e}")

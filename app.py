
import streamlit as st
import pandas as pd
import joblib

# Load trained model and configuration
model = joblib.load("predictive_maintenance_xgb.pkl")
model_info = joblib.load("model_info.pkl")

threshold = model_info["threshold"]

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="centered"
)

st.title("⚙️ Predictive Maintenance System")
st.write("Machine Failure Prediction Using Machine Learning")

st.divider()

st.subheader("Enter Machine Sensor Readings")

machine_type = st.selectbox(
    "Machine Type", ["L", "M", "H"]
)

air_temp = st.number_input(
    "Air Temperature (K)", value=300.0
)

process_temp = st.number_input(
    "Process Temperature (K)", value=310.0
)

rotational_speed = st.number_input(
    "Rotational Speed (rpm)", value=1500
)

torque = st.number_input(
    "Torque (Nm)", value=40.0
)

tool_wear = st.number_input(
    "Tool Wear (min)", value=100
)

if st.button("Predict Machine Failure"):

    temperature_difference = process_temp - air_temp

    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Temperature Difference [K]": temperature_difference
    }])

    probability = model.predict_proba(input_data)[0, 1]

    prediction = int(probability >= threshold)

    if probability < 0.3:
        risk = "Low"
    elif probability < 0.6:
        risk = "Medium"
    else:
        risk = "High"

    st.divider()
    st.subheader("Prediction Results")

    st.metric(
        "Failure Probability",
        f"{probability:.2%}"
    )

    if prediction == 1:
        st.error("Predicted Outcome: Machine Failure")
    else:
        st.success("Predicted Outcome: No Machine Failure")

    st.write(f"Risk Category: **{risk}**")
    st.progress(float(probability))

    st.caption(
        "Predictions are based on the AI4I 2020 benchmark dataset. "
        "They are not a substitute for industrial safety inspections."
    )

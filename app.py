
import streamlit as st
import pandas as pd
import joblib

# Load the trained machine learning model
model = joblib.load("rolling_stock_model.pkl")

# Application title
st.title("Railway Predictive Maintenance System")

st.write(
    "Enter the inspection and sensor health information "
    "to predict the railway asset risk score."
)

# User inputs
inspection_score = st.slider(
    "Inspection Score",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

sensor_health_index = st.slider(
    "Sensor Health Index",
    min_value=0.0,
    max_value=100.0,
    value=80.0
)

# Prediction button
if st.button("Predict Risk Score"):

    # Prepare input data
    input_data = pd.DataFrame({
        "inspection_score": [inspection_score],
        "sensor_health_index": [sensor_health_index]
    })

    # Generate prediction
    prediction = model.predict(input_data)

    # Display result
    st.success(
        f"Predicted Risk Score: {prediction[0]:.2f}"
    )

    st.info(
        "This prediction is generated using the trained "
        "Linear Regression model."
    )

st.caption(
    "Predictive Maintenance | Machine Learning Prototype"
)

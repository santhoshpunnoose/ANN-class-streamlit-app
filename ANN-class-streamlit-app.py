import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("ann_model.joblib")

st.title("🩺 Health Risk Level Prediction")
st.write("Enter patient data below to predict the risk level.")

# Input fields for numeric features
respiratory_rate = st.number_input("Respiratory Rate", min_value=0, max_value=60, step=1)
oxygen_saturation = st.number_input("Oxygen Saturation (%)", min_value=60, max_value=120, step=1)
o2_scale = st.number_input("O2 Scale", min_value=1, max_value=2, step=1)
systolic_bp = st.number_input("Systolic Blood Pressure", min_value=30, max_value=200, step=1)
heart_rate = st.number_input("Heart Rate", min_value=40, max_value=200, step=1)
temperature = st.number_input("Temperature (°C)", min_value=30.0, max_value=45.0, step=0.1)
on_oxygen = st.number_input("On Oxygen (1 = Yes, 0 = No)", min_value=0, max_value=1)

st.sidebar.markdown("""
### 🩺 About This App

This application predicts a patient's **health risk level** based on clinical input data using a trained **Artificial Neural Network (ANN)** model. It is designed to support healthcare professionals in identifying patients at elevated risk and prioritizing interventions.

**How it works:**
- Enter patient vitals and consciousness level
- The model processes the data using a pre-trained pipeline
- The predicted risk level is displayed instantly

This tool was developed to enhance decision-making in hospital settings and promote proactive care planning. Please ensure all inputs are accurate for best results.
""")

# Input for categorical feature
consciousness = st.selectbox("Consciousness Level", options=["A = Alert", "P = Pain response", "C = Confusion", "V = Verbal", "U = Unresponsive"])

# Submit button
if st.button("Predict Risk Level"):
    # Create input DataFrame
    input_data = pd.DataFrame([{
        "Respiratory_Rate": respiratory_rate,
        "Oxygen_Saturation": oxygen_saturation,
        "O2_Scale": o2_scale,
        "Systolic_BP": systolic_bp,
        "Heart_Rate": heart_rate,
        "Temperature": temperature,
        "On_Oxygen": on_oxygen,
        "Consciousness": consciousness
    }])

    # Make prediction
    prediction = model.predict(input_data)
    st.success(f"✅ Predicted Risk Level: **{prediction[0]}**")

st.markdown("---")
st.markdown("Created by Santhosh | Powered by Streamlit & scikit-learn")
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configure Streamlit App Layout
st.set_page_config(page_title="Traffic Congestion Predictive System", layout="wide", page_icon="🚦")

# Load Saved Models
@st.cache_resource
def load_models():
    classifier = joblib.load('xgb_classifier.joblib')
    regressor = joblib.load('xgb_regressor.joblib')
    encoder = joblib.load('label_encoder.joblib')
    return classifier, regressor, encoder

try:
    xgb_class, xgb_reg, le = load_models()
    model_loaded = True
except Exception as e:
    st.error(f"Failed to load models: {e}")
    model_loaded = False

# Page Title
st.title("🚦 Urban Spatio-Temporal Traffic Congestion Predictive System")
st.markdown("Predict traffic volumes and congestion situations dynamically to enable smart city actions.")

if model_loaded:
    # Sidebar inputs
    st.sidebar.header("1. Real-Time Inputs")

    car_count = st.sidebar.number_input("Car Count", min_value=0, max_value=500, value=65)
    bike_count = st.sidebar.number_input("Bike Count", min_value=0, max_value=200, value=12)
    bus_count = st.sidebar.number_input("Bus Count", min_value=0, max_value=100, value=13)
    truck_count = st.sidebar.number_input("Truck Count", min_value=0, max_value=100, value=18)

    st.sidebar.header("2. Temporal Parameters")
    hour = st.sidebar.slider("Hour of Day (24h)", 0, 23, 12)
    minute = st.sidebar.slider("Minute", 0, 45, 0, step=15)
    day_of_week = st.sidebar.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])

    st.sidebar.header("3. Historical Lags (Traffic Volume)")
    lag_15min = st.sidebar.number_input("Volume 15 Mins Ago", min_value=0, max_value=500, value=100)
    lag_1hour = st.sidebar.number_input("Volume 1 Hour Ago", min_value=0, max_value=500, value=110)
    lag_1week = st.sidebar.number_input("Volume 1 Week Ago", min_value=0, max_value=500, value=105)

    # Process Features
    # Cyclical hour encoding
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)

    # Cyclical day mapping
    day_mapping = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    day_num = day_mapping[day_of_week]
    day_sin = np.sin(2 * np.pi * day_num / 7.0)
    day_cos = np.cos(2 * np.pi * day_num / 7.0)

    # Package features in matching sequence
    features = pd.DataFrame([[
        car_count, bike_count, bus_count, truck_count,
        hour, minute, hour_sin, hour_cos,
        day_num, day_sin, day_cos,
        lag_15min, lag_1hour, lag_1week
    ]], columns=[
        'CarCount', 'BikeCount', 'BusCount', 'TruckCount',
        'Hour', 'Minute', 'Hour_sin', 'Hour_cos',
        'Day_num', 'Day_sin', 'Day_cos',
        'Lag_15min', 'Lag_1hour', 'Lag_1week'
    ])

    # Model Inference
    vol_pred = xgb_reg.predict(features)[0]
    class_encoded = xgb_class.predict(features)[0]
    situation_pred = le.inverse_transform([class_encoded])[0]

    # Layout Columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔮 Predictive Dashboard")
        st.metric(label="Predicted Total 15-Min Traffic Volume", value=f"{int(round(vol_pred))} Vehicles")

        # Situation visual alert - FIXED KEYWORD ARGUMENT
        status_colors = {"low": "#2ecc71", "normal": "#3498db", "high": "#f1c40f", "heavy": "#e74c3c"}
        html_string = f'<div style="padding:15px; border-radius:10px; background-color:{status_colors.get(situation_pred, "#ccc")}; color:white; font-weight:bold; font-size:20px; text-align:center;">Predicted Traffic Situation: {situation_pred.upper()}</div>'
        st.markdown(html_string, unsafe_allow_html=True)

        # Vehicle Composition metrics
        st.write("")
        st.write("**Active Road Distribution Ratio:**")
        heavy_vehicles = bus_count + truck_count
        personal_vehicles = car_count + bike_count
        ratio = float(heavy_vehicles / personal_vehicles) if personal_vehicles > 0 else 0.0
        st.progress(min(1.0, max(0.0, ratio)))
        st.caption(f"Heavy-to-Personal Vehicle ratio: {ratio:.3f}")

    with col2:
        st.subheader("🛠️ Recommended Corrective Action Plan")
        if situation_pred in ["high", "heavy"]:
            st.warning("⚠️ HIGH CONGESTION DETECTED. Execute immediate mitigation:")
            st.write("- **Dynamic Lane Activation:** Dedicate express lanes exclusively to Buses or High-Occupancy Vehicles (HOVs).")
            st.write("- **Traffic Signal Adjustment:** Extend transit green-light cycles by 20% on the congested corridor.")
            st.write("- **Smart Commercial Routing:** Restrict heavy logistics (Trucks) from exiting into this corridor during peak windows.")
        else:
            st.success("✅ Regular traffic flow. Maintain normal operations:")
            st.write("- **Continuous Monitoring:** Maintain routine adaptive signals.")
            st.write("- **Logistical Clearance:** Allow unlimited freight distribution cycles.")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import altair as alt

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

# Load preprocessed validation data for batch analysis
@st.cache_data
def load_data():
    if os.path.exists('traffic_engineered_corrected.csv'):
        df = pd.read_csv('traffic_engineered_corrected.csv')
        df_test = df[df['Actual_Month'] == 2].copy()
        return df_test
    return None

test_df = load_data()

# Page Title
st.title("🚦 Urban Spatio-Temporal Traffic Congestion Predictive System")
st.markdown("Predict traffic volumes and congestion situations dynamically to enable smart city actions.")

if model_loaded:
    tab1, tab2, tab3 = st.tabs(["🔮 Real-Time Predictor", "📅 Weekly Trends", "🚗 Vehicle Distributions"])

    # --- TAB 1: REAL-TIME PREDICTOR ---
    with tab1:
        st.subheader("Real-Time Parameter Configuration")
        col_left, col_right = st.columns([1, 2])

        with col_left:
            car_count = st.number_input("Car Count", min_value=0, max_value=500, value=65, key="rt_car")
            bike_count = st.number_input("Bike Count", min_value=0, max_value=200, value=12, key="rt_bike")
            bus_count = st.number_input("Bus Count", min_value=0, max_value=100, value=13, key="rt_bus")
            truck_count = st.number_input("Truck Count", min_value=0, max_value=100, value=18, key="rt_truck")

            hour = st.slider("Hour of Day (24h)", 0, 23, 12, key="rt_hour")
            minute = st.slider("Minute", 0, 45, 0, step=15, key="rt_minute")
            day_of_week = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], key="rt_dow")

            lag_15min = st.number_input("Volume 15 Mins Ago", min_value=0, max_value=500, value=100, key="rt_lag15")
            lag_1hour = st.number_input("Volume 1 Hour Ago", min_value=0, max_value=500, value=110, key="rt_lag1h")
            lag_1week = st.number_input("Volume 1 Week Ago", min_value=0, max_value=500, value=105, key="rt_lag1w")

        hour_sin = np.sin(2 * np.pi * hour / 24.0)
        hour_cos = np.cos(2 * np.pi * hour / 24.0)

        day_mapping = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
        day_num = day_mapping[day_of_week]
        day_sin = np.sin(2 * np.pi * day_num / 7.0)
        day_cos = np.cos(2 * np.pi * day_num / 7.0)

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

        vol_pred = xgb_reg.predict(features)[0]
        class_encoded = xgb_class.predict(features)[0]
        situation_pred = le.inverse_transform([class_encoded])[0]

        with col_right:
            st.subheader("🔮 Live Inference Outputs")
            st.metric(label="Predicted Total 15-Min Traffic Volume", value=f"{int(round(vol_pred))} Vehicles")

            status_colors = {"low": "#2ecc71", "normal": "#3498db", "high": "#f1c40f", "heavy": "#e74c3c"}
            html_string = f'<div style="padding:15px; border-radius:10px; background-color:{status_colors.get(situation_pred, "#ccc")}; color:white; font-weight:bold; font-size:20px; text-align:center;">Predicted Traffic Situation: {situation_pred.upper()}</div>'
            st.markdown(html_string, unsafe_allow_html=True)

            st.write("")
            st.write("**Active Road Distribution Ratio:**")
            heavy_vehicles = bus_count + truck_count
            personal_vehicles = car_count + bike_count
            ratio = float(heavy_vehicles / personal_vehicles) if personal_vehicles > 0 else 0.0
            st.progress(min(1.0, max(0.0, ratio)))
            st.caption(f"Heavy-to-Personal Vehicle ratio: {ratio:.3f}")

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

    # --- TAB 2: WEEKLY TRENDS (BATCH PREDICTIONS) ---
    with tab2:
        st.subheader("📅 Predicted Traffic Volume & Congestion Over a 7-Day Window")
        if test_df is not None:
            feature_cols = [
                'CarCount', 'BikeCount', 'BusCount', 'TruckCount',
                'Hour', 'Minute', 'Hour_sin', 'Hour_cos',
                'Day_num', 'Day_sin', 'Day_cos',
                'Lag_15min', 'Lag_1hour', 'Lag_1week'
            ]

            test_batch = test_df.copy()
            test_batch['Predicted_Volume'] = xgb_reg.predict(test_batch[feature_cols])
            test_batch['Predicted_Class'] = le.inverse_transform(xgb_class.predict(test_batch[feature_cols]))

            # Sample every hour to keep the plot responsive
            weekly_predictions = test_batch.head(672).iloc[::4].copy().reset_index(drop=True)

            days_indices = (weekly_predictions.index * 4 // 96) + 1
            hours = weekly_predictions['Hour']
            minutes = weekly_predictions['Minute']

            timeline_labels = [f"D{d} {h:02d}:{m:02d}" for d, h, m in zip(days_indices, hours, minutes)]
            weekly_predictions['Timeline'] = timeline_labels
            weekly_predictions['Sequence_Index'] = weekly_predictions.index

            # Annotate Peak Times: Morning Commute (7 AM - 9 AM) and Evening Commute (4 PM - 6 PM)
            weekly_predictions['Is_Peak'] = np.where(
                ((weekly_predictions['Hour'] >= 7) & (weekly_predictions['Hour'] <= 9)) |
                ((weekly_predictions['Hour'] >= 16) & (weekly_predictions['Hour'] <= 18)),
                'Commute Peak (Morning/Evening)', 'Normal Hours'
            )

            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Peak Predicted Volume", f"{int(weekly_predictions['Predicted_Volume'].max())} Vehicles")
            col_m2.metric("Average Predicted Volume", f"{int(weekly_predictions['Predicted_Volume'].mean())} Vehicles")

            heavy_pct = (weekly_predictions['Predicted_Class'] == 'heavy').mean() * 100
            col_m3.metric("Congested Interval Ratio", f"{(heavy_pct):.1f}%")

            st.write("**Hourly Predicted Traffic Volume and Congestion Status (Day 1 to Day 7):**")
            st.info("💡 Morning peaks (07:00-09:00) and Evening peaks (16:00-18:00) are explicitly annotated with highlighted commute symbols.")

            color_scale = alt.Scale(
                domain=['heavy', 'high', 'normal', 'low'],
                range=['#e74c3c', '#f1c40f', '#2ecc71', '#3498db']
            )

            base = alt.Chart(weekly_predictions).encode(
                x=alt.X('Timeline:N', title="Timeline (Day 1 to Day 7)", 
                        sort=alt.EncodingSortField(field='Sequence_Index', order='ascending'),
                        axis=alt.Axis(labelAngle=-90, labelOverlap=True))
            )

            volume_line = base.mark_line(color='#7f8c8d', opacity=0.7, strokeWidth=2).encode(
                y=alt.Y('Predicted_Volume:Q', title="Total Predicted Volume (Vehicles)")
            )

            # Highlight Peak Markers with larger sizes and distinct border designs
            congestion_points = base.mark_circle(size=70, opacity=0.9).encode(
                y='Predicted_Volume:Q',
                color=alt.Color('Predicted_Class:N', scale=color_scale, title="Congestion Level"),
                tooltip=['Timeline:N', 'Predicted_Volume:Q', 'Predicted_Class:N', 'Is_Peak:N']
            )

            # Add explicit Peak indicators on top of the chart
            peak_indicators = base.mark_point(shape='triangle-up', size=110, color='#e67e22', filled=True).encode(
                y='Predicted_Volume:Q',
                tooltip=['Timeline:N', 'Predicted_Volume:Q', 'Is_Peak:N']
            ).transform_filter(
                alt.datum.Is_Peak == 'Commute Peak (Morning/Evening)'
            )

            final_chart = alt.layer(volume_line, congestion_points, peak_indicators).properties(
                width=1100, height=420
            ).interactive()

            st.altair_chart(final_chart, use_container_width=True)

            st.write("**Congestion Situation Frequency:**")
            situation_counts = weekly_predictions['Predicted_Class'].value_counts().reset_index()
            situation_counts.columns = ['Predicted Situation', 'Interval Occurrences']
            st.bar_chart(situation_counts.set_index('Predicted Situation'))
        else:
            st.info("To view Weekly Trends, upload 'traffic_engineered_corrected.csv' to your deployment directory.")

    # --- TAB 3: VEHICLE DISTRIBUTIONS ---
    with tab3:
        st.subheader("🚗 Hourly Vehicle Distribution Analysis")
        if test_df is not None:
            hourly_dist = test_df.groupby('Hour')[['CarCount', 'BikeCount', 'BusCount', 'TruckCount']].mean()
            st.write("**Average Hourly Vehicle Type Breakdown:**")
            st.bar_chart(hourly_dist)
            st.info("💡 Notice how commercial logistics (Trucks & Buses) remain elevated in the early morning and late night, whereas personal transport (Cars) spikes during morning and afternoon commute hours.")
        else:
            st.info("To view Vehicle Distributions, upload 'traffic_engineered_corrected.csv' to your deployment directory.")

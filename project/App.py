# app.py
# Streamlit Web Application for Rainfall Prediction

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Rainfall Predictor",
    page_icon="🌧️",
    layout="wide"
)

# Load the trained model and scaler
@st.cache_resource
def load_model():
    try:
        with open('rainfall_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please run 'rainfall_model.py' first.")
        return None, None

model, scaler = load_model()

# Title and description
st.title("🌧️ Rainfall Prediction System")
st.markdown("""
This application predicts whether it will rain based on weather conditions.
Enter the weather parameters below to get a prediction.
""")

# Create two columns for input
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Temperature & Pressure")
    pressure = st.number_input(
        "Atmospheric Pressure (hPa)", 
        min_value=900.0, 
        max_value=1100.0, 
        value=1020.0,
        help="Normal atmospheric pressure is around 1013 hPa"
    )
    
    maxtemp = st.number_input(
        "Maximum Temperature (°C)", 
        min_value=-10.0, 
        max_value=50.0, 
        value=25.0
    )
    
    temparature = st.number_input(
        "Current Temperature (°C)", 
        min_value=-10.0, 
        max_value=50.0, 
        value=20.0
    )
    
    mintemp = st.number_input(
        "Minimum Temperature (°C)", 
        min_value=-10.0, 
        max_value=50.0, 
        value=15.0
    )
    
    dewpoint = st.number_input(
        "Dew Point (°C)", 
        min_value=-10.0, 
        max_value=40.0, 
        value=12.0,
        help="Temperature at which air becomes saturated with moisture"
    )

with col2:
    st.subheader("🌤️ Weather Conditions")
    humidity = st.slider(
        "Humidity (%)", 
        min_value=0, 
        max_value=100, 
        value=70,
        help="Amount of moisture in the air"
    )
    
    cloud = st.slider(
        "Cloud Cover (%)", 
        min_value=0, 
        max_value=100, 
        value=50,
        help="Percentage of sky covered by clouds"
    )
    
    sunshine = st.number_input(
        "Sunshine Duration (hours)", 
        min_value=0.0, 
        max_value=24.0, 
        value=8.0,
        help="Hours of sunshine during the day"
    )
    
    winddirection = st.number_input(
        "Wind Direction (degrees)", 
        min_value=0, 
        max_value=360, 
        value=180,
        help="Direction from which wind is blowing (0-360 degrees)"
    )
    
    windspeed = st.number_input(
        "Wind Speed (km/h)", 
        min_value=0.0, 
        max_value=200.0, 
        value=20.0
    )

# Prediction button
st.markdown("---")
if st.button("🔮 Predict Rainfall", type="primary", use_container_width=True):
    if model is not None and scaler is not None:
        # Create input dataframe
        input_data = pd.DataFrame({
            'pressure': [pressure],
            'maxtemp': [maxtemp],
            'temparature': [temparature],
            'mintemp': [mintemp],
            'dewpoint': [dewpoint],
            'humidity': [humidity],
            'cloud': [cloud],
            'sunshine': [sunshine],
            'winddirection': [winddirection],
            'windspeed': [windspeed]
        })
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        # Display results
        st.markdown("---")
        st.subheader("📋 Prediction Results")
        
        col3, col4 = st.columns(2)
        
        with col3:
            if prediction == 1:
                st.success("### ☔ It will likely RAIN")
                st.metric("Rain Probability", f"{probability[1]*100:.1f}%")
            else:
                st.info("### ☀️ It will likely be DRY")
                st.metric("No Rain Probability", f"{probability[0]*100:.1f}%")
        
        with col4:
            st.markdown("#### 🎯 Confidence Levels")
            st.progress(float(probability[1]), text=f"Rain: {probability[1]*100:.1f}%")
            st.progress(float(probability[0]), text=f"No Rain: {probability[0]*100:.1f}%")
        
        # Weather summary
        st.markdown("---")
        st.subheader("📝 Weather Summary")
        st.markdown(f"""
        - **Pressure**: {pressure} hPa {'(Low - unstable)' if pressure < 1010 else '(Normal)' if pressure < 1020 else '(High - stable)'}
        - **Temperature Range**: {mintemp}°C - {maxtemp}°C
        - **Humidity**: {humidity}% {'(Very High)' if humidity > 80 else '(High)' if humidity > 60 else '(Moderate)'}
        - **Cloud Cover**: {cloud}% {'(Overcast)' if cloud > 75 else '(Partly Cloudy)' if cloud > 25 else '(Clear)'}
        - **Wind Speed**: {windspeed} km/h
        """)

# Sidebar with information
st.sidebar.header("ℹ️ About")
st.sidebar.info("""
**Rainfall Prediction ML Model**

This app uses a Random Forest classifier trained on historical weather data to predict rainfall.

**Features Used:**
- Atmospheric Pressure
- Temperature (Max, Current, Min)
- Dew Point
- Humidity
- Cloud Cover
- Sunshine Duration
- Wind Direction & Speed

**Model Performance:**
The model achieves high accuracy on test data by analyzing patterns in weather conditions.
""")

st.sidebar.markdown("---")
st.sidebar.markdown("Made with ❤️ using Streamlit")

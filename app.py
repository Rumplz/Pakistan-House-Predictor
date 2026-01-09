import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Load the trained model
# (Make sure 'house_price_model.pkl' is in the same folder as this script)
model = joblib.load('house_price_model.pkl')

# 2. App Title and Description
st.title("🏡 Pakistani House Price Predictor")
st.write("Enter the property details below to get an estimated market value.")

# --- USER INPUTS ---

# Create two columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    city = st.selectbox("City", ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad"])
    prop_type = st.selectbox("Property Type", ["House", "Flat", "Upper Portion", "Lower Portion", "Farm House", "Penthouse"])
    location = st.text_input("Location Name (e.g., DHA Defence, Bahria Town)", "DHA Defence")

with col2:
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=3)
    baths = st.number_input("Baths", min_value=1, max_value=20, value=3)

# --- AREA INPUT (With Unit Conversion) ---
st.subheader("📏 Area Size")
col_area, col_unit = st.columns([2, 1])

with col_area:
    area_input = st.number_input("Size", min_value=1.0, value=10.0)
with col_unit:
    area_unit = st.selectbox("Unit", ["Marla", "Kanal", "Square Yards"])

# Convert everything to 'Marla' because that's what the model learned
if area_unit == "Kanal":
    area_marla = area_input * 20
elif area_unit == "Square Yards":
    area_marla = area_input / 30.25  # Approx conversion
else:
    area_marla = area_input

# --- COORDINATES INPUT ---
st.subheader("📍 Precise Location (GPS)")
st.caption("This is critical for accuracy! Go to Google Maps, right-click a house, and copy the numbers.")
col_lat, col_lon = st.columns(2)

with col_lat:
    # Default to a spot in Lahore
    lat = st.number_input("Latitude", value=31.48) 
with col_lon:
    lon = st.number_input("Longitude", value=74.39)

# --- PREDICTION BUTTON ---
if st.button("💰 Predict Price"):
    # 1. Prepare the data exactly like the training data
    input_data = pd.DataFrame({
        'location': [location],
        'baths': [baths],
        'bedrooms': [bedrooms],
        'Area': [area_marla],  # Use the converted Marla value
        'latitude': [lat],
        'longitude': [lon],
        'property_type': [prop_type],
        'city': [city]
    })

    # 2. Make Prediction (Log Scale -> Normal Scale)
    prediction_log = model.predict(input_data)
    prediction = np.expm1(prediction_log)[0]

    # 3. Show Result
    st.success(f"Estimated Price: PKR {prediction:,.0f}")
    
    # Helper to show readable millions/crores
    crores = prediction / 10000000
    st.info(f"That is approximately **{crores:.2f} Crore**")
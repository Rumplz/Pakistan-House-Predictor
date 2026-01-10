import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import gdown

# -------------------------------
# Load model from Google Drive
# -------------------------------
MODEL_PATH = "house_price_model.pkl"
MODEL_URL = "https://drive.google.com/uc?id=1UT3QJrjFEu8xbjuXi2jLQY3gqj3p6-IK"

if not os.path.exists(MODEL_PATH):
    st.info("Downloading model, please wait...")
    gdown.download(MODEL_URL, MODEL_PATH, quiet=False)

model = joblib.load(MODEL_PATH)

# -------------------------------
# App Title
# -------------------------------
st.title("🏡 Pakistani House Price Predictor")
st.write("Enter the property details below to get an estimated market value.")

# -------------------------------
# User Inputs
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    city = st.selectbox(
        "City",
        ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad"]
    )

    prop_type = st.selectbox(
        "Property Type",
        ["House", "Flat", "Upper Portion", "Lower Portion", "Farm House", "Penthouse"]
    )

    location = st.text_input(
        "Location Name",
        "DHA Defence"
    )

with col2:
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=3)
    baths = st.number_input("Baths", min_value=1, max_value=20, value=3)

# -------------------------------
# Area input
# -------------------------------
st.subheader("📏 Area Size")
col_area, col_unit = st.columns([2, 1])

with col_area:
    area_input = st.number_input("Size", min_value=1.0, value=10.0)

with col_unit:
    area_unit = st.selectbox("Unit", ["Marla", "Kanal", "Square Yards"])

if area_unit == "Kanal":
    area_marla = area_input * 20
elif area_unit == "Square Yards":
    area_marla = area_input / 30.25
else:
    area_marla = area_input

# -------------------------------
# Optional GPS Section
# -------------------------------
st.subheader("📍 Precise Location")

use_gps = st.checkbox(
    "Enable precise location using GPS coordinates",
    value=False
)

if use_gps:
    col_lat, col_lon = st.columns(2)

    with col_lat:
        lat = st.number_input("Latitude", value=31.48)

    with col_lon:
        lon = st.number_input("Longitude", value=74.39)
else:
    # Safe default values when GPS is disabled
    lat = 0.0
    lon = 0.0

# -------------------------------
# Prediction
# -------------------------------
if st.button("💰 Predict Price"):
    input_data = pd.DataFrame({
        "location": [location],
        "baths": [baths],
        "bedrooms": [bedrooms],
        "Area": [area_marla],
        "latitude": [lat],
        "longitude": [lon],
        "property_type": [prop_type],
        "city": [city]
    })

    prediction_log = model.predict(input_data)
    prediction = np.expm1(prediction_log)[0]

    st.success(f"Estimated Price PKR {prediction:,.0f}")

    crores = prediction / 10000000
    st.info(f"Approximately {crores:.2f} Crore")

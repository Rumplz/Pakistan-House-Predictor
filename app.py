import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import urllib.request

# ----------------------------
# Download model & locations
# ----------------------------
MODEL_PATH = "house_price_model.pkl"
MODEL_URL = "https://drive.google.com/uc?export=download&id=1UT3QJrjFEu8xbjuXi2jLQY3gqj3p6-IK"

LOCATIONS_PATH = "locations.pkl"
LOCATIONS_URL = "https://drive.google.com/drive/folders/1kAk52_EGsuOh2nsqHxs1cU_CmGuDKQzy"  # replace with your ID

if not os.path.exists(MODEL_PATH):
    st.info("Downloading model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

if not os.path.exists(LOCATIONS_PATH):
    st.info("Downloading location list...")
    urllib.request.urlretrieve(LOCATIONS_URL, LOCATIONS_PATH)

# Load model and locations
model = joblib.load(MODEL_PATH)
locations_list = joblib.load(LOCATIONS_PATH)

# ----------------------------
# City default coordinates
# ----------------------------
CITY_COORDS = {
    "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011),
    "Islamabad": (33.6844, 73.0479),
    "Rawalpindi": (33.5651, 73.0169),
    "Faisalabad": (31.4180, 73.0790)
}

# ----------------------------
# App UI
# ----------------------------
st.title("🏡 Pakistani House Price Predictor")
st.write("Enter property details to estimate market value.")

# ----------------------------
# User Inputs
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    city = st.selectbox("City", list(CITY_COORDS.keys()))
    prop_type = st.selectbox("Property Type", ["House", "Flat", "Upper Portion", "Lower Portion", "Farm House", "Penthouse"])
    
    # ----------------------------
    # Searchable Location Dropdown
    # ----------------------------
    search_text = st.text_input("Search Location")
    
    if search_text:
        filtered_locations = [loc for loc in locations_list if search_text.lower() in loc.lower()]
    else:
        filtered_locations = locations_list

    if filtered_locations:
        location = st.selectbox("Select Location", filtered_locations)
    else:
        st.warning("No matching location found")
        location = st.selectbox("Select Location", locations_list[:50])  # fallback first 50

with col2:
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=7, value=3)
    baths = st.number_input("Baths", min_value=1, max_value=6, value=3)

# ----------------------------
# Area Input
# ----------------------------
st.subheader("📏 Area Size")
col_area, col_unit = st.columns([2, 1])
with col_area:
    area_input = st.number_input("Size", min_value=90.75, max_value=605.0, value=200.0)
with col_unit:
    area_unit = st.selectbox("Unit", ["Marla", "Kanal", "Square Yards"])

# Convert to Marla
if area_unit == "Kanal":
    area_marla = area_input * 20
elif area_unit == "Square Yards":
    area_marla = area_input / 30.25
else:
    area_marla = area_input

# ----------------------------
# GPS Coordinates (optional)
# ----------------------------
st.subheader("📍 Precise Location")
use_gps = st.checkbox("Use exact GPS coordinates", value=False)

if use_gps:
    col_lat, col_lon = st.columns(2)
    with col_lat:
        lat = st.number_input("Latitude", value=CITY_COORDS[city][0])
    with col_lon:
        lon = st.number_input("Longitude", value=CITY_COORDS[city][1])
else:
    lat, lon = CITY_COORDS[city]

# ----------------------------
# Prediction
# ----------------------------
if st.button("💰 Predict Price"):
    input_df = pd.DataFrame({
        "location": [location],
        "baths": [baths],
        "bedrooms": [bedrooms],
        "Area": [area_marla],
        "latitude": [lat],
        "longitude": [lon],
        "property_type": [prop_type],
        "city": [city]
    })

    # Reverse log1p target transformation
    prediction = np.expm1(model.predict(input_df))[0]

    st.success(f"Estimated Price: PKR {prediction:,.0f}")
    st.info(f"Approximately {prediction / 1e7:.2f} Crore")

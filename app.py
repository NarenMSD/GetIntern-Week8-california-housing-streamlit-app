import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="California Real Estate Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 Real Estate Property Price Predictor")
st.caption("Week 8 Capstone (from Week 7) • Random Forest Regressor (Test R² = 0.8048)")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()

PRESETS = {
    "Custom Input": {"MedInc": 5.0, "HouseAge": 25, "AveRooms": 5.5, "AveBedrms": 1.05, "Population": 1200, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.24},
    "LA Apartment": {"MedInc": 3.2, "HouseAge": 32, "AveRooms": 4.1, "AveBedrms": 1.05, "Population": 1450, "AveOccup": 3.1, "Latitude": 34.05, "Longitude": -118.24},
    "Bay Area Family Home": {"MedInc": 6.8, "HouseAge": 18, "AveRooms": 6.3, "AveBedrms": 1.10, "Population": 820, "AveOccup": 2.7, "Latitude": 37.77, "Longitude": -122.42},
    "Coastal Premium": {"MedInc": 11.5, "HouseAge": 8, "AveRooms": 7.8, "AveBedrms": 1.12, "Population": 640, "AveOccup": 2.3, "Latitude": 34.02, "Longitude": -118.50},
    "Inland Low-Income": {"MedInc": 2.1, "HouseAge": 45, "AveRooms": 4.6, "AveBedrms": 1.02, "Population": 2100, "AveOccup": 4.2, "Latitude": 36.75, "Longitude": -119.77},
}

preset_name = st.selectbox("Load Sample California Profile", list(PRESETS.keys()))
defaults = PRESETS[preset_name]

st.subheader("Property & Block-Group Parameters")
col1, col2 = st.columns(2)

with col1:
    med_inc = st.slider("Median Income ($10k units)", 0.5, 15.0, float(defaults["MedInc"]), step=0.1)
    house_age = st.slider("Median House Age (years)", 1, 52, int(defaults["HouseAge"]))
    ave_rooms = st.slider("Avg Rooms per Household", 1.5, 12.0, float(defaults["AveRooms"]), step=0.1)
    ave_bedrms = st.slider("Avg Bedrooms per Household", 0.5, 3.0, float(defaults["AveBedrms"]), step=0.05)

with col2:
    population = st.slider("Block Group Population", 50, 5000, int(defaults["Population"]), step=50)
    ave_occup = st.slider("Avg Household Size", 1.0, 8.0, float(defaults["AveOccup"]), step=0.1)
    latitude = st.slider("Latitude", 32.5, 42.0, float(defaults["Latitude"]), step=0.01)
    longitude = st.slider("Longitude", -124.3, -114.3, float(defaults["Longitude"]), step=0.01)

input_df = pd.DataFrame([{
    "MedInc": med_inc,
    "HouseAge": house_age,
    "AveRooms": ave_rooms,
    "AveBedrms": ave_bedrms,
    "Population": population,
    "AveOccup": ave_occup,
    "Latitude": latitude,
    "Longitude": longitude,
}])

pred_100k = float(model.predict(input_df)[0])
pred_usd = pred_100k * 100_000

st.divider()
st.subheader("Estimated Property Valuation")
st.metric("Predicted Median House Value", f"${pred_usd:,.0f}")

if ave_bedrms >= 2.0:
    st.warning("Out-of-distribution notice: Training data reflects block-group averages (95th percentile AveBedrms is 1.28).")
if pred_100k >= 4.95:
    st.info("Note: California Housing dataset target values are capped at $500,001.")

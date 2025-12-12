import streamlit as st
import pandas as pd
import joblib

# Load trained models
clf_model = joblib.load("../models/classification_model.pkl")
reg_model = joblib.load("../models/regression_model.pkl")

st.title("🏡 Real Estate Investment Advisor")
st.write("Predict whether a property is a good investment and its expected value after 5 years.")

# User Input
st.header("Enter Property Details")

size = st.number_input("Size (Sq Ft)", min_value=300)
bhk = st.number_input("BHK", min_value=1, max_value=10)
price = st.number_input("Current Price (Lakhs)", min_value=5)

year_built = st.number_input("Year Built", min_value=1950, max_value=2025)
schools = st.number_input("Nearby Schools", min_value=0)
hospitals = st.number_input("Nearby Hospitals", min_value=0)
transport = st.selectbox("Public Transport Accessibility", ["Low", "Medium", "High", "Very High"])
parking = st.number_input("Parking Space", min_value=0, max_value=5)

# Encoding for transport
transport_map = {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}

# Predict Button
if st.button("Predict"):

    input_data = pd.DataFrame({
        "Size_in_SqFt": [size],
        "BHK": [bhk],
        "Price_in_Lakhs": [price],
        "Year_Built": [year_built],
        "Nearby_Schools": [schools],
        "Nearby_Hospitals": [hospitals],
        "Public_Transport_Accessibility": [transport_map[transport]],
        "Parking_Space": [parking]
    })

    # Feature Engineering
    input_data["Price_per_SqFt"] = input_data["Price_in_Lakhs"] * 100000 / input_data["Size_in_SqFt"]
    input_data["Age_of_Property"] = 2025 - input_data["Year_Built"]

    # Classification
    invest_pred = clf_model.predict(input_data)[0]

    # Regression
    future_price = reg_model.predict(input_data)[0]

    # Output
    st.subheader("📌 Prediction Results")

    if invest_pred == 1:
        st.success("✔ This is a GOOD Investment")
    else:
        st.error("✘ This is NOT a Good Investment")

    st.info(f"📈 Estimated Price After 5 Years: **₹ {future_price:.2f} Lakhs**")

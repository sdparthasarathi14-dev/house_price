import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("House Price Prediction App")

st.write("Enter house details to predict price")

# User Inputs
square_footage = st.number_input("Square Footage", value=2000)
bedrooms = st.number_input("Bedrooms", value=3)
bathrooms = st.number_input("Bathrooms", value=2)
year_built = st.number_input("Year Built", value=2005)
lot_size = st.number_input("Lot Size", value=3000)
garage_size = st.number_input("Garage Size", value=1)
neighborhood = st.number_input("Neighborhood Quality", value=5)

# Prediction
if st.button("Predict Price"):
    input_data = np.array([[square_footage, bedrooms, bathrooms, year_built,
                            lot_size, garage_size, neighborhood]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    # Reverse log if applied
    predicted_price = prediction[0]
    predicted_price = max(10000, min(predicted_price, 100000000))

    st.success(f"Predicted House Price: {predicted_price:.2f}")
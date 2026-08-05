import streamlit as st
import joblib
import numpy as np

# 1. Model and Scaler load chey
model = joblib.load('stock_model.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Stock Price Predictor", page_icon="📈")
st.title("📈 Stock Price Prediction")

st.write("Previous day data enter cheyi")

# 2. Input fields
col1, col2 = st.columns(2)
with col1:
    prev_open = st.number_input("Prev Open", min_value=0.0, format="%.2f")
    prev_high = st.number_input("Prev High", min_value=0.0, format="%.2f")
    prev_low = st.number_input("Prev Low", min_value=0.0, format="%.2f")
with col2:
    prev_close = st.number_input("Prev Close", min_value=0.0, format="%.2f")
    prev_volume = st.number_input("Prev Volume", min_value=0.0, format="%.0f")

# 3. Predict button
if st.button("Predict Next Close Price"):
    # IMPORTANT: Training lo 6 features use chesam. So ikkada kuda 6 create cheyali
    price_change = prev_close - prev_open # 6th feature

    # Order kuda training time lo unna order lo ne undali
    features = np.array([[prev_open, prev_high, prev_low, prev_close, prev_volume, price_change]])

    # Scale and Predict
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)

    st.success(f'### Predicted Next Close Price: ₹{prediction[0]:.2f}')
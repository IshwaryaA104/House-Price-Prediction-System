"""
Streamlit UI for the House Price Prediction System.
Start with: streamlit run app.py
"""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "outputs" / "house_price_model.joblib"

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction System")
st.write("Enter property details to get an estimated house price from the trained Linear Regression model.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

if model is None:
    st.warning("The trained model was not found. First run `python train_model.py` in the project folder.")
else:
    st.subheader("Property Details")
    col1, col2 = st.columns(2)
    with col1:
        area = st.number_input("Area (square feet)", min_value=200, max_value=10000, value=1200, step=50)
        bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5], index=2)
    with col2:
        bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
        age = st.number_input("Property age (years)", min_value=0, max_value=100, value=5)
    location = st.selectbox("Location", ["Chennai", "Coimbatore", "Madurai", "Trichy", "Salem"])

    if st.button("Predict House Price", type="primary"):
        input_data = pd.DataFrame([{
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "location": location,
        }])
        predicted_price = float(model.predict(input_data)[0])
        st.success(f"Estimated House Price: ₹{predicted_price:,.0f}")
        st.caption("This is a learning-project estimate, not a property valuation or financial advice.")

st.divider()
st.caption("Educational demo using a synthetic sample dataset. Actual property prices depend on many additional factors.")

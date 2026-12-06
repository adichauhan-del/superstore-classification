
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Superstore Category Prediction",
    page_icon="🛒",
    layout="centered"
)

# Load trained model
MODEL_PATH = Path(__file__).parent / "best_superstore_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Keep best_superstore_model.pkl beside app.py.")
    st.stop()

# Application title
st.title("🛒 Superstore Product Category Prediction")
st.write(
    "Enter the order and sales information below "
    "to predict the product category."
)

st.info(
    "This is an educational machine-learning demonstration. "
    "Predictions are based on the supplied Superstore dataset."
)

# Input form
with st.form("prediction_form"):

    st.subheader("Order Information")

    col1, col2 = st.columns(2)

    with col1:
        ship_mode = st.selectbox(
            "Ship Mode",
            ["Standard Class", "Second Class",
             "First Class", "Same Day"]
        )

        segment = st.selectbox(
            "Customer Segment",
            ["Consumer", "Corporate", "Home Office"]
        )

        city = st.text_input("City", value="Philadelphia")

        state = st.text_input("State", value="Pennsylvania")

        postal_code = st.text_input(
            "Postal Code",
            value="19143",
            max_chars=10
        )

    with col2:
        region = st.selectbox(
            "Region",
            ["Central", "East", "South", "West"]
        )

        sales = st.number_input(
            "Sales",
            min_value=0.01,
            value=100.0
        )

        quantity = st.number_input(
            "Quantity",
            min_value=1,
            max_value=100,
            value=3
        )

        discount = st.number_input(
            "Discount",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05
        )

        profit = st.number_input(
            "Profit",
            min_value=-10000.0,
            max_value=10000.0,
            value=20.0
        )

    submitted = st.form_submit_button(
        "Predict Product Category"
    )

# Prediction
if submitted:

    new_data = pd.DataFrame([{
        "Ship Mode": ship_mode,
        "Segment": segment,
        "Country": "United States",
        "City": city,
        "State": state,
        "Postal Code": postal_code.strip(),
        "Region": region,
        "Sales": sales,
        "Quantity": quantity,
        "Discount": discount,
        "Profit": profit
    }])

    try:
        prediction = model.predict(new_data)[0]

        st.success("Prediction Completed!")

        st.subheader("Predicted Product Category")

        st.header(f"📦 {prediction}")

        st.write("Entered Order Information:")
        st.dataframe(new_data, use_container_width=True)

    except Exception as error:
        st.error(f"Prediction failed: {error}")

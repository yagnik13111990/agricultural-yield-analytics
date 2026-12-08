"""Streamlit interface for a locally running Crop Yield Intelligence API."""

from __future__ import annotations

import os

import httpx
import streamlit as st

st.markdown("""
<style>

/* Main page background */
.stApp {
    background-color: #111714;
}

/* Main page title */
h1 {
    color: #F1F4EF !important;
    font-size: 3.5rem !important;
    font-weight: 750 !important;
    letter-spacing: -1.5px;
    margin-bottom: 12px;
}

/* Captions */
.stCaption {
    color: #9BA99F !important;
    font-size: 18px !important;
}

/* Evaluation period and other normal text */
.stMarkdown p {
    color: #D0D9D1;
    font-size: 18px !important;
    line-height: 1.8;
}

/* Bold text */
.stMarkdown strong {
    color: #F1F4EF;
    font-weight: 700;
}

/* Metric cards */
.st-key-metric-card-1,
.st-key-metric-card-2,
.st-key-metric-card-3,
.st-key-metric-card-4 {
    background-color: #183D32;
    border: 1px solid #6D9B75;
    border-radius: 12px;
    padding: 18px;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    color: #D5E3D8;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #FFFFFF;
    font-weight: 650;
}

/* Horizontal separators */
hr {
    border-color: #34483B;
}

/* Input labels */
.stSelectbox label,
.stNumberInput label,
.stSlider label {
    color: #D5E3D8 !important;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)



API_URL = os.getenv("API_URL", "https://crop-yield-intelligence-api.onrender.com")

st.set_page_config(
    page_title= "Crop Yield Intelligence",
    page_icon= "🌱",
    layout= "wide"
)

st.title("Crop Yield Intelligence Platform")
st.caption("Estimate historical crop yield and inspect the model's intended scope.")

try:
    metadata = httpx.get(f"{API_URL}/metadata", timeout= 10).json()
except (httpx.HTTPError, ValueError):
    st.error(
        "The prediction API is not ready. Start the API and confirm the model "
        "artifacts exist."
    )
    st.stop()


left, right = st.columns(2)

with left:
    area = st.selectbox("Country", metadata["countries"])
    item = st.selectbox("Crop", metadata["crops"])
    year = st.slider(
        "Historical Year",
        metadata["supported_years"][0],
        metadata["supported_years"][1],
        metadata["supported_years"][1]
    )

with right:
    rainfall = st.number_input(
        "Annual rainfall (mm)",
        min_value=1.0,
        value=1200.0,
    )

    pesticides = st.number_input(
        "National pesticide use (tonnes)",
        min_value=0.0,
        value=100.0,
    )
    temperature = st.number_input(
        "Average temperature (°C)",
        min_value=-30.0,
        max_value=50.0,
        value=25.0,
    )


if st.button("Estimate Yield", type= "primary"):
    response = httpx.post(
        f"{API_URL}/predict",
        json = {
             "area": area,
            "item": item,
            "year": year,
            "average_rainfall_mm_per_year": rainfall,
            "pesticides_tonnes": pesticides,
            "average_temperature_c": temperature,
        },
        timeout= 30
    )

    if response.is_success:
        result = response.json()

        st.metric(
            "Estimated crop yield",
            f"{result['prediction_tonnes_per_ha']:.2f} t/ha",
        )
        st.warning(result["warning"])

    else:
        st.error(response.json().get("detail", "Prediction failed."))


with st.expander("Model scope and limitations"):
    for limitation in metadata["limitations"]:
        st.write(f"- {limitation}")
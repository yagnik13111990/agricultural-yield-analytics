
import json
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="About the Model",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #111714;
}

/* Main title */
h1 {
    color: #F1F4EF !important;
    font-size: 3.5rem !important;
    font-weight: 750 !important;
    letter-spacing: -1.5px;
}

/* Section headings */
h2, h3 {
    color: #8FB99A !important;
    font-weight: 650 !important;
}

/* Normal text */
.stMarkdown p {
    color: #D0D9D1;
    font-size: 18px;
    line-height: 1.8;
}

/* Captions */
.stCaption {
    color: #9BA99F !important;
    font-size: 18px !important;
}

/* Bold text */
.stMarkdown strong {
    color: #F1F4EF;
    font-weight: 700;
}

/* Model overview cards */
.st-key-model-card-1,
.st-key-model-card-2,
.st-key-model-card-3,
.st-key-model-card-4 {
    background-color: #183D32;
    border: 1px solid #6D9B75;
    border-radius: 12px;
    padding: 18px;
}

/* Dividers */
hr {
    border-color: #34483B;
}

/* Expanders */
[data-testid="stExpander"] {
    border: 1px solid #6D9B75;
    border-radius: 10px;
}

.st-key-training-period-card,
.st-key-testing-period-card {
    background-color: #183D32;
    border: 1px solid #6D9B75;
    border-radius: 12px;
    padding: 18px;
}

</style>
""", unsafe_allow_html=True)


ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = ROOT / "artifacts"

with open(
    ARTIFACT_DIR / "model_metadata.json",
    encoding="utf-8"
) as file:
    metadata = json.load(file)


model_name = metadata["model_name"]
model_version = metadata["model_version"]
target = metadata["target"]
features = metadata["features"]

st.title("About the Model")

st.caption(
    "Understand the machine learning model, its inputs, "
    "training methodology and intended scope."
)


st.divider()

st.subheader("Model Overview")

st.write(
    "This application uses a Random Forest Regressor "
    "to estimate agricultural crop yield based on "
    "historical agricultural and environmental data."
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    with st.container(key="model-card-1"):
        st.markdown("**Algorithm**")
        st.markdown("Random Forest")

with col2:
    with st.container(key="model-card-2"):
        st.markdown("**Model Version**")
        st.markdown(f"v{model_version}")

with col3:
    with st.container(key="model-card-3"):
        st.markdown("**Prediction Target**")
        st.markdown("Crop Yield")

with col4:
    with st.container(key="model-card-4"):
        st.markdown("**Input Features**")
        st.markdown(f"{len(features)} Features")

st.divider()

st.subheader("Input Features")

st.write(
    "The model uses six input features to estimate crop yield. "
    "These represent geographical, agricultural and "
    "environmental information."
)

feature_information = {
    "area": {
        "name": "Country",
        "description": "Identifies the country associated with the observation.",
        "type": "Categorical"
    },
    "item": {
        "name": "Crop Type",
        "description": "Identifies the agricultural crop being evaluated.",
        "type": "Categorical"
    },
    "year": {
        "name": "Historical Year",
        "description": "The year associated with the agricultural observation.",
        "type": "Numerical"
    },
    "average_rainfall_mm_per_year": {
        "name": "Annual Rainfall",
        "description": "Average annual rainfall, measured in millimetres.",
        "type": "Numerical"
    },
    "pesticides_tonnes": {
        "name": "Pesticide Use",
        "description": "National pesticide consumption, measured in tonnes.",
        "type": "Numerical"
    },
    "average_temperature_c": {
        "name": "Average Temperature",
        "description": "Average temperature, measured in degrees Celsius.",
        "type": "Numerical"
    }
}

for feature in features:

    information = feature_information.get(
        feature,
        {
            "name": feature,
            "description": "Model input feature.",
            "type": "Not specified"
        }
    )

    with st.expander(information["name"]):

        st.write(information["description"])

        st.caption(
            f"Feature name: {feature}"
        )

        st.caption(
            f"Data type: {information['type']}"
        )


st.divider()

st.subheader("Training Methodology")

st.write(
    "A chronological evaluation strategy was used to assess "
    "how well the model generalizes to later historical observations."
)

evaluation = metadata["final_test"]

st.markdown("**Chronological Evaluation Split**")

train_col, test_col = st.columns(2)

with train_col:
    with st.container(key="training-period-card"):
        st.markdown("**Training / Evaluation Fitting Period**")
        st.title(evaluation["training_period"])
        st.caption(
            f"{evaluation['train_rows']:,} training observations"
        )

with test_col:
    with st.container(key="testing-period-card"):
        st.markdown("**Held-out Test Period**")
        st.title(evaluation["test_period"])
        st.caption(
            f"{evaluation['test_rows']:,} test observations"
        )


st.markdown("**How the evaluation works**")

st.write(
    "The model was fitted using observations from the earlier "
    "historical period, 1990–2010. Its predictions were then "
    "evaluated against observations from the later period, "
    "2011–2013."
)

st.write(
    "This chronological approach tests the model on later "
    "historical observations rather than randomly mixing "
    "earlier and later years between training and testing."
)

st.markdown("**Final Deployment Model**")

st.info(
    "After the evaluation was completed, the selected model "
    "was refitted using all validated historical observations "
    "from 1990–2013. This is the model used by the deployed "
    "prediction application."
)

st.markdown("**Evaluation Dataset Summary**")

summary_col1, summary_col2 = st.columns(2)

with summary_col1:
    st.metric(
        "Training Observations",
        f"{evaluation['train_rows']:,}"
    )

with summary_col2:
    st.metric(
        "Held-out Test Observations",
        f"{evaluation['test_rows']:,}"
    )
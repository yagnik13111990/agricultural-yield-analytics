
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st



st.set_page_config(
    page_title="Model Performance",
    page_icon="🌱",
    layout="wide"
)



BACKGROUND = "#111714"
CARD = "#183D32"
SAGE = "#8FB99A"
GOLD = "#D69A45"
WHITE = "#F1F4EF"
TEXT = "#D0D9D1"
MUTED = "#9BA99F"
GRID = "#345447"



st.markdown("""
<style>

/* Main page background */
.stApp {
    background-color: #111714;
}

/* Main heading */
h1 {
    color: #F1F4EF !important;
    font-size: 3.5rem !important;
    font-weight: 750 !important;
    letter-spacing: -1.5px;
    margin-bottom: 12px;
}

/* Section headings */
h2, h3 {
    color: #8FB99A !important;
    font-weight: 650 !important;
}

/* Normal text */
.stMarkdown p {
    color: #D0D9D1;
    font-size: 18px !important;
    line-height: 1.8;
}

/* Captions */
[data-testid="stCaptionContainer"] p {
    color: #9BA99F !important;
    font-size: 18px !important;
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

/* Section separators */
hr {
    border-color: #34483B;
}

/* Widget labels */
.stSelectbox label,
.stNumberInput label,
.stSlider label {
    color: #D5E3D8 !important;
    font-weight: 600;
}

/* Data table */
[data-testid="stDataFrame"] {
    border: 1px solid #345447;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)



ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = ROOT / "artifacts"

METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

PREDICTIONS_PATH = (
    ARTIFACT_DIR / "deployment_model_test_predictions.csv"
)


@st.cache_data
def load_artifacts():

    with open(
        METADATA_PATH,
        encoding="utf-8"
    ) as file:
        model_metadata = json.load(file)

    test_predictions = pd.read_csv(PREDICTIONS_PATH)

    return model_metadata, test_predictions


try:
    metadata, predictions = load_artifacts()

except (OSError, ValueError, json.JSONDecodeError) as exc:

    st.error(
        "Unable to load the model evaluation artifacts. "
        "Confirm that the metadata and prediction CSV files exist."
    )

    st.exception(exc)
    st.stop()


metrics = metadata["final_test"]

conversion_factor = 10000



predictions["actual_t_ha"] = (
    predictions["yield_hg_per_ha"] / conversion_factor
)

predictions["predicted_t_ha"] = (
    predictions["prediction_hg_per_ha"] / conversion_factor
)

# Signed prediction error:
# Positive = overprediction
# Negative = underprediction

predictions["error_t_ha"] = (
    predictions["predicted_t_ha"]
    - predictions["actual_t_ha"]
)

predictions["absolute_error_t_ha"] = (
    predictions["error_t_ha"].abs()
)



def style_chart(fig, height=450):

    fig.update_layout(
        height=height,
        plot_bgcolor=CARD,
        paper_bgcolor=BACKGROUND,
        font=dict(
            family="Arial",
            color=TEXT
        ),
        title_font=dict(
            size=20,
            color=WHITE
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor=GRID,
            zeroline=False,
            title_font=dict(color="#D5E3D8"),
            tickfont=dict(color=TEXT)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=GRID,
            zeroline=False,
            title_font=dict(color="#D5E3D8"),
            tickfont=dict(color=TEXT)
        ),
        margin=dict(
            l=50,
            r=30,
            t=65,
            b=50
        ),
        hoverlabel=dict(
            bgcolor=CARD,
            font_color=WHITE
        )
    )

    return fig


st.title("Model Performance")

st.caption(
    "Evaluation results of the deployed Random Forest model."
)

st.write(
    f"**Evaluation period:** {metrics['test_period']} | "
    f"**Training period:** {metrics['training_period']}"
)



col1, col2, col3, col4 = st.columns(4)

with col1:
    with st.container(key="metric-card-1"):
        st.metric(
            "R² Score",
            f"{metrics['r2']:.4f}",
            help=(
                "Proportion of variation in crop yield "
                "explained by the model on the test set."
            )
        )

with col2:
    with st.container(key="metric-card-2"):
        st.metric(
            "Mean Absolute Error",
            f"{metrics['mae_hg_per_ha'] / conversion_factor:.2f} t/ha",
            help="Average absolute prediction error."
        )

with col3:
    with st.container(key="metric-card-3"):
        st.metric(
            "Root Mean Squared Error",
            f"{metrics['rmse_hg_per_ha'] / conversion_factor:.2f} t/ha",
            help="Error metric that penalizes larger errors more heavily."
        )

with col4:
    with st.container(key="metric-card-4"):
        st.metric(
            "Test Observations",
            f"{metrics['test_rows']:,}",
            help="Number of held-out test observations."
        )


st.divider()

st.subheader("Explore Model Predictions")

st.write(
    "Select a crop to investigate prediction accuracy. "
    "Choose All Crops to inspect the complete test dataset."
)

crop_options = (
    ["All Crops"]
    + sorted(predictions["item"].dropna().unique().tolist())
)

selected_crop = st.selectbox(
    "Select Crop Type",
    crop_options
)

if selected_crop == "All Crops":
    filtered_predictions = predictions.copy()

else:
    filtered_predictions = predictions[
        predictions["item"] == selected_crop
    ].copy()

st.caption(
    f"Displaying {len(filtered_predictions):,} "
    "held-out test observations."
)


st.write(
    "Each point represents one test observation. "
    "Points closer to the gold diagonal line indicate "
    "more accurate predictions."
)

fig_scatter = px.scatter(
    filtered_predictions,
    x="actual_t_ha",
    y="predicted_t_ha",
    hover_data=["area", "item", "year"],
    opacity=0.7,
    color_discrete_sequence=[SAGE],
    labels={
        "actual_t_ha": "Actual Yield (tonnes/ha)",
        "predicted_t_ha": "Predicted Yield (tonnes/ha)"
    },
    title="Actual Yield vs Predicted Yield"
)

lower = min(
    filtered_predictions["actual_t_ha"].min(),
    filtered_predictions["predicted_t_ha"].min()
)

upper = max(
    filtered_predictions["actual_t_ha"].max(),
    filtered_predictions["predicted_t_ha"].max()
)

fig_scatter.add_shape(
    type="line",
    x0=lower,
    y0=lower,
    x1=upper,
    y1=upper,
    line=dict(
        color=GOLD,
        dash="dash",
        width=2
    )
)

style_chart(fig_scatter, height=550)

fig_scatter.update_layout(
    hovermode="closest"
)

st.plotly_chart(
    fig_scatter,
    use_container_width=True
)


st.divider()

st.subheader("Prediction Error Distribution")

st.write(
    "Examine how prediction errors are distributed. "
    "Values near zero indicate smaller errors, while "
    "large positive or negative values indicate "
    "larger prediction differences."
)

fig_error = px.histogram(
    filtered_predictions,
    x="error_t_ha",
    nbins=50,
    color_discrete_sequence=[SAGE],
    labels={
        "error_t_ha": "Prediction Error (tonnes/ha)"
    },
    title="Distribution of Prediction Errors"
)

fig_error.add_vline(
    x=0,
    line_dash="dash",
    line_color=GOLD,
    line_width=2
)

style_chart(fig_error)

fig_error.update_yaxes(
    title_text="Number of Observations"
)

st.plotly_chart(
    fig_error,
    use_container_width=True
)

st.caption(
    "Prediction error = predicted yield − actual yield. "
    "Positive values represent overprediction; "
    "negative values represent underprediction."
)



st.divider()

st.subheader("Residual Analysis")

st.write(
    "Compare prediction errors against predicted yield. "
    "This helps reveal whether errors become larger "
    "or follow patterns at different yield levels."
)

fig_residual = px.scatter(
    filtered_predictions,
    x="predicted_t_ha",
    y="error_t_ha",
    hover_data=["area", "item", "year"],
    opacity=0.6,
    color_discrete_sequence=[SAGE],
    labels={
        "predicted_t_ha": "Predicted Yield (tonnes/ha)",
        "error_t_ha": "Prediction Error (tonnes/ha)"
    },
    title="Prediction Error vs Predicted Yield"
)

fig_residual.add_hline(
    y=0,
    line_dash="dash",
    line_color=GOLD,
    line_width=2
)

style_chart(fig_residual)

st.plotly_chart(
    fig_residual,
    use_container_width=True
)



st.divider()

st.subheader("Crop-wise Model Performance")

st.write(
    "Compare the average prediction error across crop types "
    "to identify where the model performs more or less consistently."
)

crop_performance = (
    predictions.groupby("item")
    .agg(
        observations=("absolute_error_t_ha", "size"),
        mae_t_ha=("absolute_error_t_ha", "mean"),
        mean_error_t_ha=("error_t_ha", "mean")
    )
    .reset_index()
    .sort_values("mae_t_ha", ascending=True)
)

fig_crop_mae = px.bar(
    crop_performance,
    x="mae_t_ha",
    y="item",
    orientation="h",
    color_discrete_sequence=[SAGE],
    custom_data=["observations"],
    labels={
        "mae_t_ha": "Mean Absolute Error (tonnes/ha)",
        "item": "Crop Type"
    },
    title="Mean Absolute Error by Crop Type"
)

fig_crop_mae.update_traces(
    hovertemplate=(
        "Crop: %{y}<br>"
        "MAE: %{x:.2f} t/ha<br>"
        "Test observations: %{customdata[0]:,}"
        "<extra></extra>"
    )
)

style_chart(fig_crop_mae, height=500)

st.plotly_chart(
    fig_crop_mae,
    use_container_width=True
)


st.markdown("**Crop-wise Evaluation Summary**")

display_performance = crop_performance.rename(
    columns={
        "item": "Crop Type",
        "observations": "Test Observations",
        "mae_t_ha": "MAE (t/ha)",
        "mean_error_t_ha": "Mean Signed Error (t/ha)"
    }
)

st.dataframe(
    display_performance,
    use_container_width=True,
    hide_index=True,
    column_config={
        "MAE (t/ha)": st.column_config.NumberColumn(
            "MAE (t/ha)",
            format="%.2f"
        ),
        "Mean Signed Error (t/ha)": st.column_config.NumberColumn(
            "Mean Signed Error (t/ha)",
            format="%.2f"
        )
    }
)

st.caption(
    "Crop-wise MAE is calculated using the held-out test "
    "predictions. Lower values indicate smaller average errors. "
    "Mean signed error indicates the direction of prediction bias."
)



st.divider()

st.subheader("Evaluation Interpretation")

r2 = metrics["r2"]

mae = metrics["mae_hg_per_ha"] / conversion_factor

rmse = metrics["rmse_hg_per_ha"] / conversion_factor

st.success(
    f"The Random Forest model achieved an R² score of {r2:.4f} "
    f"on {metrics['test_rows']:,} held-out observations. "
    f"Its mean absolute error was {mae:.2f} tonnes per hectare, "
    f"while its RMSE was {rmse:.2f} tonnes per hectare."
)

st.write(
    "The R² score measures the proportion of variation in "
    "crop yield explained by the model on the evaluation data. "
    "It should not be interpreted as percentage accuracy."
)

st.write(
    "The difference between MAE and RMSE provides additional "
    "context about prediction errors. RMSE gives greater "
    "weight to larger errors."
)



with st.expander("Evaluation Scope and Limitations"):

    st.write(
        "The results shown on this page come from a "
        "chronological held-out evaluation using observations "
        f"from {metrics['test_period']}."
    )

    st.write(
        "After evaluation, the final deployment model was "
        "refitted using all validated historical observations. "
        "The evaluation results describe the held-out "
        "evaluation model, not a new independent test of "
        "the final refitted artifact."
    )

    for limitation in metadata.get("limitations", []):
        st.write(f"- {limitation}")

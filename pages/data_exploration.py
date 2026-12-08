from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Processed Data Exploration",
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

/* Metric cards */
.st-key-data-card-1,
.st-key-data-card-2,
.st-key-data-card-3,
.st-key-data-card-4 {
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

/* Dividers */
hr {
    border-color: #34483B;
}

</style>
""", unsafe_allow_html=True)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "crop_yield_modeling.csv"

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

df = pd.read_csv(DATA_PATH)


total_observations = len(df)
total_countries = df["area"].nunique()
total_crops = df["item"].nunique()

first_year = df["year"].min()
last_year = df["year"].max()


st.title("Processed Data Exploration")

st.caption(
    "Explore the agricultural dataset and discover "
    "patterns across countries, crops and years."
)

st.write(
    f"**Dataset:** crop_yield_modeling.csv | "
    f"**Historical period:** {first_year}–{last_year}"
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    with st.container(key="data-card-1"):
        st.metric(
            "Total Observations",
            f"{total_observations:,}"
        )

with col2:
    with st.container(key="data-card-2"):
        st.metric(
            "Countries",
            f"{total_countries:,}"
        )

with col3:
    with st.container(key="data-card-3"):
        st.metric(
            "Crop Types",
            f"{total_crops:,}"
        )

with col4:
    with st.container(key="data-card-4"):
        st.metric(
            "Historical Period",
            f"{first_year}–{last_year}"
        )


st.divider()

st.subheader("Dataset Preview")

st.write(
    "A sample of the observations used in the crop yield modeling dataset."
)

st.dataframe(
    df.head(10),
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("Crop Yield Distribution")

st.write(
    "Understand how crop yield values are distributed "
    "across all observations in the dataset."
)

# Convert hectograms per hectare to tonnes per hectare.
df["yield_t_ha"] = df["yield_hg_per_ha"] / 10000

col1, col2 = st.columns(2)

with col1:

    st.markdown("**Yield Frequency Distribution**")

    fig_hist = px.histogram(
        df,
        x="yield_t_ha",
        nbins=40,
        color_discrete_sequence=["#8FB99A"],
        labels={
            "yield_t_ha": "Crop Yield (tonnes/ha)",
            "count": "Number of Observations"
        }
    )

    fig_hist.update_layout(
        height=450,
        plot_bgcolor="#183D32",
        paper_bgcolor="#111714",
        font=dict(
            family="Arial",
            color="#D0D9D1"
        ),
        xaxis=dict(
            showgrid=False,
            title_font=dict(color="#D5E3D8"),
            tickfont=dict(color="#D0D9D1")
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#345447",
            title_font=dict(color="#D5E3D8"),
            tickfont=dict(color="#D0D9D1")
        ),
        margin=dict(l=40, r=20, t=30, b=50)
    )

    st.plotly_chart(fig_hist, use_container_width=True)

with col2:

    st.markdown("**Average Yield by Crop Type**")

    crop_yield = (
        df.groupby("item")["yield_t_ha"]
        .mean()
        .sort_values(ascending=True)
        .reset_index()
    )

    fig_crop = px.bar(
        crop_yield,
        x="yield_t_ha",
        y="item",
        orientation="h",
        color_discrete_sequence=["#8FB99A"],
        labels={
            "yield_t_ha": "Average Yield (tonnes/ha)",
            "item": "Crop Type"
        }
    )

    fig_crop.update_layout(
        height=450,
        plot_bgcolor="#183D32",
        paper_bgcolor="#111714",
        font=dict(
            family="Arial",
            color="#D0D9D1"
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="#345447",
            title_font=dict(color="#D5E3D8"),
            tickfont=dict(color="#D0D9D1")
        ),
        yaxis=dict(
            showgrid=False,
            title_font=dict(color="#D5E3D8"),
            tickfont=dict(color="#D0D9D1")
        ),
        margin=dict(l=40, r=20, t=30, b=50)
    )

    st.plotly_chart(fig_crop, use_container_width=True)


st.divider()

st.subheader("Historical Yield Trends")

st.write(
    "Explore how agricultural yields have changed over time "
    "across countries and crop types."
)

st.markdown("**Overall Yield Trend**")

yearly_yield = (
    df.groupby("year")["yield_t_ha"]
    .mean()
    .reset_index()
)

fig_year = px.line(
    yearly_yield,
    x="year",
    y="yield_t_ha",
    markers=True,
    color_discrete_sequence=["#8FB99A"],
    labels={
        "year": "Year",
        "yield_t_ha": "Average Yield (tonnes/ha)"
    }
)

fig_year.update_traces(
    line=dict(width=3),
    marker=dict(size=7)
)

fig_year.update_layout(
    height=450,
    plot_bgcolor="#183D32",
    paper_bgcolor="#111714",
    font=dict(
        family="Arial",
        color="#D0D9D1"
    ),
    xaxis=dict(
        showgrid=False,
        title_font=dict(color="#D5E3D8"),
        tickfont=dict(color="#D0D9D1"),
        dtick=2
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="#345447",
        title_font=dict(color="#D5E3D8"),
        tickfont=dict(color="#D0D9D1")
    ),
    margin=dict(l=40, r=20, t=30, b=50)
)

st.plotly_chart(fig_year, use_container_width=True)

st.markdown("**Crop-wise Yield Trends**")

crop_yearly = (
    df.groupby(["year", "item"])["yield_t_ha"]
    .mean()
    .reset_index()
)

fig_crop_year = px.line(
    crop_yearly,
    x="year",
    y="yield_t_ha",
    color="item",
    markers=True,
    labels={
        "year": "Year",
        "yield_t_ha": "Average Yield (tonnes/ha)",
        "item": "Crop Type"
    },
    color_discrete_sequence=[
        "#8FB99A",
        "#D69A45",
        "#79A9A0",
        "#C58D75",
        "#A6B77A",
        "#A58BC4",
        "#D2B76D",
        "#6FA6C1",
        "#C17F9B",
        "#B0B8B0"
    ]
)

fig_crop_year.update_layout(
    height=550,
    hovermode="closest",
    plot_bgcolor="#183D32",
    paper_bgcolor="#111714",
    font=dict(
        family="Arial",
        color="#D0D9D1"
    ),
    xaxis=dict(
        showgrid=False,
        title_font=dict(color="#D5E3D8"),
        tickfont=dict(color="#D0D9D1"),
        dtick=2
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="#345447",
        title_font=dict(color="#D5E3D8"),
        tickfont=dict(color="#D0D9D1")
    ),
    legend=dict(
        title="Crop Type",
        font=dict(color="#D0D9D1")
    ),
    margin=dict(l=40, r=20, t=30, b=50)
)

st.plotly_chart(fig_crop_year, use_container_width=True)

st.divider()

st.subheader("Feature Relationships")

st.write(
    "Explore how agricultural input variables relate to "
    "crop yield across the dataset."
)

st.markdown("**Rainfall vs Crop Yield**")

fig_rainfall = px.scatter(
    df,
    x="average_rainfall_mm_per_year",
    y="yield_t_ha",
    hover_data=["area", "item", "year"],
    opacity=0.55,
    color_discrete_sequence=["#8FB99A"],
    labels={
        "average_rainfall_mm_per_year": "Annual Rainfall (mm)",
        "yield_t_ha": "Crop Yield (tonnes/ha)"
    }
)

fig_rainfall.update_layout(
    height=450,
    plot_bgcolor="#183D32",
    paper_bgcolor="#111714",
    font=dict(family="Arial", color="#D0D9D1"),
    xaxis=dict(
        showgrid=True,
        gridcolor="#345447"
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="#345447"
    )
)

st.plotly_chart(fig_rainfall, use_container_width=True)


st.markdown("**Pesticide Use vs Crop Yield**")

fig_pesticides = px.scatter(
    df,
    x="pesticides_tonnes",
    y="yield_t_ha",
    hover_data=["area", "item", "year"],
    opacity=0.55,
    color_discrete_sequence=["#8FB99A"],
    labels={
        "pesticides_tonnes": "Pesticide Use (tonnes)",
        "yield_t_ha": "Crop Yield (tonnes/ha)"
    }
)

fig_pesticides.update_layout(
    height=450,
    plot_bgcolor="#183D32",
    paper_bgcolor="#111714",
    font=dict(family="Arial", color="#D0D9D1"),
    xaxis=dict(
        showgrid=True,
        gridcolor="#345447"
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="#345447"
    )
)

st.plotly_chart(fig_pesticides, use_container_width=True)

st.markdown("**Temperature vs Crop Yield**")

fig_temperature = px.scatter(
    df,
    x="average_temperature_c",
    y="yield_t_ha",
    hover_data=["area", "item", "year"],
    opacity=0.55,
    color_discrete_sequence=["#8FB99A"],
    labels={
        "average_temperature_c": "Average Temperature (°C)",
        "yield_t_ha": "Crop Yield (tonnes/ha)"
    }
)

fig_temperature.update_layout(
    height=450,
    plot_bgcolor="#183D32",
    paper_bgcolor="#111714",
    font=dict(family="Arial", color="#D0D9D1"),
    xaxis=dict(
        showgrid=True,
        gridcolor="#345447"
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="#345447"
    )
)

st.plotly_chart(fig_temperature, use_container_width=True)

st.divider()

st.subheader("Interactive Data Explorer")

st.write(
    "Filter the dataset by country, crop type and historical period "
    "to inspect individual observations."
)

countries = ["All Countries"] + sorted(df["area"].dropna().unique().tolist())

crops = ["All Crops"] + sorted(df["item"].dropna().unique().tolist())

min_year = int(df["year"].min())
max_year = int(df["year"].max())

col1, col2, col3 = st.columns(3)

with col1:
    selected_country = st.selectbox(
        "Select Country",
        countries
    )
with col2:
    selected_crop = st.selectbox(
        "Select Crop",
        crops
    )

with col3:
    selected_years = st.slider(
        "Select Year Range",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year),
        step=1
    )

filtered_df = df.copy()

if selected_country != "All Countries":
    filtered_df = filtered_df[
        filtered_df["area"] == selected_country
    ]

if selected_crop != "All Crops":
    filtered_df = filtered_df[
        filtered_df["item"] == selected_crop
    ]

filtered_df = filtered_df[
    filtered_df["year"].between(
        selected_years[0],
        selected_years[1]
    )
]

st.divider()

result_col1, result_col2 = st.columns(2)

with result_col1:
    st.metric(
        "Filtered Observations",
        f"{len(filtered_df):,}"
    )

with result_col2:
    st.metric(
        "Average Crop Yield",
        f"{filtered_df['yield_t_ha'].mean():.2f} t/ha"
        if not filtered_df.empty
        else "N/A"
    )

if filtered_df.empty:

    st.warning(
        "No observations found for the selected filters. "
        "Try changing your selections."
    )
else:
    st.dataframe(
        filtered_df.drop(columns=["yield_t_ha"]),
        use_container_width=True,
        hide_index=True
    )

    # Download filtered observations
    csv = filtered_df.drop(
        columns=["yield_t_ha"]
    ).to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Filtered Dataset",
        data=csv,
        file_name="filtered_crop_yield_data.csv",
        mime="text/csv",
        type="primary"
    )
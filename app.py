"""Streamlit dashboard for the selected Q4 financial forecasting models."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.model import (
    FEATURE_COLUMNS,
    load_financial_data,
    score_financial_ratios,
    train_champion_models,
)


st.set_page_config(
    page_title="NSE Financial Outlook",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_DETAILS = {
    "Current Ratio": ("Current ratio", "x", False),
    "Quick Ratio": ("Quick ratio", "x", False),
    "debt_to_assets": ("Debt to assets", "x", False),
    "Asset Turnover": ("Asset turnover", "x", False),
    "Asset Coverage": ("Asset coverage", "x", False),
    "Gross Margin (%)": ("Gross margin", "%", True),
    "Operating Margin (%)": ("Operating margin", "%", True),
    "ROA (%)": ("Current ROA", "%", True),
}


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_financial_data()


@st.cache_resource(show_spinner=False)
def get_models():
    return train_champion_models(load_financial_data())


def display_value(value: float, is_percentage: bool) -> float:
    return float(value * 100) if is_percentage else float(value)


def model_value(value: float, is_percentage: bool) -> float:
    return value / 100 if is_percentage else value


def risk_label(probability: float) -> str:
    if probability >= 0.60:
        return "Elevated"
    if probability >= 0.35:
        return "Moderate"
    return "Lower"


st.markdown(
    """
    <style>
        .stApp { background: #f5f7f4; color: #14261e; }
        [data-testid="stSidebar"] { background: #173b35; }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #f6fbf7;
        }
        h1, h2, h3 { font-family: Georgia, "Times New Roman", serif; letter-spacing: 0; }
        p, div, label { font-family: "Avenir Next", "Segoe UI", sans-serif; letter-spacing: 0; }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #d8e2db;
            border-radius: 6px;
            padding: 0.9rem;
        }
        .selection-note {
            border-left: 4px solid #e1714f;
            background: #fff8f2;
            color: #4a2e24;
            padding: 0.8rem 1rem;
            margin: 0.5rem 0 1.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

data = get_data()
models, metadata = get_models()

st.title("NSE Financial Outlook")
st.caption("One-year ROA forecast and next-year loss-proxy assessment for listed Kenyan companies")
st.markdown(
    """
    <div class="selection-note">
        Deployed models: Ridge regression for next-year ROA and logistic regression for the next-year loss proxy.
        The random-forest alternatives did not meet the notebook's prespecified practical and statistical selection criteria.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Company record")
    company_lookup = (
        data[["Ticker", "Company"]]
        .drop_duplicates()
        .sort_values("Ticker")
        .assign(label=lambda frame: frame["Ticker"] + " - " + frame["Company"])
    )
    selected_label = st.selectbox("Company", company_lookup["label"].tolist())
    selected_ticker = company_lookup.loc[
        company_lookup["label"] == selected_label, "Ticker"
    ].iloc[0]
    company_data = data.loc[data["Ticker"] == selected_ticker].sort_values(
        "Fiscal Year", ascending=False
    )
    selected_year = st.selectbox("Financial year", company_data["Fiscal Year"].tolist())
    st.caption("Choose a historical record, then adjust ratios below to explore a scenario.")

selected_record = company_data.loc[company_data["Fiscal Year"] == selected_year].iloc[0]

st.subheader(f"Financial ratios: {selected_ticker}, FY {selected_year}")
input_columns = st.columns(2)
ratio_inputs: dict[str, float] = {}
for index, feature in enumerate(FEATURE_COLUMNS):
    label, unit, is_percentage = FEATURE_DETAILS[feature]
    default_value = selected_record[feature]
    if pd.isna(default_value):
        default_value = data[feature].median()
    with input_columns[index % 2]:
        entered_value = st.number_input(
            label,
            value=display_value(float(default_value), is_percentage),
            step=0.01,
            format="%.2f",
            help=f"Enter the value in {unit}. "
            + ("For example, enter 20 for 20%." if is_percentage else ""),
        )
    ratio_inputs[feature] = model_value(entered_value, is_percentage)

predict_clicked = st.button("Generate outlook", type="primary", width="stretch")

if predict_clicked:
    prediction = score_financial_ratios(models, ratio_inputs)
    probability = prediction["distress_probability"]
    st.subheader("Next-year outlook")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Forecast ROA", f"{prediction['predicted_roa_pct']:.1f}%")
    metric_columns[1].metric("Loss-proxy probability", f"{probability:.1%}")
    metric_columns[2].metric("Assessment", risk_label(probability))

    plot_rows = []
    for feature in FEATURE_COLUMNS:
        label, _, is_percentage = FEATURE_DETAILS[feature]
        plot_rows.append(
            {
                "Ratio": label,
                "Selected scenario": display_value(ratio_inputs[feature], is_percentage),
                "Dataset median": display_value(data[feature].median(), is_percentage),
            }
        )
    comparison_data = pd.DataFrame(plot_rows).melt(
        id_vars="Ratio", var_name="Series", value_name="Value"
    )
    figure = px.bar(
        comparison_data,
        x="Ratio",
        y="Value",
        color="Series",
        barmode="group",
        color_discrete_map={"Selected scenario": "#187f77", "Dataset median": "#e1714f"},
        title="Selected scenario compared with the dataset median",
    )
    figure.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        legend_title_text="",
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    st.plotly_chart(figure, width="stretch")
    st.info(
        "This is a decision-support estimate based on a small historical panel. "
        "The classification target is a next-year negative-net-income proxy, not bankruptcy or default."
    )

with st.expander("Model and training details"):
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Outcome": "Next-year ROA",
                    "Deployed model": "Ridge regression",
                    "Output": "Percentage points",
                },
                {
                    "Outcome": "Next-year loss proxy",
                    "Deployed model": "Logistic regression",
                    "Output": "Probability",
                },
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Models are fitted at startup using {metadata['training_rows']} eligible company-years "
        f"from predictor years {metadata['first_fiscal_year']} to {metadata['last_fiscal_year']}."
    )
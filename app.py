
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import joblib
from modules.pdf_report import generate_pdf_report

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="MarketMind AI | Campaign Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "synthetic_campaigns.csv")
BUDGET_PATH = os.path.join(BASE_DIR, "reports", "budget_recommendations.csv")
ANOMALY_PATH = os.path.join(BASE_DIR, "reports", "anomaly_report.csv")
RECOMMENDATION_PATH = os.path.join(BASE_DIR, "reports", "ai_recommendations.csv")
CREATIVE_PATH = os.path.join(BASE_DIR, "reports", "creative_performance.csv")
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "conversion_prediction_model.pkl"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --mm-bg: #080d19;
    --mm-panel: #111b2e;
    --mm-panel-2: #17243a;
    --mm-border: rgba(148, 163, 184, 0.16);
    --mm-text: #edf2ff;
    --mm-muted: #9aa9c2;
    --mm-purple: #8b7cff;
    --mm-cyan: #36c5d8;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 78% 0%, rgba(91, 75, 190, 0.17), transparent 30%),
        radial-gradient(circle at 8% 22%, rgba(32, 150, 178, 0.09), transparent 25%),
        linear-gradient(135deg, #080d19 0%, #0d1526 52%, #10172a 100%);
    color: var(--mm-text);
}

.block-container {
    max-width: 1540px;
    padding-top: 1.7rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1323 0%, #0c1729 100%);
    border-right: 1px solid var(--mm-border);
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.4rem;
}
[data-testid="stSidebar"] * {
    color: #e6edfb;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.16);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    letter-spacing: -0.5px;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #8192ae;
}

/* HERO HEADER */
.hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 85% 10%, rgba(118, 102, 255, 0.30), transparent 28%),
        linear-gradient(112deg, #172747 0%, #29265b 54%, #12374c 100%);
    padding: 34px 38px;
    border-radius: 22px;
    border: 1px solid rgba(151, 163, 255, 0.25);
    margin-bottom: 28px;
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
}
.hero:after {
    content: "";
    position: absolute;
    width: 220px;
    height: 220px;
    right: -65px;
    bottom: -125px;
    border: 1px solid rgba(255,255,255,0.14);
    border-radius: 50%;
    box-shadow: 0 0 0 24px rgba(255,255,255,0.025), 0 0 0 48px rgba(255,255,255,0.02);
}
.hero h1 {
    color: #ffffff;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(28px, 3vw, 38px);
    font-weight: 800;
    letter-spacing: -1.2px;
    margin: 0;
}
.hero p {
    color: #c7d5f2;
    font-size: 14px;
    margin-top: 9px;
    margin-bottom: 0;
    line-height: 1.6;
}

/* SECTION HEADINGS */
.section-title {
    color: #f3f6ff;
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -0.45px;
    margin-top: 30px;
    margin-bottom: 18px;
    padding-left: 13px;
    border-left: 3px solid var(--mm-purple);
}

/* KPI CARDS */
.kpi-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(145deg, rgba(26, 41, 66, 0.98), rgba(15, 25, 43, 0.98));
    border: 1px solid rgba(129, 151, 190, 0.19);
    border-radius: 18px;
    padding: 20px 21px;
    min-height: 132px;
    box-shadow: 0 10px 28px rgba(0,0,0,0.16);
    transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
}
.kpi-card:before {
    content: "";
    position: absolute;
    left: 0;
    top: 16px;
    bottom: 16px;
    width: 3px;
    border-radius: 0 5px 5px 0;
    background: linear-gradient(180deg, #9b8cff, #35c4d8);
}
.kpi-card:hover {
    transform: translateY(-3px);
    border-color: rgba(139, 124, 255, 0.55);
    box-shadow: 0 15px 34px rgba(0,0,0,0.25);
}
.kpi-label {
    color: #aab9d2;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.25px;
    text-transform: uppercase;
}
.kpi-value {
    color: #ffffff;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(23px, 2vw, 29px);
    font-weight: 800;
    letter-spacing: -0.7px;
    margin-top: 14px;
}
.kpi-icon {
    font-size: 19px;
}

/* INFO / RECOMMENDATION CARDS */
.info-card {
    background: linear-gradient(135deg, #17243a, #121d31);
    border: 1px solid rgba(129, 151, 190, 0.20);
    border-left: 3px solid #8b7cff;
    border-radius: 15px;
    padding: 19px 21px;
    margin-bottom: 13px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.12);
}
.info-card h4 {
    color: #b8adff;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    margin: 0 0 8px 0;
}
.info-card p {
    color: #e2eaf8;
    margin: 0;
    font-size: 14px;
    line-height: 1.65;
}

/* STREAMLIT METRIC CARDS */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17243a, #111c30);
    border: 1px solid rgba(129, 151, 190, 0.20);
    padding: 16px 18px;
    border-radius: 15px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.12);
}
[data-testid="stMetricLabel"] {
    color: #aab9d2;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: #ffffff;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

/* INPUTS */
div[data-testid="stDateInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background-color: #17243a !important;
    color: #f8fafc !important;
    border: 1px solid #40516e !important;
    border-radius: 10px !important;
}
div[data-testid="stDateInput"] button {
    color: #f8fafc !important;
}
div[data-testid="stDateInput"] label,
div[data-testid="stSelectbox"] label {
    color: #c6d2e6 !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #ffffff !important;
}
[data-testid="stSidebar"] [data-testid="stDateInput"] input {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
[data-baseweb="popover"] ul,
[data-baseweb="popover"] li {
    background-color: #17243a !important;
    color: #ffffff !important;
}
[data-baseweb="popover"] li:hover {
    background-color: #2a3a57 !important;
}
/* DATE INPUT DARK THEME */
[data-testid="stDateInput"] input {
    background-color: #17243a !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1px solid #607494 !important;
    border-radius: 10px !important;
}

[data-testid="stDateInput"] button {
    background-color: #17243a !important;
    color: #ffffff !important;
}

[data-testid="stDateInput"] svg {
    fill: #ffffff !important;
    color: #ffffff !important;
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    gap: 9px;
    background: rgba(13, 23, 40, 0.78);
    border: 1px solid rgba(129, 151, 190, 0.15);
    padding: 8px;
    border-radius: 15px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 10px;
    padding: 11px 17px;
    color: #aebbd2;
    font-weight: 700;
    transition: all 160ms ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(139, 124, 255, 0.13);
    color: #ffffff;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(120deg, #6558dc, #5145b9) !important;
    color: #ffffff !important;
    box-shadow: 0 5px 15px rgba(81, 69, 185, 0.25);
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: transparent;
}

/* TABLES AND CHARTS */
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(129, 151, 190, 0.20);
    border-radius: 14px;
    overflow: hidden;
}
div[data-testid="stPlotlyChart"] {
    background: rgba(17, 27, 46, 0.55);
    border: 1px solid rgba(129, 151, 190, 0.14);
    border-radius: 16px;
    padding: 8px 8px 2px 8px;
}
[data-testid="stAlert"] {
    border-radius: 13px;
}

/* BUTTONS */
.stButton > button,
.stDownloadButton > button {
    border: 1px solid rgba(151, 140, 255, 0.45);
    border-radius: 10px;
    background: linear-gradient(120deg, #6558dc, #5145b9);
    color: #ffffff;
    font-weight: 700;
    padding: 0.55rem 1rem;
    transition: transform 160ms ease, box-shadow 160ms ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    color: #ffffff;
    border-color: #a69bff;
    box-shadow: 0 7px 18px rgba(81, 69, 185, 0.28);
    transform: translateY(-1px);
}

/* GENERAL */
hr {
    border-color: rgba(148, 163, 184, 0.17) !important;
}
footer, #MainMenu {
    visibility: hidden;
}
@media (max-width: 900px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .hero {
        padding: 25px 23px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 9px 11px;
        font-size: 12px;
    }
}

/* -----------------------------------
   MARKETMIND AI - VISUAL POLISH
   Design-only overrides; no data or ML logic changed.
----------------------------------- */

/* Sidebar controls: consistent dark surfaces and readable text */
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-testid="stDateInput"] input {
    background: #172943 !important;
    color: #f4f7ff !important;
    -webkit-text-fill-color: #f4f7ff !important;
    border: 1px solid #526987 !important;
    border-radius: 12px !important;
    min-height: 46px !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.035);
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stSidebar"] [data-testid="stDateInput"] *,
[data-testid="stSidebar"] [data-testid="stDateInput"] input::placeholder {
    color: #f4f7ff !important;
    -webkit-text-fill-color: #f4f7ff !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] label,
[data-testid="stSidebar"] [data-testid="stDateInput"] label {
    color: #d7e2f4 !important;
    font-size: 0.9rem !important;
    font-weight: 700 !important;
    margin-bottom: 0.45rem !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
[data-testid="stSidebar"] [data-testid="stDateInput"] input:focus {
    border-color: #58c9e8 !important;
    box-shadow: 0 0 0 3px rgba(88,201,232,0.16) !important;
}

/* Sidebar sections and status message */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(20, 112, 91, 0.18) !important;
    border: 1px solid rgba(67, 211, 164, 0.42) !important;
    border-radius: 13px !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #a8f0d5 !important;
    -webkit-text-fill-color: #a8f0d5 !important;
    font-weight: 700 !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: #14243b !important;
    border: 1px dashed #526987 !important;
    border-radius: 12px !important;
}

/* Tables: cleaner frame, compact spacing and readable header */
div[data-testid="stDataFrame"] {
    background: #111c30 !important;
    border: 1px solid #405477 !important;
    border-radius: 14px !important;
    box-shadow: 0 10px 26px rgba(0,0,0,0.16);
}
div[data-testid="stDataFrame"] [role="columnheader"] {
    background: #263b5d !important;
    color: #f5f8ff !important;
    font-weight: 700 !important;
}
div[data-testid="stDataFrame"] [role="gridcell"] {
    color: #e6edf9 !important;
}

/* Plotly chart labels and axes */
.js-plotly-plot .gtitle,
.js-plotly-plot .xtitle,
.js-plotly-plot .ytitle,
.js-plotly-plot .xtick text,
.js-plotly-plot .ytick text,
.js-plotly-plot .legend text {
    fill: #c6d3e8 !important;
    color: #c6d3e8 !important;
}
.js-plotly-plot .gridlayer path {
    stroke: rgba(148,163,184,0.13) !important;
}
.js-plotly-plot .zerolinelayer path {
    stroke: rgba(148,163,184,0.28) !important;
}

/* More breathing room and consistent card edges */
[data-testid="stPlotlyChart"] {
    border: 1px solid rgba(129,151,190,0.22) !important;
    border-radius: 17px !important;
    background: rgba(17,27,46,0.72) !important;
    box-shadow: 0 10px 28px rgba(0,0,0,0.14);
}
[data-testid="stMetric"] {
    min-height: 112px;
}
.stTabs [data-baseweb="tab"] {
    border: 1px solid transparent;
}
.stTabs [aria-selected="true"] {
    border-color: rgba(173,164,255,0.55) !important;
}

/* Improve visibility of secondary text in the sidebar */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #aab9d2 !important;
}
/* FILE UPLOADER DARK THEME */
[data-testid="stFileUploader"] section {
    background-color: #17243a !important;
    border: 1px dashed #607494 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] section button {
    background: #6558dc !important;
    color: #ffffff !important;
    border: none !important;
}

[data-testid="stFileUploader"] section button span {
    color: #ffffff !important;
}

[data-testid="stFileUploader"] small {
    color: #c6d2e6 !important;
}

[data-testid="stFileUploader"] label {
    color: #e6edfb !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# LOAD DATA
# -----------------------------------

@st.cache_data
def load_data():

    data = pd.read_csv(DATA_PATH)
    data["date"] = pd.to_datetime(data["date"])

    budget = pd.read_csv(BUDGET_PATH)
    recommendations = pd.read_csv(RECOMMENDATION_PATH)
    creative = pd.read_csv(CREATIVE_PATH)

    if os.path.exists(ANOMALY_PATH):
        anomaly = pd.read_csv(ANOMALY_PATH)
    else:
        anomaly = pd.DataFrame()

    return data, budget, recommendations, creative, anomaly


try:
    df, budget_df, recommendations_df, creative_df, anomaly_df = load_data()

except Exception as e:
    st.error(f"Unable to load project data: {e}")
    st.stop()

# SIDEBAR BRANDING
st.sidebar.markdown("## ✦ MarketMind AI")
st.sidebar.caption("PERFORMANCE INTELLIGENCE PLATFORM")
st.sidebar.divider()
# -----------------------------------
# CUSTOM AD DATA UPLOAD
# -----------------------------------

st.sidebar.markdown("---")
st.sidebar.subheader("📤 Upload Your Ad Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload Instagram / Google Ads CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        uploaded_df = pd.read_csv(uploaded_file)

        # Clean column names
        uploaded_df.columns = (
            uploaded_df.columns.str.strip().str.lower()
        )

        required_columns = [
            "date",
            "campaign_name",
            "impressions",
            "clicks",
            "spend",
            "conversions",
            "revenue"
        ]

        missing = [
            col for col in required_columns
            if col not in uploaded_df.columns
        ]

        if missing:
            st.sidebar.error(
                f"Missing columns: {missing}"
            )
            st.stop()

        # Add default campaign details if missing
        if "campaign_id" not in uploaded_df.columns:
            uploaded_df["campaign_id"] = "CUSTOM_01"

        if "platform" not in uploaded_df.columns:
            uploaded_df["platform"] = "Instagram"

        # Convert date
        uploaded_df["date"] = pd.to_datetime(
            uploaded_df["date"], errors="coerce"
        )

        if uploaded_df["date"].isna().any():
            st.sidebar.error("Invalid date values in CSV.")
            st.stop()

        # Convert numeric columns
        numeric_columns = [
            "impressions", "clicks", "spend",
            "conversions", "revenue"
        ]

        for col in numeric_columns:
            uploaded_df[col] = pd.to_numeric(
                uploaded_df[col], errors="coerce"
            )

        if uploaded_df[numeric_columns].isna().any().any():
            st.sidebar.error(
                "Invalid or missing numeric values in CSV."
            )
            st.stop()

        # Calculate marketing metrics
        uploaded_df["ctr"] = (
            uploaded_df["clicks"] /
            uploaded_df["impressions"].replace(0, float("nan")) * 100
        )

        uploaded_df["cpc"] = (
            uploaded_df["spend"] /
            uploaded_df["clicks"].replace(0, float("nan"))
        )

        uploaded_df["cpm"] = (
            uploaded_df["spend"] /
            uploaded_df["impressions"].replace(0, float("nan")) * 1000
        )

        # Replace original dataset with uploaded data
        df = uploaded_df.copy()

        st.sidebar.success("Custom Ad Data Loaded!")

    except Exception as e:
        st.sidebar.error(f"Upload Error: {e}")
        st.stop()


# -----------------------------------
# LOAD TRAINED ML MODEL
# -----------------------------------

try:
    ml_model = joblib.load(MODEL_PATH)
    model_loaded = True

except Exception as e:
    ml_model = None
    model_loaded = False
    st.error(f"Unable to load ML model: {e}")


# -----------------------------------
# SIDEBAR
# -----------------------------------



st.sidebar.markdown("### Dashboard Controls")

campaign_list = ["All Campaigns"] + sorted(
    df["campaign_name"].dropna().unique().tolist()
)

selected_campaign = st.sidebar.selectbox(
    "Select Campaign",
    campaign_list
)

min_date = df["date"].min().date()
max_date = df["date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")
st.sidebar.caption("AI-Driven Performance Marketing")
st.sidebar.caption("Synthetic Dataset: 90 Days")
st.sidebar.caption("Campaigns: 3")
st.sidebar.caption("Platforms: Google Ads & Meta Ads")

st.sidebar.divider()
st.sidebar.success("System Status: Operational")


# -----------------------------------
# FILTER DATA
# -----------------------------------

if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

filtered_df = df[
    (df["date"].dt.date >= start_date) &
    (df["date"].dt.date <= end_date)
].copy()

if selected_campaign != "All Campaigns":
    filtered_df = filtered_df[
        filtered_df["campaign_name"] == selected_campaign
    ]

if filtered_df.empty:
    st.warning("No campaign data available for this filter.")
    st.stop()

# -----------------------------------
# ML CONVERSION PREDICTION
# -----------------------------------

ml_features = [
    "impressions",
    "clicks",
    "spend",
    "ctr",
    "cpc",
    "cpm"
]

if model_loaded:

    missing_features = [
        col for col in ml_features
        if col not in filtered_df.columns
    ]

    if missing_features:
        st.error(f"Missing ML features: {missing_features}")
        st.stop()

    prediction_data = filtered_df[ml_features].copy()

    filtered_df["predicted_conversions"] = ml_model.predict(
        prediction_data
    )

    filtered_df["predicted_conversions"] = (
        filtered_df["predicted_conversions"].clip(lower=0)
    )


# -----------------------------------
# CALCULATE KPIs
# -----------------------------------

impressions = filtered_df["impressions"].sum()
clicks = filtered_df["clicks"].sum()
spend = filtered_df["spend"].sum()
conversions = filtered_df["conversions"].sum()
revenue = filtered_df["revenue"].sum()

ctr = clicks / impressions * 100 if impressions else 0
cpc = spend / clicks if clicks else 0
cpa = spend / conversions if conversions else 0
roas = revenue / spend if spend else 0


def kpi_card(icon, label, value):

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">
            <span class="kpi-icon">{icon}</span> &nbsp; {label}
        </div>
        <div class="kpi-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------
# HERO HEADER
# -----------------------------------

st.markdown("""
<div class="hero">
    <h1>✦ MarketMind AI</h1>
    <p>AI-Driven Performance Marketing & Campaign Optimization Platform</p>
    <p>Campaign intelligence • Predictive analytics • Smart budget optimization</p>
</div>
""", unsafe_allow_html=True)


# -----------------------------------
# PERFORMANCE OVERVIEW
# -----------------------------------

st.markdown(
    '<div class="section-title">📊 Performance Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    kpi_card("👁️", "Total Impressions", f"{impressions:,.0f}")

with c2:
    kpi_card("🖱️", "Total Clicks", f"{clicks:,.0f}")

with c3:
    kpi_card("🎯", "Click Through Rate", f"{ctr:.2f}%")

with c4:
    kpi_card("🛒", "Conversions", f"{conversions:,.0f}")

st.write("")

c5, c6, c7, c8 = st.columns(4)

with c5:
    kpi_card("💰", "Total Ad Spend", f"₹{spend:,.0f}")

with c6:
    kpi_card("💎", "Total Revenue", f"₹{revenue:,.0f}")

with c7:
    kpi_card("📉", "Cost Per Acquisition", f"₹{cpa:,.2f}")

with c8:
    kpi_card("🚀", "Return on Ad Spend", f"{roas:.2f}x")


# -----------------------------------
# CAMPAIGN PERFORMANCE TABLE
# -----------------------------------

st.markdown(
    '<div class="section-title">📈 Campaign Performance</div>',
    unsafe_allow_html=True
)

campaign_summary = filtered_df.groupby(
    ["campaign_id", "campaign_name", "platform"]
).agg({
    "impressions": "sum",
    "clicks": "sum",
    "spend": "sum",
    "conversions": "sum",
    "revenue": "sum"
}).reset_index()

campaign_summary["CTR (%)"] = (
    campaign_summary["clicks"] /
    campaign_summary["impressions"] * 100
)

campaign_summary["CPC (₹)"] = (
    campaign_summary["spend"] /
    campaign_summary["clicks"].replace(0, float("nan"))
)

campaign_summary["CPM (₹)"] = (
    campaign_summary["spend"] /
    campaign_summary["impressions"].replace(0, float("nan")) * 1000
)

campaign_summary["CPA (₹)"] = (
    campaign_summary["spend"] /
    campaign_summary["conversions"].replace(0, float("nan"))
)

campaign_summary["ROAS"] = (
    campaign_summary["revenue"] /
    campaign_summary["spend"].replace(0, float("nan"))
)

campaign_summary["Performance"] = campaign_summary["ROAS"].apply(
    lambda x: "High Performing" if x >= 3
    else "Moderate" if x >= 1.5
    else "Underperforming"
)

# Arrange columns

table_columns = [
    "campaign_id",
    "campaign_name",
    "platform",
    "impressions",
    "clicks",
    "spend",
    "conversions",
    "CTR (%)",
    "CPC (₹)",
    "CPM (₹)",
    "CPA (₹)",
    "ROAS",
    "Performance"
]

campaign_table = campaign_summary[table_columns].copy()

# Professional dark table styling

styled_table = (
    campaign_table.style
    .format({
        "impressions": "{:,.0f}",
        "clicks": "{:,.0f}",
        "spend": "₹{:,.2f}",
        "conversions": "{:,.0f}",
        "CTR (%)": "{:.2f}%",
        "CPC (₹)": "₹{:.2f}",
        "CPM (₹)": "₹{:.2f}",
        "CPA (₹)": "₹{:.2f}",
        "ROAS": "{:.2f}x"
    }, na_rep="-")
    .set_properties(**{
        "background-color": "#111c33",
        "color": "#e2e8f0",
        "border": "1px solid #334363",
        "padding": "14px",
        "text-align": "center",
        "font-size": "13px"
    })
    .set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", "#263657"),
                ("color", "#ffffff"),
                ("font-weight", "bold"),
                ("padding", "15px"),
                ("text-align", "center"),
                ("border", "1px solid #405477")
            ]
        },
        {
            "selector": "td",
            "props": [
                ("border", "1px solid #334363")
            ]
        },
        {
            "selector": "table",
            "props": [
                ("border-collapse", "collapse"),
                ("width", "100%"),
                ("border-radius", "10px")
            ]
        }
    ])
)

# Full width table

st.dataframe(
    styled_table,
    width="stretch",
    hide_index=True,
    height=210
)

# ROAS chart below the table

st.markdown("#### 📊 Return on Ad Spend by Campaign")

fig_roas = px.bar(
    campaign_summary,
    x="campaign_name",
    y="ROAS",
    color="campaign_name",
    text_auto=".2f",
    template="plotly_dark",
    color_discrete_sequence=["#6366f1", "#06b6d4", "#10b981"]
)

fig_roas.update_traces(
    textposition="outside",
    textfont_size=14
)

fig_roas.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    showlegend=False,
    height=400,
    margin=dict(l=20, r=20, t=30, b=30),
    xaxis_title="Campaign",
    yaxis_title="Return on Ad Spend (ROAS)",
    font=dict(color="#e2e8f0")
)

st.plotly_chart(fig_roas, width="stretch")

# -----------------------------------
# DAILY PERFORMANCE TRENDS
# -----------------------------------

st.markdown(
    '<div class="section-title">📅 Performance Trends</div>',
    unsafe_allow_html=True
)

daily = filtered_df.groupby("date").agg({
    "spend": "sum",
    "revenue": "sum",
    "conversions": "sum",
    "clicks": "sum"
}).reset_index()

trend_left, trend_right = st.columns(2)

with trend_left:

    fig_trend = px.line(
        daily,
        x="date",
        y=["spend", "revenue"],
        title="Daily Spend vs Revenue",
        markers=True,
        template="plotly_dark"
    )

    fig_trend.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0")
    )

    st.plotly_chart(fig_trend, width="stretch")

with trend_right:

    fig_conversion = px.area(
        daily,
        x="date",
        y="conversions",
        title="Daily Conversion Trend",
        template="plotly_dark"
    )

    fig_conversion.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0")
    )

    st.plotly_chart(fig_conversion, width="stretch")


# -----------------------------------
# MARKETING INTELLIGENCE CENTER
# -----------------------------------

st.markdown(
    '<div class="section-title">🧠 Marketing Intelligence Center</div>',
    unsafe_allow_html=True
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💰 Budget Optimizer",
    "🤖 AI Recommendations",
    "🎨 Creative Analytics",
    "⚠️ Anomaly Detection",
    "📊 ML Prediction"
])


# -----------------------------------
# TAB 1: BUDGET OPTIMIZATION
# -----------------------------------

with tab1:

    st.subheader("Smart Budget Allocation")
    st.caption("Historical ROAS-based recommended daily budget allocation")

    display_budget = budget_df.copy()

    if selected_campaign != "All Campaigns":
        selected_id = filtered_df["campaign_id"].iloc[0]

        display_budget = display_budget[
            display_budget["campaign_id"] == selected_id
        ]

    st.dataframe(
        display_budget.round(2),
        width="stretch",
        hide_index=True
    )

    if not display_budget.empty:

        fig_budget = px.bar(
            display_budget,
            x="campaign_name",
            y=["daily_budget", "recommended_budget"],
            barmode="group",
            title="Current Budget vs Recommended Budget",
            template="plotly_dark"
        )

        fig_budget.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0")
        )

        st.plotly_chart(fig_budget, width="stretch")

    st.info(
        "Budget suggestions are based on historical ROAS. "
        "They are recommendations, not guaranteed future results."
    )


# -----------------------------------
# TAB 2: AI RECOMMENDATIONS
# -----------------------------------

with tab2:

    st.subheader("AI Campaign Improvement Suggestions")

    display_recommendations = recommendations_df.copy()

    if selected_campaign != "All Campaigns":

        selected_id = filtered_df["campaign_id"].iloc[0]

        display_recommendations = display_recommendations[
            display_recommendations["campaign_id"] == selected_id
        ]

    if not display_recommendations.empty:

        for _, row in display_recommendations.iterrows():

            st.markdown(f"""
            <div class="info-card">
                <h4>✦ {row['campaign_name']}</h4>
                <p>{row['recommendations']}</p>
            </div>
            """, unsafe_allow_html=True)

    else:
        st.info("No recommendations available for this selection.")


# -----------------------------------
# TAB 3: CREATIVE ANALYTICS
# -----------------------------------

with tab3:

    st.subheader("Creative Performance Analysis")
    st.caption("Compare Image, Video and Carousel ad formats")

    st.dataframe(
        creative_df.round(2),
        width="stretch",
        hide_index=True
    )

    creative_left, creative_right = st.columns(2)

    with creative_left:

        fig_creative = px.bar(
            creative_df,
            x="creative_type",
            y="ROAS",
            color="creative_type",
            text_auto=".2f",
            title="ROAS by Creative Type",
            template="plotly_dark"
        )

        fig_creative.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False
        )

        st.plotly_chart(fig_creative, width="stretch")

    with creative_right:

        fig_ctr = px.bar(
            creative_df,
            x="creative_type",
            y="CTR",
            color="creative_type",
            text_auto=".2f",
            title="CTR by Creative Type",
            template="plotly_dark"
        )

        fig_ctr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False
        )

        st.plotly_chart(fig_ctr, width="stretch")

    if not creative_df.empty:

        best = creative_df.loc[creative_df["ROAS"].idxmax()]

        st.success(
            f"Best performing creative: {best['creative_type']} "
            f"with ROAS of {best['ROAS']:.2f}x"
        )


# -----------------------------------
# TAB 4: ANOMALY DETECTION
# -----------------------------------

with tab4:

    st.subheader("Campaign Anomaly Monitoring")
    st.caption("Review detected CTR, conversion and ROAS drops")

    if not anomaly_df.empty:

        display_anomaly = anomaly_df.copy()

        if selected_campaign != "All Campaigns":

            selected_id = filtered_df["campaign_id"].iloc[0]

            if "campaign_id" in display_anomaly.columns:

                display_anomaly = display_anomaly[
                    display_anomaly["campaign_id"] == selected_id
                ]

        st.metric("Anomaly Records", len(display_anomaly))

        st.dataframe(
            display_anomaly.tail(50),
            width="stretch",
            hide_index=True
        )

    else:
        st.info("No anomaly report found.")


# -----------------------------------
# TAB 5: ML CONVERSION PREDICTION
# -----------------------------------

with tab5:

    st.subheader("ML-Based Conversion Prediction")
    st.caption("Random Forest Regression Model")

    try:
        # Load trained model
        ml_model = joblib.load(MODEL_PATH)

        # Features used during model training
        ml_features = [
            "impressions",
            "clicks",
            "spend",
            "ctr",
            "cpc",
            "cpm"
        ]

        # Check required columns
        missing_features = [
            col for col in ml_features
            if col not in filtered_df.columns
        ]

        if missing_features:
            st.error(f"Missing columns: {missing_features}")

        else:
            prediction_df = filtered_df.copy()
            prediction_input = prediction_df[ml_features].fillna(0)

            # Generate predictions
            prediction_df["predicted_conversions"] = (
                ml_model.predict(prediction_input)
            )

            prediction_df["predicted_conversions"] = (
                prediction_df["predicted_conversions"].clip(lower=0)
            )

            # Model Evaluation
            st.markdown("#### Model Evaluation")

            evaluation_path = os.path.join(
                BASE_DIR, "reports", "model_evaluation.csv"
            )

            evaluation_df = pd.read_csv(evaluation_path)

            metrics = dict(zip(
                evaluation_df["Metric"],
                evaluation_df["Value"]
            ))

            m1, m2, m3, m4 = st.columns(4)

            m1.metric("MAE", f"{metrics['MAE']:.2f}")
            m2.metric("MSE", f"{metrics['MSE']:.2f}")
            m3.metric("RMSE", f"{metrics['RMSE']:.2f}")
            m4.metric("R² Score", f"{metrics['R2 Score']:.4f}")

            st.caption(
                "Metrics are calculated using the chronological test dataset."
            )

            # Chronological Test Dataset Comparison
            st.markdown("#### Test Dataset - Actual vs Predicted")

            test_path = os.path.join(
                BASE_DIR, "reports", "prediction_comparison.csv"
            )

            test_df = pd.read_csv(test_path)

            test_df["date"] = pd.to_datetime(test_df["date"])
            selected_dates = pd.to_datetime(filtered_df["date"])

            # Apply the dashboard campaign and date filters
            selected_campaigns = filtered_df["campaign_id"].unique()

            test_df = test_df[
                (test_df["campaign_id"].isin(selected_campaigns)) &
                (test_df["date"] >= selected_dates.min()) &
                (test_df["date"] <= selected_dates.max())
            ].copy()

            if not test_df.empty:

                test_actual = test_df["Actual Conversions"].sum()
                test_predicted = test_df["Predicted Conversions"].sum()
                test_mae = test_df["Absolute Error"].mean()

                t1, t2, t3 = st.columns(3)

                t1.metric(
                    "Test Actual Conversions",
                    f"{test_actual:,.0f}"
                )

                t2.metric(
                    "Test Predicted Conversions",
                    f"{test_predicted:,.2f}"
                )

                t3.metric(
                    "Test Dataset MAE",
                    f"{test_mae:.2f}"
                )

                st.markdown("##### Test Dataset Prediction Records")

                st.dataframe(
                    test_df.round(2),
                    width="stretch",
                    hide_index=True
                )

                test_summary = test_df.groupby(
                    ["campaign_id", "campaign_name"]
                ).agg({
                    "Actual Conversions": "sum",
                    "Predicted Conversions": "sum"
                }).reset_index()

                fig_test = px.bar(
                    test_summary,
                    x="campaign_name",
                    y=[
                        "Actual Conversions",
                        "Predicted Conversions"
                    ],
                    barmode="group",
                    title="Chronological Test Set: Actual vs Predicted",
                    template="plotly_dark"
                )

                fig_test.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e2e8f0")
                )

                st.plotly_chart(
                    fig_test,
                    width="stretch"
                )

            else:
                st.warning(
                    "No chronological test records found for the selected filters."
                )


            # Actual vs Predicted totals
            st.markdown("#### Conversion Prediction Summary")

            actual_total = prediction_df["conversions"].sum()
            predicted_total = prediction_df["predicted_conversions"].sum()

            p1, p2 = st.columns(2)

            p1.metric("Actual Conversions", f"{actual_total:,.0f}")
            p2.metric("Predicted Conversions", f"{predicted_total:,.2f}")

            # Campaign-wise comparison
            prediction_summary = prediction_df.groupby(
                ["campaign_id", "campaign_name"]
            ).agg({
                "conversions": "sum",
                "predicted_conversions": "sum"
            }).reset_index()

            prediction_summary.rename(
                columns={
                    "conversions": "Actual Conversions",
                    "predicted_conversions": "Predicted Conversions"
                },
                inplace=True
            )

            st.markdown("#### Campaign-wise Prediction Results")

            st.dataframe(
                prediction_summary.round(2),
                width="stretch",
                hide_index=True
            )

            # Feature Importance Analysis
            st.markdown("#### ML Feature Importance")

            importance_path = os.path.join(
                BASE_DIR, "reports", "feature_importance.csv"
            )

            importance_df = pd.read_csv(importance_path)

            fig_importance = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Factors Influencing Conversion Predictions",
                text_auto=".3f",
                template="plotly_dark"
            )

            fig_importance.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"),
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(
                fig_importance,
                width="stretch"
            )

            # Actual vs Predicted Chart
            st.markdown("#### Actual vs Predicted Conversions")

            fig_prediction = px.bar(
                prediction_summary,
                x="campaign_name",
                y=[
                    "Actual Conversions",
                    "Predicted Conversions"
                ],
                barmode="group",
                title="Campaign-wise Conversion Comparison",
                template="plotly_dark"
            )

            fig_prediction.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0")
            )

            st.plotly_chart(
                fig_prediction,
                width="stretch"
            )

            st.info(
                "Predictions are generated for selected historical "
                "campaign records. They are not future conversion forecasts."
            )

    except Exception as e:
        st.error(f"ML Prediction Error: {e}")


# -----------------------------------
# PDF REPORT DOWNLOAD
# -----------------------------------

st.sidebar.markdown("---")
st.sidebar.subheader("Campaign Report")

if st.sidebar.button("Generate PDF Report"):

    try:
        pdf_file = generate_pdf_report()

        with open(pdf_file, "rb") as file:
            st.sidebar.download_button(
                label="Download Campaign Report",
                data=file,
                file_name="MarketMind_AI_Campaign_Report.pdf",
                mime="application/pdf"
            )

        st.sidebar.success("PDF report generated successfully!")

    except Exception as e:
        st.sidebar.error(f"PDF Report Error: {e}")


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; padding:20px; color:#94a3b8;">
    <b>✦ MarketMind AI</b><br>
    AI-Driven Performance Marketing & Campaign Optimization System<br>
    <small>Academic Project Demonstration | 90 Days Synthetic Data</small>
</div>
""", unsafe_allow_html=True)

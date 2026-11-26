
import streamlit as st
import pandas as pd
import os
import sys
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------
# PROJECT CONFIGURATION
# ---------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.train_model import train_full_store_model
from src.forecasting import (
    predict_future_14_days,
    forecast_summary
)
from src.weather import get_weather_forecast

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "feature_engineered_data.xlsx"
)

st.set_page_config(
    page_title="RestaurantIQ | Sales Intelligence",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# CUSTOM DESIGN
# ---------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F5F7FB;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: #F9FAFB !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 5px;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.hero {
    background: linear-gradient(120deg, #111827, #1E40AF);
    padding: 28px 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 5px;
}

.hero p {
    color: #DBEAFE;
    margin-bottom: 0;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #172554;
    margin-top: 12px;
    margin-bottom: 15px;
}

.kpi-card {
    background: white;
    padding: 20px;
    border: 1px solid #E5EAF3;
    border-radius: 15px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    min-height: 115px;
}

.kpi-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #172554;
    font-size: 25px;
    font-weight: 800;
    margin-top: 10px;
}

.kpi-note {
    color: #94A3B8;
    font-size: 11px;
    margin-top: 5px;
}

.insight-card {
    background: white;
    padding: 18px;
    border: 1px solid #E5EAF3;
    border-radius: 14px;
    margin-bottom: 12px;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding: 25px 0 5px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: transparent;
    border-radius: 10px;
    padding: 10px 12px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #1E293B;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: #1D4ED8;
    color: white !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 8px;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------
# DATA LOADING
# ---------------------------------

@st.cache_data
def load_data(path):
    return pd.read_excel(path)


try:
    df = load_data(DATA_PATH)
except Exception as e:
    st.error(f"Unable to load sales data: {e}")
    st.stop()


# ---------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.markdown("""
<div style="padding:15px 5px 25px 5px;">
    <h1 style="color:#60A5FA; font-size:27px; margin:0;">
        RestaurantIQ
    </h1>
    <p style="color:#9CA3AF; font-size:11px; letter-spacing:1px;">
        SALES INTELLIGENCE PLATFORM
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### NAVIGATION")

page_labels = {
    "Overview": "▦   Overview",
    "Historical Analytics": "▤   Historical Analytics",
    "Sales Forecast": "↗   Sales Forecast",
    "Model Intelligence": "◈   Model Intelligence",
    "Business Insights": "✦   Business Insights"
}

page = st.sidebar.radio(
    "Go to",
    list(page_labels.keys()),
    format_func=lambda x: page_labels[x],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### STORE SELECTION")

store_mapping = (
    df[["store_iden_no", "city", "state"]]
    .drop_duplicates()
    .sort_values("store_iden_no")
)

store_options = {
    f"{row.store_iden_no} | {row.city}, {row.state}":
    row.store_iden_no
    for _, row in store_mapping.iterrows()
}

selected = st.sidebar.selectbox(
    "Select restaurant store",
    list(store_options.keys())
)

store_id = store_options[selected]

store_df = df[
    df["store_iden_no"] == store_id
].copy()

store_df["busi_date"] = pd.to_datetime(
    store_df["busi_date"]
)

store_df = store_df.sort_values("busi_date")

city = store_df.iloc[-1]["city"]
state = store_df.iloc[-1]["state"]

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Selected Store:** {store_id}"
)
st.sidebar.caption(f"{city}, {state}")

st.sidebar.markdown("---")
st.sidebar.caption("Machine Learning • Analytics • Forecasting")


# ---------------------------------
# COMMON CALCULATIONS
# ---------------------------------

total_sales = store_df["actual_sales"].sum()
average_sales = store_df["actual_sales"].mean()
highest_sales = store_df["actual_sales"].max()
total_records = len(store_df)


# ---------------------------------
# HELPER: KPI CARD
# ---------------------------------

def kpi_card(label, value, note):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------------------------
# HELPER: PAGE HEADER
# ---------------------------------

def page_header(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------------------------
# HELPER: FORECAST GENERATION
# ---------------------------------

def generate_forecast():

    try:
        with st.spinner(
            "Training XGBoost model and generating forecast..."
        ):

            model_data = train_full_store_model(
                DATA_PATH,
                store_id
            )

            importance_df = pd.DataFrame({
                "Feature": model_data["features"],
                "Importance": model_data["model"].feature_importances_
            })

            importance_df = importance_df.sort_values(
                "Importance",
                ascending=False
            )

            weather = get_weather_forecast(
                city,
                state
            )

            forecast = predict_future_14_days(
                model_data,
                weather
            )

            st.session_state["feature_importance"] = importance_df
            st.session_state["metrics"] = model_data["metrics"]
            st.session_state["comparison"] = model_data["comparison"]
            st.session_state["forecast"] = forecast
            st.session_state["weather"] = weather
            st.session_state["forecast_store_id"] = store_id
            st.session_state["forecast_city"] = city
            st.session_state["forecast_state"] = state

        st.success("Forecast generated successfully!")

    except Exception as e:
        st.error(f"Forecast generation failed: {e}")


# ---------------------------------
# FORECAST SESSION CHECK
# ---------------------------------

has_forecast = (
    "forecast" in st.session_state
    and st.session_state.get("forecast_store_id") == store_id
)

if has_forecast:
    forecast = st.session_state["forecast"]
    weather = st.session_state["weather"]
    metrics = st.session_state["metrics"]
    comparison = st.session_state["comparison"]
    importance_df = st.session_state["feature_importance"]


# =================================
# PAGE 1: OVERVIEW
# =================================

if page == "Overview":

    page_header(
        "Restaurant Performance Overview",
        "Monitor historical performance and explore machine learning based sales forecasting."
    )

    st.markdown(
        f"**Selected Outlet:** {city}, {state}  "
        f"·  **Store ID:** {store_id}"
    )

    st.markdown(
        '<div class="section-title">Historical Performance</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        kpi_card(
            "TOTAL HISTORICAL SALES",
            f"{total_sales:,.2f}",
            "Total recorded sales"
        )

    with c2:
        kpi_card(
            "AVERAGE DAILY SALES",
            f"{average_sales:,.2f}",
            "Historical daily average"
        )

    with c3:
        kpi_card(
            "HIGHEST DAILY SALES",
            f"{highest_sales:,.2f}",
            "Highest recorded sales"
        )

    with c4:
        kpi_card(
            "HISTORICAL RECORDS",
            f"{total_records:,}",
            "Available data records"
        )

    st.markdown(
        '<div class="section-title">Historical Sales Trend</div>',
        unsafe_allow_html=True
    )

    fig = px.area(
        store_df,
        x="busi_date",
        y="actual_sales",
        template="plotly_white",
        labels={
            "busi_date": "Date",
            "actual_sales": "Sales"
        }
    )

    fig.update_traces(
        line_color="#2563EB",
        fillcolor="rgba(37,99,235,0.12)"
    )

    fig.update_layout(
        height=370,
        margin=dict(l=10, r=10, t=20, b=10),
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        '<div class="section-title">Sales Analysis</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        monthly = store_df.copy()
        monthly["Month"] = monthly["busi_date"].dt.to_period(
            "M"
        ).astype(str)

        monthly_sales = (
            monthly.groupby("Month", as_index=False)["actual_sales"]
            .sum()
        )

        fig_month = px.bar(
            monthly_sales,
            x="Month",
            y="actual_sales",
            template="plotly_white",
            labels={
                "actual_sales": "Sales",
                "Month": "Month"
            }
        )

        fig_month.update_traces(marker_color="#2563EB")
        fig_month.update_layout(height=320)

        st.plotly_chart(
            fig_month,
            use_container_width=True
        )

    with col2:
        weekday_order = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]

        weekday_sales = (
            store_df.groupby("day_name")["actual_sales"]
            .mean()
            .reindex(weekday_order)
            .dropna()
            .reset_index()
        )

        fig_week = px.bar(
            weekday_sales,
            x="day_name",
            y="actual_sales",
            template="plotly_white",
            labels={
                "day_name": "Weekday",
                "actual_sales": "Average Sales"
            }
        )

        fig_week.update_traces(marker_color="#0D9488")
        fig_week.update_layout(height=320)

        st.plotly_chart(
            fig_week,
            use_container_width=True
        )

    st.markdown(
        '<div class="section-title">Forecast Status</div>',
        unsafe_allow_html=True
    )

    if has_forecast:
        summary = forecast_summary(forecast)
        st.success(
            f"Forecast available for Store {store_id}. "
            f"14-day predicted sales: "
            f"{summary['Total Forecast Sales']:,.2f}"
        )
    else:
        st.info(
            "No forecast has been generated for this store yet. "
            "Open Sales Forecast to generate one."
        )


# =================================
# PAGE 2: HISTORICAL ANALYTICS
# =================================

elif page == "Historical Analytics":

    page_header(
        "Historical Sales Analytics",
        "Explore restaurant sales patterns and historical business performance."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        kpi_card(
            "TOTAL SALES",
            f"{total_sales:,.2f}",
            "Historical revenue"
        )

    with c2:
        kpi_card(
            "AVERAGE SALES",
            f"{average_sales:,.2f}",
            "Average per record"
        )

    with c3:
        kpi_card(
            "RECORDS",
            f"{total_records:,}",
            "Historical observations"
        )

    st.markdown("### Sales Trend")

    date_range = st.date_input(
        "Select date range",
        value=(
            store_df["busi_date"].min().date(),
            store_df["busi_date"].max().date()
        )
    )

    filtered_df = store_df.copy()

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        filtered_df = filtered_df[
            (filtered_df["busi_date"].dt.date >= date_range[0])
            & (filtered_df["busi_date"].dt.date <= date_range[1])
        ]

    if not filtered_df.empty:

        fig = px.line(
            filtered_df,
            x="busi_date",
            y="actual_sales",
            markers=True,
            template="plotly_white",
            labels={
                "busi_date": "Date",
                "actual_sales": "Sales"
            }
        )

        fig.update_traces(line_color="#2563EB")
        fig.update_layout(height=400)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning("No sales records found for this date range.")

    col1, col2 = st.columns(2)

    with col1:
        monthly = store_df.copy()
        monthly["Month"] = monthly["busi_date"].dt.to_period(
            "M"
        ).astype(str)

        monthly_sales = (
            monthly.groupby("Month", as_index=False)["actual_sales"]
            .sum()
        )

        fig = px.bar(
            monthly_sales,
            x="Month",
            y="actual_sales",
            template="plotly_white",
            title="Monthly Sales"
        )

        fig.update_traces(marker_color="#2563EB")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        weekday_order = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]

        weekday_sales = (
            store_df.groupby("day_name")["actual_sales"]
            .mean()
            .reindex(weekday_order)
            .dropna()
            .reset_index()
        )

        fig = px.bar(
            weekday_sales,
            x="day_name",
            y="actual_sales",
            template="plotly_white",
            title="Average Sales by Weekday"
        )

        fig.update_traces(marker_color="#0D9488")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("View Historical Sales Records"):
        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

    st.download_button(
        "Download Historical Sales CSV",
        filtered_df.to_csv(index=False),
        file_name=f"historical_sales_{store_id}.csv",
        mime="text/csv"
    )


# =================================
# PAGE 3: SALES FORECAST
# =================================

elif page == "Sales Forecast":

    page_header(
        "Future Sales Forecasting",
        "Generate machine learning based sales predictions for the next 14 days."
    )

    st.markdown(
        f"**Selected Store:** {store_id} · {city}, {state}"
    )

    if st.button(
        "Generate 14-Day Sales Forecast",
        type="primary",
        use_container_width=True
    ):
        generate_forecast()
        st.rerun()

    if has_forecast:

        forecast = st.session_state["forecast"]
        weather = st.session_state["weather"]

        summary = forecast_summary(forecast)

        st.markdown("### Forecast Summary")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            kpi_card(
                "TOTAL FORECAST SALES",
                f"{summary['Total Forecast Sales']:,.2f}",
                "Next 14 days"
            )

        with c2:
            kpi_card(
                "AVERAGE DAILY SALES",
                f"{summary['Average Daily Sales']:,.2f}",
                "Predicted average"
            )

        with c3:
            kpi_card(
                "HIGHEST SALES DATE",
                str(summary["Highest Sales Date"]),
                "Expected peak day"
            )

        with c4:
            kpi_card(
                "HIGHEST PREDICTION",
                f"{summary['Highest Sales']:,.2f}",
                "Maximum predicted sales"
            )

        forecast_chart = forecast.copy()
        forecast_chart["date"] = pd.to_datetime(
            forecast_chart["date"]
        )

        fig = px.area(
            forecast_chart,
            x="date",
            y="predicted_sales",
            template="plotly_white",
            markers=True,
            labels={
                "date": "Date",
                "predicted_sales": "Predicted Sales"
            }
        )

        fig.update_traces(
            line_color="#2563EB",
            fillcolor="rgba(37,99,235,0.12)"
        )

        fig.update_layout(height=400)

        st.markdown("### 14-Day Forecast Trend")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("### Forecast Details")

        st.dataframe(
            forecast,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Forecast CSV",
            forecast.to_csv(index=False),
            file_name=f"forecast_store_{store_id}.csv",
            mime="text/csv"
        )

        st.markdown("### Weather Forecast")

        st.caption(f"Weather information for {city}, {state}")

        st.dataframe(
            weather,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "Click Generate 14-Day Sales Forecast to see predictions."
        )


# =================================
# PAGE 4: MODEL INTELLIGENCE
# =================================

elif page == "Model Intelligence":

    page_header(
        "Machine Learning Intelligence",
        "Evaluate model performance and understand the features influencing predictions."
    )

    if has_forecast:

        st.markdown("### Model Performance Evaluation")

        c1, c2, c3 = st.columns(3)

        with c1:
            kpi_card(
                "MAE",
                str(metrics["MAE"]),
                "Mean Absolute Error"
            )

        with c2:
            kpi_card(
                "RMSE",
                str(metrics["RMSE"]),
                "Root Mean Squared Error"
            )

        with c3:
            kpi_card(
                "R² SCORE",
                str(metrics["R2 Score"]),
                "Coefficient of determination"
            )

        st.caption(
            "Evaluation uses the last 14 historical days "
            "as a chronological test period."
        )

        st.markdown("### Actual vs Predicted Sales")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=comparison["Date"],
                y=comparison["Actual Sales"],
                mode="lines+markers",
                name="Actual Sales",
                line=dict(color="#2563EB", width=3)
            )
        )

        fig.add_trace(
            go.Scatter(
                x=comparison["Date"],
                y=comparison["Predicted Sales"],
                mode="lines+markers",
                name="Predicted Sales",
                line=dict(color="#F59E0B", width=3)
            )
        )

        fig.update_layout(
            template="plotly_white",
            height=400,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        with st.expander("View Evaluation Data"):
            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

        st.markdown("### Explainable ML - Feature Importance")

        top_features = importance_df.head(10).sort_values(
            "Importance",
            ascending=True
        )

        fig = px.bar(
            top_features,
            x="Importance",
            y="Feature",
            orientation="h",
            template="plotly_white",
            labels={
                "Importance": "Importance Score",
                "Feature": "Model Feature"
            }
        )

        fig.update_traces(marker_color="#0D9488")
        fig.update_layout(height=420)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Feature importance indicates how much the trained "
            "XGBoost model relies on each feature. It does not "
            "establish causation."
        )

        with st.expander("View All Feature Importance Values"):
            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.warning(
            "Generate a forecast first to view model evaluation "
            "and feature importance."
        )


# =================================
# PAGE 5: BUSINESS INSIGHTS
# =================================

elif page == "Business Insights":

    page_header(
        "Smart Restaurant Business Insights",
        "Understand predicted demand and explore data-driven operational suggestions."
    )

    if has_forecast:

        forecast = st.session_state["forecast"]

        avg_sales = forecast["predicted_sales"].mean()
        highest = forecast["predicted_sales"].max()
        lowest = forecast["predicted_sales"].min()

        high_days = forecast[
            forecast["predicted_sales"] > avg_sales * 1.20
        ]

        low_days = forecast[
            forecast["predicted_sales"] < avg_sales * 0.80
        ]

        c1, c2, c3 = st.columns(3)

        with c1:
            kpi_card(
                "AVERAGE PREDICTED SALES",
                f"{avg_sales:,.2f}",
                "Next 14 days"
            )

        with c2:
            kpi_card(
                "HIGHEST PREDICTED SALES",
                f"{highest:,.2f}",
                "Expected peak"
            )

        with c3:
            kpi_card(
                "LOWEST PREDICTED SALES",
                f"{lowest:,.2f}",
                "Expected minimum"
            )

        st.markdown("### Demand Analysis")

        if not high_days.empty:
            st.success(
                f"High demand expected on {len(high_days)} day(s). "
                "Consider additional inventory and staff planning."
            )
            st.dataframe(
                high_days,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No high-demand days identified using the current threshold.")

        if not low_days.empty:
            st.warning(
                f"Lower sales expected on {len(low_days)} day(s). "
                "Consider promotional offers or suitable staffing adjustments."
            )
            st.dataframe(
                low_days,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No low-demand days identified using the current threshold.")

        st.markdown("### Forecasted Sales Distribution")

        fig = px.histogram(
            forecast,
            x="predicted_sales",
            nbins=8,
            template="plotly_white",
            labels={
                "predicted_sales": "Predicted Sales"
            }
        )

        fig.update_traces(marker_color="#2563EB")
        fig.update_layout(height=350)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Recommendations are generated using predefined "
            "thresholds based on average predicted sales."
        )

    else:
        st.warning(
            "Generate a forecast first to view business insights."
        )


# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown("""
<div class="footer">
    RestaurantIQ · Restaurant Sales Forecasting & Analytics Platform
    <br>
    Developed using Python, XGBoost, Streamlit and Open-Meteo API
</div>
""", unsafe_allow_html=True)

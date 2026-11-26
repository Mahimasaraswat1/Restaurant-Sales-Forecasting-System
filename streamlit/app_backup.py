
import streamlit as st
import pandas as pd
import os
import sys

# -----------------------
# Project configuration
# -----------------------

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


st.set_page_config(
    page_title="Restaurant Sales Analytics",
    page_icon="🍽️",
    layout="wide"
)


# -----------------------
# Load data
# -----------------------

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "feature_engineered_data.xlsx"
)


@st.cache_data
def load_data(path):
    return pd.read_excel(path)


try:
    df = load_data(DATA_PATH)
except Exception as e:
    st.error(f"Unable to load sales data: {e}")
    st.stop()


# -----------------------
# Dashboard heading
# -----------------------

st.title("🍽️ Restaurant Sales Forecasting & Analytics")

st.markdown(
    "### Machine Learning Based 14-Day Sales Prediction System"
)

st.caption(
    "Analyze historical restaurant performance and forecast future sales "
    "using XGBoost and real-time weather information."
)

st.divider()


# -----------------------
# Sidebar
# -----------------------

st.sidebar.title("Dashboard Controls")

store_mapping = (
    df[["store_iden_no", "city", "state"]]
    .drop_duplicates()
    .sort_values("store_iden_no")
)

store_options = {
    f"{row.store_iden_no} - {row.city}, {row.state}":
    row.store_iden_no
    for _, row in store_mapping.iterrows()
}

selected = st.sidebar.selectbox(
    "Select Restaurant Store",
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
st.sidebar.info(
    f"Selected Store: {store_id}\n\n"
    f"Location: {city}, {state}"
)


# -----------------------
# Historical sales overview
# -----------------------

st.subheader("📊 Historical Sales Overview")

total_historical_sales = store_df["actual_sales"].sum()
average_historical_sales = store_df["actual_sales"].mean()
highest_historical_sales = store_df["actual_sales"].max()
total_records = len(store_df)

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Total Historical Sales",
    f"{total_historical_sales:,.2f}"
)

m2.metric(
    "Average Daily Sales",
    f"{average_historical_sales:,.2f}"
)

m3.metric(
    "Highest Daily Sales",
    f"{highest_historical_sales:,.2f}"
)

m4.metric(
    "Historical Records",
    f"{total_records:,}"
)

st.divider()


# -----------------------
# Historical sales chart
# -----------------------

st.subheader("📈 Historical Sales Trend")

historical_chart = (
    store_df[["busi_date", "actual_sales"]]
    .set_index("busi_date")
)

st.line_chart(
    historical_chart,
    use_container_width=True
)

# -----------------------
# Monthly and weekday analysis
# -----------------------

st.divider()

st.subheader("📊 Sales Performance Analysis")

col1, col2 = st.columns(2)

# Monthly sales analysis
with col1:

    st.markdown("#### Monthly Sales")

    monthly_data = store_df.copy()

    monthly_data["Month"] = (
        monthly_data["busi_date"].dt.to_period("M").astype(str)
    )

    monthly_sales = (
        monthly_data.groupby("Month")["actual_sales"]
        .sum()
        .reset_index()
    )

    monthly_sales = monthly_sales.set_index("Month")

    st.bar_chart(
        monthly_sales,
        use_container_width=True
    )

# Weekday sales analysis
with col2:

    st.markdown("#### Average Sales by Weekday")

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

    weekday_sales = weekday_sales.set_index("day_name")

    st.bar_chart(
        weekday_sales,
        use_container_width=True
    )



with st.expander("View Historical Sales Data"):
    st.dataframe(
        store_df,
        use_container_width=True
    )

    historical_csv = store_df.to_csv(index=False)

    st.download_button(
        "Download Historical Data",
        historical_csv,
        file_name=f"historical_sales_store_{store_id}.csv",
        mime="text/csv"
    )


st.divider()


# -----------------------
# Generate forecast
# -----------------------

st.subheader("🔮 Future Sales Forecast")

st.write(
    "Generate a machine learning based sales forecast "
    "for the next 14 days."
)

if st.sidebar.button(
    "🚀 Generate 14-Day Forecast",
    use_container_width=True
):

    try:
        with st.spinner(
            "Training XGBoost model and generating forecast..."
        ):

            
            model_data = train_full_store_model(
                DATA_PATH,
                store_id
            )

            # Extract XGBoost feature importance
            importance_df = pd.DataFrame({
                "Feature": model_data["features"],
                "Importance": model_data["model"].feature_importances_
            })

            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=False
            )

            st.session_state["feature_importance"] = importance_df

            # Get weather forecast
            weather = get_weather_forecast(
                city,
                state
            )

            # Generate future predictions
            forecast = predict_future_14_days(
                model_data,
                weather
            )

            st.session_state["metrics"] = model_data["metrics"]
            st.session_state["comparison"] = model_data["comparison"]
            st.session_state["forecast"] = forecast
            st.session_state["weather"] = weather
            st.session_state["forecast_store_id"] = store_id
            st.session_state["city"] = city
            st.session_state["state"] = state


        st.success("14-day forecast generated successfully!")

    except Exception as e:
        st.error(f"Forecast generation failed: {e}")



# -----------------------
# Forecast results
# -----------------------

if (
    "forecast" in st.session_state
    and st.session_state.get("forecast_store_id") == store_id
):

    forecast = st.session_state["forecast"]
    weather = st.session_state["weather"]

    # -----------------------
    # Model evaluation
    # -----------------------

    st.divider()
    
    # Explainable AI - Feature Importance

    st.divider()
    st.subheader("🧠 Explainable AI - Feature Importance")

    importance_df = st.session_state["feature_importance"]

    top_features = importance_df.head(10).sort_values(
        "Importance",
        ascending=True
    )

    st.bar_chart(
        top_features.set_index("Feature"),
        x="Importance",
        horizontal=True
    )

    st.caption(
        "These values show how much the trained model relies "
        "on each feature. They do not establish causation."
    )

    with st.expander("View All Feature Importance Values"):
        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("🤖 Model Performance Evaluation")

    metrics = st.session_state["metrics"]
    comparison = st.session_state["comparison"]

    e1, e2, e3 = st.columns(3)

    e1.metric("Mean Absolute Error (MAE)", metrics["MAE"])
    e2.metric("Root Mean Squared Error (RMSE)", metrics["RMSE"])
    e3.metric("R² Score", metrics["R2 Score"])

    st.caption(
        "Evaluation based on the last 14 historical days "
        "using a chronological train-test split."
    )

    st.subheader("📊 Actual vs Predicted Sales")

    comparison_chart = comparison.set_index("Date")[
        ["Actual Sales", "Predicted Sales"]
    ]

    st.line_chart(
        comparison_chart,
        use_container_width=True
    )

    with st.expander("View Actual vs Predicted Data"):
        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

    # -----------------------
    # Future sales forecast
    # -----------------------

    st.divider()
    
    # -----------------------
    # Smart Business Recommendations
    # -----------------------

    st.divider()
    st.subheader("💡 Smart Restaurant Business Insights")

    avg_sales = forecast["predicted_sales"].mean()
    highest_sales = forecast["predicted_sales"].max()
    lowest_sales = forecast["predicted_sales"].min()

    high_days = forecast[
        forecast["predicted_sales"] > avg_sales * 1.20
    ]

    low_days = forecast[
        forecast["predicted_sales"] < avg_sales * 0.80
    ]

    st.write(
        f"Average predicted daily sales: {avg_sales:,.2f}"
    )

    if not high_days.empty:
        st.success(
            f"📈 High demand expected on "
            f"{len(high_days)} day(s). Consider preparing "
            f"additional inventory and staff."
        )

    if not low_days.empty:
        st.warning(
            f"📉 Lower sales expected on "
            f"{len(low_days)} day(s). Consider promotional "
            f"offers to attract customers."
        )

    st.info(
        f"💰 Highest predicted sales: {highest_sales:,.2f}. "
        f"Lowest predicted sales: {lowest_sales:,.2f}."
    )

    st.subheader("📅 14-Day Sales Forecast")

    summary = forecast_summary(forecast)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Forecast Sales",
        f"{summary['Total Forecast Sales']:,.2f}"
    )

    c2.metric(
        "Average Daily Sales",
        f"{summary['Average Daily Sales']:,.2f}"
    )

    c3.metric(
        "Highest Sales Date",
        summary["Highest Sales Date"]
    )

    c4.metric(
        "Highest Predicted Sales",
        f"{summary['Highest Sales']:,.2f}"
    )

    st.subheader("📈 Predicted Sales Trend")

    forecast_chart = forecast.copy()
    forecast_chart["date"] = pd.to_datetime(
        forecast_chart["date"]
    )

    st.line_chart(
        forecast_chart.set_index("date")["predicted_sales"],
        use_container_width=True
    )

    st.subheader("Forecast Details")

    st.dataframe(
        forecast,
        use_container_width=True,
        hide_index=True
    )

    forecast_csv = forecast.to_csv(index=False)

    st.download_button(
        "⬇️ Download Forecast CSV",
        forecast_csv,
        file_name=f"sales_forecast_store_{store_id}.csv",
        mime="text/csv"
    )

    # -----------------------
    # Weather information
    # -----------------------

    st.divider()
    st.subheader("🌤️ 14-Day Weather Forecast")

    st.caption(
        f"Weather information for {city}, {state}"
    )

    st.dataframe(
        weather,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info(
        "Select a store and click 'Generate 14-Day Forecast' "
        "in the sidebar to view future sales predictions."
    )


# -----------------------
# Footer
# -----------------------

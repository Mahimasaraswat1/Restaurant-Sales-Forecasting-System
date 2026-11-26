import numpy as np
import pandas as pd


def recursive_predict_test(model, X_test, y_train):

    """
    Predict the last 14 days recursively.

    Parameters
    ----------
    model : trained XGBoost model

    X_test : dataframe of last 14 rows

    y_train : training target (actual sales)

    Returns
    -------
    predictions : list
    """

    predictions = []

    # Complete sales history till end of training
    history = list(y_train.values)

    # Predict one day at a time
    for i in range(len(X_test)):

        # Copy current day's features
        row = X_test.iloc[i].copy()

        # ----------------------------
        # Update lag features
        # ----------------------------

        row["lag_1"] = history[-1]

        row["lag_7"] = history[-7]

        row["rolling_mean_7"] = np.mean(history[-7:])

        row["rolling_mean_14"] = np.mean(history[-14:])

        row["rolling_std_7"] = np.std(history[-7:])

        # Convert to dataframe
        row_df = pd.DataFrame([row])

        # Predict
        pred = model.predict(row_df)[0]

        # Save prediction
        predictions.append(pred)

        # Update history
        history.append(pred)

    return predictions

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def calculate_metrics(y_test, predictions):

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    mape = np.mean(np.abs((y_test.values - predictions) / y_test.values)) * 100

    r2 = r2_score(y_test, predictions)

    print("\nModel Performance")
    print("----------------------------")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"MAPE : {mape:.2f}%")
    print(f"R²   : {r2:.4f}")

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2
    }

def safe_label_encode(encoder, value):
    """
    Encodes a categorical value using a fitted LabelEncoder.
    If the value was never seen during training,
    it falls back to the first known class.
    """

    if value in encoder.classes_:
        return encoder.transform([value])[0]

    return 0

def predict_future_14_days(model_data, weather_df):

    """
    Predict next 14 days recursively.
    """

    import pandas as pd
    import numpy as np

    # Extract everything
    model = model_data["model"]
    store_df = model_data["store_df"]
    le_weather = model_data["le_weather"]
    le_day = model_data["le_day"]
    features = model_data["features"]

    # Latest historical row
    latest = store_df.iloc[-1].copy()

    # History of actual sales
    history = list(store_df["actual_sales"].values)

    predictions = []

    forecast_rows = []

    for _, weather_row in weather_df.iterrows():

        row = latest.copy()

        # -------------------------
        # Date Features
        # -------------------------

        future_date = pd.to_datetime(weather_row["date"])

        row["year"] = future_date.year
        row["month"] = future_date.month
        row["day"] = future_date.day
        row["week"] = future_date.isocalendar().week
        row["quarter"] = future_date.quarter

        day_name = future_date.day_name()

        row["day_name"] = safe_label_encode(
            le_day,
            day_name
        )

        row["day_of_week"] = future_date.weekday()

        row["is_weekend"] = int(
            future_date.weekday() >= 5
        )

        # Holiday (can improve later)
        row["is_holiday"] = 0

        # -------------------------
        # Weather
        # -------------------------

        row["maxtempc"] = weather_row["maxtempc"]
        row["mintempc"] = weather_row["mintempc"]

        row["weather_iid"] = safe_label_encode(
            le_weather,
            weather_row["weather_iid"]
        )

        # -------------------------
        # Lag Features
        # -------------------------

        row["lag_1"] = history[-1]

        row["lag_7"] = history[-7]

        row["rolling_mean_7"] = np.mean(history[-7:])

        row["rolling_mean_14"] = np.mean(history[-14:])

        row["rolling_std_7"] = np.std(history[-7:])

        row["is_closed"] = 0

        # Keep only model features
        X = pd.DataFrame([row])[features]

        prediction = model.predict(X)[0]

        

        history.append(prediction)




        row["actual_sales"] = prediction
        latest = row.copy()

 

        forecast_rows.append({
    "date": future_date.date(),
    "weather": weather_row["weather_iid"],
    "max_temp": weather_row["maxtempc"],
    "min_temp": weather_row["mintempc"],
    "predicted_sales": round(float(prediction), 2)
})
    forecast_df = pd.DataFrame(forecast_rows)

    return forecast_df

def forecast_summary(forecast_df):

    total_sales = forecast_df["predicted_sales"].sum()

    average_sales = forecast_df["predicted_sales"].mean()

    max_sales_day = (
        forecast_df
        .loc[
            forecast_df["predicted_sales"].idxmax()
        ]
    )


    return {
        "Total Forecast Sales":
            round(total_sales,2),

        "Average Daily Sales":
            round(average_sales,2),

        "Highest Sales Date":
            str(max_sales_day["date"]),

        "Highest Sales":
            round(
                max_sales_day["predicted_sales"],
                2
            )
    }




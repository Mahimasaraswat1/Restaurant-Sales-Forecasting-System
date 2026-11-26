
import os
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURES = [
    "day_of_week",
    "is_closed",
    "weather_iid",
    "maxtempc",
    "mintempc",
    "year",
    "month",
    "day",
    "week",
    "quarter",
    "day_name",
    "is_weekend",
    "is_holiday",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7"
]


def load_store_data(file_path, store_id):
    df = pd.read_excel(file_path)

    store_df = df[
        df["store_iden_no"] == store_id
    ].copy()

    store_df = store_df.sort_values("busi_date")
    store_df.reset_index(drop=True, inplace=True)

    return store_df


def encode_columns(store_df):
    le_weather = LabelEncoder()
    le_day = LabelEncoder()

    store_df["weather_iid"] = le_weather.fit_transform(
        store_df["weather_iid"].astype(str)
    )

    store_df["day_name"] = le_day.fit_transform(
        store_df["day_name"].astype(str)
    )

    return store_df, le_weather, le_day


def train_xgboost(X_train, y_train):
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(store_df):
    if len(store_df) < 28:
        raise ValueError(
            "At least 28 historical records are required "
            "for the 14-day model evaluation."
        )

    # Keep the last 14 days for testing
    train_df = store_df.iloc[:-14].copy()
    test_df = store_df.iloc[-14:].copy()

    X_train = train_df[FEATURES]
    y_train = train_df["actual_sales"]

    X_test = test_df[FEATURES]
    y_test = test_df["actual_sales"]

    # Train only on historical training records
    evaluation_model = train_xgboost(
        X_train,
        y_train
    )

    # Recursive predictions for the test period
    history = list(y_train.values)
    predictions = []

    for i in range(len(X_test)):
        row = X_test.iloc[i].copy()

        row["lag_1"] = history[-1]
        row["lag_7"] = history[-7]
        row["rolling_mean_7"] = np.mean(history[-7:])
        row["rolling_mean_14"] = np.mean(history[-14:])
        row["rolling_std_7"] = np.std(history[-7:])

        prediction = evaluation_model.predict(
            pd.DataFrame([row])
        )[0]

        predictions.append(float(prediction))
        history.append(float(prediction))

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    metrics = {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "R2 Score": round(float(r2), 4)
    }

    # Actual vs predicted comparison
    comparison = pd.DataFrame({
        "Date": test_df["busi_date"].values,
        "Actual Sales": y_test.values,
        "Predicted Sales": predictions
    })

    comparison["Date"] = pd.to_datetime(
        comparison["Date"]
    )

    comparison["Predicted Sales"] = comparison[
        "Predicted Sales"
    ].round(2)

    return metrics, comparison


def train_full_store_model(file_path, store_id):

    # Load selected store data
    store_df = load_store_data(
        file_path,
        store_id
    )

    if store_df.empty:
        raise ValueError("No historical data found for this store.")

    # Encode categorical columns
    store_df, le_weather, le_day = encode_columns(
        store_df
    )

    # Evaluate on the last 14 historical days
    metrics, comparison = evaluate_model(
        store_df
    )

    # Train final model using all historical records
    X = store_df[FEATURES]
    y = store_df["actual_sales"]

    final_model = train_xgboost(X, y)

    # Save model in project models folder
    project_root = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    models_dir = os.path.join(
        project_root,
        "models"
    )

    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(
        models_dir,
        f"store_{store_id}_model.pkl"
    )

    joblib.dump(final_model, model_path)

    return {
        "model": final_model,
        "store_df": store_df,
        "le_weather": le_weather,
        "le_day": le_day,
        "features": FEATURES,
        "metrics": metrics,
        "comparison": comparison
    }

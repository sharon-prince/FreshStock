
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sales_forecasting_model.pkl"

sales_model = joblib.load(MODEL_PATH)


def validate_sales_data(historical_sales):

    sales = historical_sales.copy()

    sales.index = pd.to_datetime(sales.index)
    sales = pd.to_numeric(sales, errors="coerce")
    sales = sales.sort_index()

    if len(sales) < 14:
        raise ValueError(
            "At least 14 days of historical sales are required."
        )

    if sales.isna().any():
        raise ValueError(
            "Historical sales contain missing or invalid values."
        )

    if sales.index.has_duplicates:
        raise ValueError(
            "Historical sales contain duplicate dates."
        )

    if sales.index.tz is not None:
        raise ValueError(
            "Please provide dates without timezone information."
        )

    expected_dates = pd.date_range(
        start=sales.index.min(),
        end=sales.index.max(),
        freq="D"
    )

    if not sales.index.equals(expected_dates):
        raise ValueError(
            "Historical sales must contain consecutive daily dates."
        )

    if (sales < 0).any():
        raise ValueError(
            "Sales values cannot be negative."
        )

    return sales


def forecast_sales(historical_sales, horizon=1):

    if horizon not in [1, 7, 14, 30]:
        raise ValueError(
            "Forecast horizon must be 1, 7, 14, or 30 days."
        )

    sales = validate_sales_data(historical_sales)

    working_sales = sales.copy()

    forecast_records = []

    for day in range(horizon):

        next_date = (
            working_sales.index[-1] + pd.Timedelta(days=1)
        )

        features = pd.DataFrame([{
            "Lag_1": working_sales.iloc[-1],
            "Lag_7": working_sales.iloc[-7],
            "Lag_14": working_sales.iloc[-14],
            "Rolling_Mean_7": working_sales.iloc[-7:].mean(),
            "Rolling_Mean_14": working_sales.iloc[-14:].mean(),
            "Day_of_Week": next_date.dayofweek,
            "Month": next_date.month
        }])

        predicted_sales = float(
            sales_model.predict(features)[0]
        )

        # Sales cannot be negative
        predicted_sales = max(0.0, predicted_sales)

        forecast_records.append({
            "Forecast_Date": next_date,
            "Predicted_Sales": round(predicted_sales, 2)
        })

        # Append the prediction so it can be used
        # to generate the next day's forecast
        working_sales.loc[next_date] = predicted_sales

    return pd.DataFrame(forecast_records)


def forecast_next_day_sales(historical_sales):

    forecast_df = forecast_sales(
        historical_sales,
        horizon=1
    )

    return {
        "Forecast_Date": forecast_df.iloc[0]["Forecast_Date"].date(),
        "Predicted_Sales": forecast_df.iloc[0]["Predicted_Sales"]
    }

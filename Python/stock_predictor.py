
import pandas as pd
import numpy as np

from pathlib import Path
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "Data" / "Processed" /
    "Technical_Indicators.csv"
)

OUTPUT_DIR = PROJECT_DIR / "Data" / "Processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_FILE = OUTPUT_DIR / "Predictions.csv"
BACKTEST_FILE = OUTPUT_DIR / "Model_Backtest.csv"


# ==========================================
# 2. CONFIGURATION
# ==========================================

TEST_SIZE = 0.20
MINIMUM_RECORDS = 80

FEATURES = [
    "ClosePrice",
    "OpenPrice",
    "HighPrice",
    "LowPrice",
    "Volume",
    "SMA_20",
    "SMA_50",
    "EMA_12",
    "EMA_26",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "BB_Upper",
    "BB_Lower",
    "BB_Middle",
    "DailyReturnPct",
    "Volatility_20"
]


# ==========================================
# 3. LOAD DATA
# ==========================================

print("Loading technical indicators...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "Technical_Indicators.csv not found. "
        "Run technical_analysis.py first."
    )

df = pd.read_csv(INPUT_FILE)

df["Date"] = pd.to_datetime(df["Date"])

missing = [col for col in FEATURES if col not in df.columns]

if missing:
    raise ValueError(f"Missing features: {missing}")

df = df.sort_values(
    ["CompanySymbol", "Date"]
).reset_index(drop=True)

generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==========================================
# 4. MODEL TRAINING FUNCTION
# ==========================================

def train_stock_model(stock_df, symbol):

    stock_df = stock_df.copy()

    stock_df = stock_df.sort_values("Date").reset_index(drop=True)

    # Predict the NEXT trading session's closing price
    stock_df["NextClosePrice"] = (
        stock_df["ClosePrice"].shift(-1)
    )

    stock_df["TargetDate"] = stock_df["Date"].shift(-1)

    # Convert feature values to numeric
    stock_df[FEATURES] = stock_df[FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    # Keep valid feature rows
    valid_features = stock_df.dropna(
        subset=FEATURES
    ).copy()

    # Historical rows with a known next-day closing price
    training_data = valid_features.dropna(
        subset=["NextClosePrice"]
    ).copy()

    if len(training_data) < MINIMUM_RECORDS:
        print(
            f"Skipping {symbol}: insufficient records "
            f"({len(training_data)})"
        )
        return None, None

    X = training_data[FEATURES]
    y = training_data["NextClosePrice"]

    # ======================================
    # 5. CHRONOLOGICAL TRAIN / TEST SPLIT
    # ======================================

    split_index = int(len(training_data) * (1 - TEST_SIZE))

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    test_rows = training_data.iloc[split_index:]

    if len(X_test) == 0:
        print(f"Skipping {symbol}: insufficient test data.")
        return None, None

    # ======================================
    # 6. INITIALISE MODELS
    # ======================================

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    model_results = []

    # ======================================
    # 7. TRAIN AND EVALUATE
    # ======================================

    print(f"\nTraining models for {symbol}...")

    for model_name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        # Directional accuracy
        previous_close = test_rows["ClosePrice"].values

        actual_direction = (
            y_test.values > previous_close
        )

        predicted_direction = (
            predictions > previous_close
        )

        directional_accuracy = np.mean(
            actual_direction == predicted_direction
        ) * 100

        model_results.append({
            "ModelName": model_name,
            "Model": model,
            "MAE": mae,
            "RMSE": rmse,
            "DirectionalAccuracy": directional_accuracy
        })

        print(
            f"{model_name} | "
            f"MAE: {mae:.2f} | "
            f"RMSE: {rmse:.2f} | "
            f"Directional Accuracy: {directional_accuracy:.2f}%"
        )

    # ======================================
    # 8. SELECT BEST MODEL
    # ======================================

    best_result = min(
        model_results,
        key=lambda result: result["MAE"]
    )

    best_model_name = best_result["ModelName"]

    print(f"Selected model: {best_model_name}")

    # ======================================
    # 9. CREATE BACKTEST DATA
    # ======================================

    best_model = best_result["Model"]

    test_predictions = best_model.predict(X_test)

    backtest_df = pd.DataFrame({

        "CompanySymbol": symbol,

        "Date": test_rows["Date"].values,

        "TargetDate": test_rows["TargetDate"].values,

        "ActualClosePrice": y_test.values,

        "PredictedClosePrice": test_predictions,

        "ModelName": best_model_name

    })

    # ======================================
    # 10. RETRAIN ON ALL AVAILABLE DATA
    # ======================================

    final_model = models[best_model_name]

    final_model.fit(X, y)

    # ======================================
    # 11. PREDICT NEXT TRADING SESSION
    # ======================================

    latest_row = valid_features.iloc[[-1]]

    latest_features = latest_row[FEATURES]

    latest_close = float(
        latest_row["ClosePrice"].iloc[0]
    )

    predicted_price = float(
        final_model.predict(latest_features)[0]
    )

    expected_change = (
        (predicted_price - latest_close)
        / latest_close
    ) * 100

    forecast = {

        "CompanySymbol": symbol,

        "LatestDate": latest_row["Date"].iloc[0],

        "LatestClosePrice": latest_close,

        "PredictedNextClosePrice": predicted_price,

        "ExpectedChangePct": expected_change,

        "ForecastDirection": (
            "Up" if expected_change > 0
            else "Down" if expected_change < 0
            else "Flat"
        ),

        "SelectedModel": best_model_name,

        "MAE": best_result["MAE"],

        "RMSE": best_result["RMSE"],

        "DirectionalAccuracyPct": (
            best_result["DirectionalAccuracy"]
        ),

        "TrainingRecords": len(X_train),

        "TestingRecords": len(X_test),

        "ForecastGeneratedAt": generated_at,

        "ForecastHorizon": "Next Trading Session"

    }

    print(
        f"Latest Close: {latest_close:.2f} | "
        f"Predicted Close: {predicted_price:.2f}"
    )

    return forecast, backtest_df


# ==========================================
# 12. PROCESS ALL COMPANIES
# ==========================================

all_predictions = []
all_backtests = []

for symbol, stock_df in df.groupby("CompanySymbol"):

    result, backtest = train_stock_model(
        stock_df, symbol
    )

    if result is not None:

        all_predictions.append(result)

        all_backtests.append(backtest)


# ==========================================
# 13. EXPORT RESULTS
# ==========================================

if all_predictions:

    predictions_df = pd.DataFrame(all_predictions)

    backtest_final = pd.concat(
        all_backtests,
        ignore_index=True
    )

    predictions_df.to_csv(
        PREDICTION_FILE,
        index=False
    )

    backtest_final.to_csv(
        BACKTEST_FILE,
        index=False
    )

    print("\n====================================")
    print("STOCK PREDICTION COMPLETED")
    print("====================================")

    print("\nNext-session forecasts:")

    print(
        predictions_df[
            [
                "CompanySymbol",
                "LatestClosePrice",
                "PredictedNextClosePrice",
                "ExpectedChangePct",
                "SelectedModel"
            ]
        ].to_string(index=False)
    )

    print("\nPrediction file:", PREDICTION_FILE)

    print("Backtest file:", BACKTEST_FILE)

else:

    print("No predictions generated.")
    print("Check the input data and available records.")

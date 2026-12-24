
import pandas as pd
import numpy as np
from pathlib import Path

from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "Data" / "RAW" / "Stock_Prices.csv"

OUTPUT_DIR = PROJECT_DIR / "Data" / "Processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Technical_Indicators.csv"


# ==========================================
# 2. LOAD HISTORICAL DATA
# ==========================================

print("Loading stock price data...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Stock data not found: {INPUT_FILE}. Run stock_data.py first."
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Date",
    "CompanySymbol",
    "CompanyName",
    "ClosePrice",
    "Volume"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["Date"] = pd.to_datetime(df["Date"])

df["ClosePrice"] = pd.to_numeric(
    df["ClosePrice"], errors="coerce"
)

df["Volume"] = pd.to_numeric(
    df["Volume"], errors="coerce"
)

df = df.dropna(subset=["Date", "CompanySymbol", "ClosePrice"])

df = df.sort_values(
    ["CompanySymbol", "Date"]
).reset_index(drop=True)


# ==========================================
# 3. TECHNICAL INDICATOR CALCULATIONS
# ==========================================

def calculate_indicators(stock_df):

    stock_df = stock_df.copy()

    close = stock_df["ClosePrice"]

    # --------------------------------------
    # Moving Averages
    # --------------------------------------

    stock_df["SMA_20"] = close.rolling(
        window=20, min_periods=20
    ).mean()

    stock_df["SMA_50"] = close.rolling(
        window=50, min_periods=50
    ).mean()

    stock_df["EMA_12"] = close.ewm(
        span=12, adjust=False
    ).mean()

    stock_df["EMA_26"] = close.ewm(
        span=26, adjust=False
    ).mean()

    # --------------------------------------
    # RSI - Relative Strength Index
    # --------------------------------------

    stock_df["RSI_14"] = RSIIndicator(
        close=close,
        window=14
    ).rsi()

    # --------------------------------------
    # MACD
    # --------------------------------------

    macd = MACD(
        close=close,
        window_fast=12,
        window_slow=26,
        window_sign=9
    )

    stock_df["MACD"] = macd.macd()

    stock_df["MACD_Signal"] = macd.macd_signal()

    stock_df["MACD_Histogram"] = macd.macd_diff()

    # --------------------------------------
    # Bollinger Bands
    # --------------------------------------

    bb = BollingerBands(
        close=close,
        window=20,
        window_dev=2
    )

    stock_df["BB_Upper"] = bb.bollinger_hband()

    stock_df["BB_Lower"] = bb.bollinger_lband()

    stock_df["BB_Middle"] = bb.bollinger_mavg()

    # --------------------------------------
    # Daily Returns
    # --------------------------------------

    stock_df["DailyReturnPct"] = (
        close.pct_change() * 100
    )

    # --------------------------------------
    # Historical Volatility
    # --------------------------------------

    stock_df["Volatility_20"] = (
        stock_df["DailyReturnPct"]
        .rolling(window=20)
        .std() * np.sqrt(252)
    )

    # --------------------------------------
    # Trading Signals
    # --------------------------------------

    stock_df["RSI_Status"] = np.select(
        [
            stock_df["RSI_14"] < 30,
            stock_df["RSI_14"] > 70
        ],
        [
            "Oversold",
            "Overbought"
        ],
        default="Neutral"
    )

    stock_df["Trend_Status"] = np.select(
        [
            stock_df["SMA_20"] > stock_df["SMA_50"],
            stock_df["SMA_20"] < stock_df["SMA_50"]
        ],
        [
            "Bullish",
            "Bearish"
        ],
        default="Neutral"
    )

    return stock_df


# ==========================================
# 4. APPLY INDICATORS TO EACH STOCK
# ==========================================

print("Calculating technical indicators...")

results = []

for symbol, stock_df in df.groupby("CompanySymbol"):

    print(f"Processing {symbol}...")

    stock_df = stock_df.sort_values("Date")

    stock_df = calculate_indicators(stock_df)

    results.append(stock_df)


# ==========================================
# 5. COMBINE RESULTS
# ==========================================

final_df = pd.concat(
    results,
    ignore_index=True
)

final_df = final_df.sort_values(
    ["CompanySymbol", "Date"]
)


# ==========================================
# 6. EXPORT RESULTS
# ==========================================

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ==========================================
# 7. SUMMARY
# ==========================================

print("\n===================================")
print("TECHNICAL ANALYSIS COMPLETED")
print("===================================")

print("Total records:", len(final_df))

print(
    "Companies:",
    final_df["CompanySymbol"].nunique()
)

print("Indicators generated:")

print([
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
    "Volatility_20"
])

print("\nOutput saved at:")
print(OUTPUT_FILE)

print("\nTechnical analysis successful!")

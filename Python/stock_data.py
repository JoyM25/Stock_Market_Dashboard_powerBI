
import yfinance as yf
import pandas as pd
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_DIR / "Data" / "RAW"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Stock_Prices.csv"

START_DATE = "2025-01-01"

# ==========================================
# 2. STOCK LIST
# ==========================================

stocks = {
    "RELIANCE.NS": "Reliance Industries",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India"
}

# ==========================================
# 3. DOWNLOAD LATEST AVAILABLE DATA
# ==========================================

all_data = []
failed_stocks = []

for symbol, company_name in stocks.items():

    print(f"\nDownloading {company_name} ({symbol})...")

    try:
        ticker = yf.Ticker(symbol)

        df = ticker.history(
            start=START_DATE,
            interval="1d",
            auto_adjust=False,
            actions=True
        )

        if df.empty:
            print(f"No data available for {symbol}")
            failed_stocks.append(symbol)
            continue

        df = df.reset_index()

        # Standardise the date
        df["Date"] = pd.to_datetime(df["Date"])

        if df["Date"].dt.tz is not None:
            df["Date"] = df["Date"].dt.tz_localize(None)

        df["Date"] = df["Date"].dt.normalize()

        # Rename source columns
        df = df.rename(columns={
            "Open": "OpenPrice",
            "High": "HighPrice",
            "Low": "LowPrice",
            "Close": "ClosePrice",
            "Adj Close": "AdjustedClose"
        })

        # Preserve the expected schema
        required_columns = [
            "Date",
            "OpenPrice",
            "HighPrice",
            "LowPrice",
            "ClosePrice",
            "AdjustedClose",
            "Volume",
            "Dividends",
            "Stock Splits"
        ]

        for column in required_columns:
            if column not in df.columns:
                df[column] = pd.NA

        # Add company information
        df["CompanySymbol"] = symbol
        df["CompanyName"] = company_name

        # Keep only required fields
        df = df[
            required_columns + [
                "CompanySymbol",
                "CompanyName"
            ]
        ]

        # Remove invalid price records
        df = df.dropna(subset=["ClosePrice"])

        if df.empty:
            failed_stocks.append(symbol)
            continue

        all_data.append(df)

        print(f"Downloaded {len(df)} records.")
        print(f"Latest available date: {df['Date'].max().date()}")

    except Exception as error:
        print(f"Error downloading {symbol}: {error}")
        failed_stocks.append(symbol)

# ==========================================
# 4. VALIDATE AND COMBINE DATA
# ==========================================

if failed_stocks:
    print("\nDOWNLOAD INCOMPLETE")
    print("Failed stocks:", failed_stocks)
    print("Existing CSV has NOT been overwritten.")
    raise SystemExit("Fix download errors before proceeding.")

if len(all_data) != len(stocks):
    raise SystemExit("Not all five stocks were downloaded.")

final_df = pd.concat(all_data, ignore_index=True)

final_df = final_df.sort_values(
    ["CompanySymbol", "Date"]
)

final_df = final_df.drop_duplicates(
    subset=["CompanySymbol", "Date"],
    keep="last"
)

# Calculate daily percentage return
final_df["DailyReturnPct"] = (
    final_df.groupby("CompanySymbol")["ClosePrice"]
    .pct_change() * 100
)

final_df = final_df.reset_index(drop=True)

# ==========================================
# 5. SAVE DATA
# ==========================================

try:
    final_df.to_csv(OUTPUT_FILE, index=False)

except PermissionError:
    print("\nERROR: Stock_Prices.csv is locked.")
    print("Close any application using the CSV and run again.")
    raise SystemExit("CSV was not updated.")

# ==========================================
# 6. EXTRACTION SUMMARY
# ==========================================

print("\n================================")
print("DATA EXTRACTION SUCCESSFUL")
print("================================")

print("Total records:", len(final_df))
print("Companies:", final_df["CompanySymbol"].nunique())

print(
    "Date range:",
    final_df["Date"].min().date(),
    "to",
    final_df["Date"].max().date()
)

print("\nLatest available data by stock:")

for symbol, group in final_df.groupby("CompanySymbol"):
    latest = group.sort_values("Date").iloc[-1]

    print(
        symbol,
        "| Date:", latest["Date"].date(),
        "| Close:", round(latest["ClosePrice"], 2)
    )

print("\nFile saved at:", OUTPUT_FILE)
print("================================")

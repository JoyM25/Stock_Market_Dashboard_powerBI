
import yfinance as yf
import pandas as pd
from pathlib import Path
from datetime import datetime

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "Data" / "Processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Market_Indices.csv"

# NSE and BSE index symbols
INDICES = {
    "^NSEI": "NIFTY 50",
    "^BSESN": "SENSEX"
}

START_DATE = "2025-01-01"

def main():
    all_data = []

    for symbol, name in INDICES.items():
        print(f"Downloading {name}...")

        data = yf.Ticker(symbol).history(
            start=START_DATE,
            interval="1d",
            auto_adjust=False
        )

        if data.empty:
            raise RuntimeError(f"No data received for {name}")

        data = data.reset_index()

        data = data.rename(columns={
            "Date": "Date",
            "Open": "OpenPrice",
            "High": "HighPrice",
            "Low": "LowPrice",
            "Close": "ClosePrice",
            "Volume": "Volume"
        })

        data["IndexSymbol"] = symbol
        data["IndexName"] = name

        data["DailyChangePct"] = (
            data["ClosePrice"].pct_change() * 100
        )

        data["PreviousClose"] = data["ClosePrice"].shift(1)

        data["ChangePoints"] = (
            data["ClosePrice"] - data["PreviousClose"]
        )

        data["DataUpdatedAt"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        columns = [
            "Date",
            "IndexSymbol",
            "IndexName",
            "OpenPrice",
            "HighPrice",
            "LowPrice",
            "ClosePrice",
            "PreviousClose",
            "ChangePoints",
            "DailyChangePct",
            "Volume",
            "DataUpdatedAt"
        ]

        all_data.append(data[columns])

        print(
            f"{name}: Latest date = "
            f"{data['Date'].iloc[-1]}, "
            f"Close = {data['ClosePrice'].iloc[-1]}"
        )

    final_df = pd.concat(all_data, ignore_index=True)

    final_df["Date"] = pd.to_datetime(
        final_df["Date"]
    ).dt.tz_localize(None)

    final_df = final_df.sort_values(
        ["IndexName", "Date"]
    )

    final_df.to_csv(OUTPUT_FILE, index=False)

    print("\nMARKET INDICES UPDATE COMPLETED")
    print(f"Records: {len(final_df)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

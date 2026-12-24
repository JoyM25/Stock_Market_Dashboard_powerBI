
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "Data" / "RAW"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Financial_Statements.csv"

CRORE = 10_000_000

STOCKS = {
    "RELIANCE.NS": "Reliance Industries",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
}

STATEMENTS = {
    ("Quarterly", "Profit & Loss"): "quarterly_income_stmt",
    ("Quarterly", "Balance Sheet"): "quarterly_balance_sheet",
    ("Quarterly", "Cash Flow"): "quarterly_cashflow",

    ("Annual", "Profit & Loss"): "income_stmt",
    ("Annual", "Balance Sheet"): "balance_sheet",
    ("Annual", "Cash Flow"): "cashflow",
}


# ============================================================
# 2. UNIT CLASSIFICATION
# ============================================================

def classify_unit(line_item):
    """
    Identify non-monetary financial statement values.
    Other statement values are treated as INR amounts.
    """

    name = str(line_item).lower()

    non_monetary_terms = [
        "number",
        "shares",
        "percent",
        "percentage",
        "margin",
        "ratio",
        "rate",
        "days",
        "per share",
        "yield",
        "growth",
        "eps",
    ]

    if any(term in name for term in non_monetary_terms):
        return "Non-Monetary"

    return "INR"


# ============================================================
# 3. COLLECT ONE STATEMENT
# ============================================================

def collect_statement(
    ticker,
    symbol,
    company_name,
    frequency,
    statement_type,
    attribute,
    snapshot_time,
):

    records = []

    print(f"\n  Fetching {frequency} {statement_type}...")

    try:
        statement = getattr(ticker, attribute)

        if not isinstance(statement, pd.DataFrame):
            print("    Invalid response.")
            return records

        if statement.empty:
            print("    No data available.")
            return records

        print(
            f"    Found {len(statement.columns)} periods "
            f"and {len(statement.index)} line items."
        )

        for period in statement.columns:

            period_date = pd.Timestamp(period).date().isoformat()

            for line_item in statement.index:

                value = pd.to_numeric(
                    pd.Series([statement.loc[line_item, period]]),
                    errors="coerce",
                ).iloc[0]

                if pd.isna(value):
                    continue

                unit = classify_unit(line_item)

                value_in_crore = (
                    float(value) / CRORE
                    if unit == "INR"
                    else None
                )

                records.append({
                    "SnapshotDate": snapshot_time,
                    "CompanySymbol": symbol,
                    "CompanyName": company_name,
                    "StatementType": statement_type,
                    "Frequency": frequency,
                    "PeriodEnd": period_date,
                    "LineItem": str(line_item),
                    "RawValue": float(value),
                    "ValueInCrore": value_in_crore,
                    "UnitType": unit,
                    "Currency": "INR",
                })

        print(f"    Collected {len(records)} non-null values.")

    except Exception as error:
        print(f"    ERROR: {error}")

    return records


# ============================================================
# 4. COLLECT ALL COMPANIES
# ============================================================

def collect_all_statements():

    all_records = []

    snapshot_time = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    for symbol, company_name in STOCKS.items():

        print("\n" + "=" * 70)
        print(f"COMPANY: {company_name}")
        print(f"SYMBOL: {symbol}")
        print("=" * 70)

        ticker = yf.Ticker(symbol)

        for (frequency, statement_type), attribute in STATEMENTS.items():

            records = collect_statement(
                ticker=ticker,
                symbol=symbol,
                company_name=company_name,
                frequency=frequency,
                statement_type=statement_type,
                attribute=attribute,
                snapshot_time=snapshot_time,
            )

            all_records.extend(records)

    return all_records


# ============================================================
# 5. SAVE DATA
# ============================================================

def save_data(records):

    columns = [
        "SnapshotDate",
        "CompanySymbol",
        "CompanyName",
        "StatementType",
        "Frequency",
        "PeriodEnd",
        "LineItem",
        "RawValue",
        "ValueInCrore",
        "UnitType",
        "Currency",
    ]

    if not records:
        print("\nNo financial statement data collected.")
        print("Existing CSV has not been changed.")
        return

    data = pd.DataFrame(records).reindex(columns=columns)

    data = data.drop_duplicates(
        subset=[
            "CompanySymbol",
            "StatementType",
            "Frequency",
            "PeriodEnd",
            "LineItem",
        ],
        keep="last",
    )

    data = data.sort_values(
        [
            "CompanyName",
            "StatementType",
            "Frequency",
            "PeriodEnd",
            "LineItem",
        ]
    )

    try:
        data.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig",
        )

        print("\n" + "=" * 70)
        print("FINANCIAL STATEMENTS SAVED SUCCESSFULLY")
        print("=" * 70)

        print(f"Output: {OUTPUT_FILE}")
        print(f"Total records: {len(data):,}")

        print("\nRecords by company:")
        print(data.groupby("CompanyName").size().to_string())

        print("\nRecords by statement:")
        print(
            data.groupby(
                ["Frequency", "StatementType"]
            ).size().to_string()
        )

    except Exception as error:
        print(f"\nCould not save financial statements: {error}")


# ============================================================
# 6. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FINANCIAL STATEMENT COLLECTOR")
    print("Source: Yahoo Finance through yfinance")
    print("=" * 70)

    records = collect_all_statements()

    save_data(records)

    print("\nCOLLECTION FINISHED")


if __name__ == "__main__":
    main()

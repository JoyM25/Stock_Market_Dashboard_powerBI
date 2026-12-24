
from pathlib import Path

import pandas as pd
import yfinance as yf


# ============================================================
# 1. CONFIGURATION
# ============================================================

STOCKS = {
    "RELIANCE.NS": "Reliance Industries",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
}

STATEMENTS = {
    "Quarterly Profit & Loss": "quarterly_income_stmt",
    "Quarterly Balance Sheet": "quarterly_balance_sheet",
    "Quarterly Cash Flow": "quarterly_cashflow",
    "Annual Profit & Loss": "income_stmt",
    "Annual Balance Sheet": "balance_sheet",
    "Annual Cash Flow": "cashflow",
}


# ============================================================
# 2. INSPECT ONE STATEMENT
# ============================================================

def inspect_statement(ticker, statement_name, attribute):

    print("\n" + "-" * 75)
    print(statement_name)
    print("-" * 75)

    try:
        statement = getattr(ticker, attribute)

        if not isinstance(statement, pd.DataFrame):
            print("Returned data is not a DataFrame.")
            return

        if statement.empty:
            print("NO DATA AVAILABLE")
            return

        print("\nAvailable periods:")
        for period in statement.columns:
            print(f"  {pd.Timestamp(period).date()}")

        print(f"\nNumber of periods: {len(statement.columns)}")
        print(f"Number of line items: {len(statement.index)}")

        print("\nAvailable financial line items:")

        for item in statement.index:
            print(f"  {item}")

        print("\nPreview of financial data:")
        print(statement.iloc[:10, :].to_string())

    except Exception as error:
        print(f"ERROR retrieving {attribute}: {error}")


# ============================================================
# 3. CHECK ALL COMPANIES
# ============================================================

def main():

    print("=" * 75)
    print("QUARTERLY FINANCIAL STATEMENT DATA DIAGNOSTIC")
    print("Source: Yahoo Finance through yfinance")
    print("=" * 75)

    for symbol, company_name in STOCKS.items():

        print("\n\n")
        print("#" * 75)
        print(f"COMPANY: {company_name}")
        print(f"SYMBOL: {symbol}")
        print("#" * 75)

        ticker = yf.Ticker(symbol)

        for statement_name, attribute in STATEMENTS.items():
            inspect_statement(
                ticker,
                statement_name,
                attribute,
            )

    print("\n" + "=" * 75)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()

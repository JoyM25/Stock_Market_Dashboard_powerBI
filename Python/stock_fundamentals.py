
import re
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

OUTPUT_FILE = OUTPUT_DIR / "Stock_Fundamentals.csv"

CRORE = 10_000_000

FX_TICKER_SYMBOL = "INR=X"

STOCKS = {
    "RELIANCE.NS": "Reliance Industries",
    "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
}

COLUMNS = [
    "SnapshotDate", "LastUpdated",
    "CompanySymbol", "CompanyName",
    "Currency", "FinancialCurrency",

    "MarketCap_Cr", "CurrentPrice", "High52Week", "Low52Week",
    "StockPE", "BookValue", "DividendYieldPct",

    "ROCE_Pct", "ROE_Pct", "FaceValue", "DebtToEquity",
    "IndustryPE", "SalesGrowthPct", "FreeCashFlow_Cr",
    "FreeCashFlowFXRate", "ProfitGrowthPct",

    "QuarterlySales_Cr",
    "QuarterlySalesPeriodEnd",
    "QuarterlySalesFXRate",

    "QuarterlyNetProfit_Cr",
    "QuarterlyProfitPeriodEnd",
    "QuarterlyProfitFXRate",

    "QuarterlySalesVariationPct",
    "QuarterlyProfitVariationPct",

    "SalesGrowth3YearsPct", "SalesGrowth5YearsPct",
    "FreeCashFlow3Years_Cr", "FreeCashFlow5Years_Cr",
    "ProfitVariation3YearsPct", "ProfitVariation5YearsPct",

    "EV_EBITDA", "EPS",
]


# ============================================================
# 2. CURRENCY AND FX HELPERS
# ============================================================

_FX_HISTORY = None


def get_fx_history():
    """
    Download historical USD/INR exchange rates from Yahoo Finance.

    INR=X means the number of Indian rupees for one US dollar.

    The history is cached so we do not download it repeatedly.
    """

    global _FX_HISTORY

    if _FX_HISTORY is not None:
        return _FX_HISTORY

    try:
        print("  Downloading historical USD/INR exchange rates...")

        fx_ticker = yf.Ticker(FX_TICKER_SYMBOL)

        history = fx_ticker.history(
            period="10y",
            auto_adjust=False,
        )

        if history.empty or "Close" not in history.columns:
            print("  WARNING: USD/INR history unavailable.")
            _FX_HISTORY = pd.DataFrame()
            return _FX_HISTORY

        history = history[["Close"]].copy()

        index = pd.DatetimeIndex(history.index)

        if index.tz is not None:
            index = index.tz_localize(None)

        history.index = index.normalize()

        history["Close"] = pd.to_numeric(
            history["Close"],
            errors="coerce",
        )

        history = history.dropna(subset=["Close"])
        history = history.sort_index()

        _FX_HISTORY = history

        print(
            f"  FX history loaded: "
            f"{len(history)} observations."
        )

        return _FX_HISTORY

    except Exception as error:

        print(f"  WARNING: Could not download FX history: {error}")

        _FX_HISTORY = pd.DataFrame()

        return _FX_HISTORY


def get_period_fx_rate(period_end, period_type="quarter"):
    """
    Calculate the average USD/INR rate over a financial period.

    Quarterly:
        Period end minus three months, through period end.

    Annual:
        Period end minus one year, through period end.

    The average of available daily closing rates is used.
    """

    history = get_fx_history()

    if history.empty or period_end is None:
        return None

    end_date = pd.Timestamp(period_end)

    if end_date.tzinfo is not None:
        end_date = end_date.tz_localize(None)

    end_date = end_date.normalize()

    if period_type == "quarter":

        start_date = (
            end_date
            - pd.DateOffset(months=3)
            + pd.Timedelta(days=1)
        )

    elif period_type == "annual":

        start_date = (
            end_date
            - pd.DateOffset(years=1)
            + pd.Timedelta(days=1)
        )

    else:
        raise ValueError(
            "period_type must be 'quarter' or 'annual'."
        )

    period_rates = history.loc[
        (history.index >= start_date)
        & (history.index <= end_date),
        "Close",
    ].dropna()

    if period_rates.empty:
        return None

    return float(period_rates.mean())


def get_latest_fx_rate():
    """
    Return the latest available USD/INR closing rate.

    Used for undated trailing financial information,
    such as Yahoo's freeCashflow company-information field.
    """

    history = get_fx_history()

    if history.empty:
        return None

    rates = history["Close"].dropna()

    if rates.empty:
        return None

    return float(rates.iloc[-1])


def convert_financial_amount_to_inr(
    value,
    financial_currency,
    period_end=None,
    period_type="quarter",
    use_latest_rate=False,
):
    """
    Convert a financial statement amount into INR.

    Supported currencies:
        INR: no conversion required.
        USD: converted using the appropriate historical rate.

    Unsupported currencies return None rather than
    silently producing an incorrect INR amount.

    Returns:
        (converted_amount_in_inr, exchange_rate)
    """

    number = safe_number(value)

    if number is None:
        return None, None

    currency = str(financial_currency or "").strip().upper()

    if currency in ["INR", "₹"]:

        return number, 1.0

    if currency in ["USD", "US$", "$"]:

        if use_latest_rate:

            fx_rate = get_latest_fx_rate()

        else:

            fx_rate = get_period_fx_rate(
                period_end,
                period_type,
            )

        if fx_rate is None:
            return None, None

        return number * fx_rate, fx_rate

    return None, None


def to_financial_crore(
    value,
    financial_currency,
    period_end=None,
    period_type="quarter",
    use_latest_rate=False,
):
    """
    Convert a financial amount into INR crore.

    Returns:
        (amount_in_inr_crore, exchange_rate)
    """

    amount_in_inr, fx_rate = convert_financial_amount_to_inr(
        value=value,
        financial_currency=financial_currency,
        period_end=period_end,
        period_type=period_type,
        use_latest_rate=use_latest_rate,
    )

    if amount_in_inr is None:
        return None, fx_rate

    return amount_in_inr / CRORE, fx_rate


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def safe_number(value):

    try:

        if value is None:
            return None

        number = float(value)

        if pd.isna(number):
            return None

        return number

    except (TypeError, ValueError, OverflowError):

        return None


def to_percent(value):

    number = safe_number(value)

    return number * 100 if number is not None else None


def to_crore(value):

    number = safe_number(value)

    return number / CRORE if number is not None else None


def normalize_label(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower(),
    )


def get_statement(ticker, attribute):

    try:

        result = getattr(ticker, attribute)

        if isinstance(result, pd.DataFrame):
            return result

    except Exception as error:

        print(f"  Could not retrieve {attribute}: {error}")

    return pd.DataFrame()


def find_row(statement, labels):

    if statement is None or statement.empty:
        return None

    targets = [
        normalize_label(x)
        for x in labels
    ]

    # Prefer exact matches.

    for row_name in statement.index:

        if normalize_label(row_name) in targets:

            return statement.loc[row_name]

    # Then allow partial matches.

    for row_name in statement.index:

        normalized = normalize_label(row_name)

        for target in targets:

            if target and target in normalized:

                return statement.loc[row_name]

    return None


def get_dated_values(row):
    """Return valid (date, value) pairs, newest first."""

    if row is None:
        return []

    result = []

    for date, value in row.items():

        number = safe_number(value)

        if number is not None:

            result.append(
                (pd.Timestamp(date), number)
            )

    return sorted(
        result,
        key=lambda item: item[0],
        reverse=True,
    )


def get_latest_value(statement, labels):
    """Return the latest valid (date, value) pair."""

    row = find_row(statement, labels)

    values = get_dated_values(row)

    if not values:
        return None, None

    return values[0]


# ============================================================
# 4. CURRENCY-AWARE GROWTH CALCULATIONS
# ============================================================

def calculate_cagr(
    statement,
    labels,
    years,
    financial_currency,
):
    """
    Calculate CAGR using actual financial-year dates.

    Each annual financial amount is first converted into INR
    using its respective financial-year average exchange rate.

    Missing years are not silently treated as consecutive years.
    """

    values = get_dated_values(
        find_row(statement, labels)
    )

    if not values:
        return None

    latest_date, latest_raw_value = values[0]

    target_year = latest_date.year - years

    matching = [
        (date, value)
        for date, value in values
        if date.year == target_year
    ]

    if not matching:
        return None

    earlier_date, earlier_raw_value = matching[0]

    latest_value, _ = convert_financial_amount_to_inr(
        latest_raw_value,
        financial_currency,
        period_end=latest_date,
        period_type="annual",
    )

    earlier_value, _ = convert_financial_amount_to_inr(
        earlier_raw_value,
        financial_currency,
        period_end=earlier_date,
        period_type="annual",
    )

    if latest_value is None or earlier_value is None:
        return None

    if latest_value <= 0 or earlier_value <= 0:
        return None

    return (
        (latest_value / earlier_value) ** (1 / years) - 1
    ) * 100


def calculate_quarterly_yoy(
    statement,
    labels,
    financial_currency,
):
    """
    Compare each quarter with the same quarter in the
    previous year.

    Both quarters are converted into INR using their own
    reporting-period average exchange rates.
    """

    values = get_dated_values(
        find_row(statement, labels)
    )

    if len(values) < 2:
        return None

    for current_date, current_raw_value in values:

        previous_year = current_date.year - 1

        matches = [
            (date, value)
            for date, value in values
            if date.year == previous_year
            and date.month == current_date.month
            and abs(date.day - current_date.day) <= 7
        ]

        if not matches:
            continue

        previous_date, previous_raw_value = matches[0]

        current_value, _ = convert_financial_amount_to_inr(
            current_raw_value,
            financial_currency,
            period_end=current_date,
            period_type="quarter",
        )

        previous_value, _ = convert_financial_amount_to_inr(
            previous_raw_value,
            financial_currency,
            period_end=previous_date,
            period_type="quarter",
        )

        if current_value is None or previous_value is None:
            continue

        if previous_value == 0:
            continue

        return (
            (current_value / previous_value) - 1
        ) * 100

    return None


def calculate_fcf_sum(
    cashflow,
    years,
    financial_currency,
):
    """
    Sum the latest N valid annual Free Cash Flow values.

    Each annual amount is converted using its own
    financial-year average USD/INR rate.
    """

    row = find_row(
        cashflow,
        [
            "Free Cash Flow",
            "Free Cash Flow From Continuing Operations",
        ],
    )

    values = get_dated_values(row)

    if len(values) < years:
        return None

    total_inr_crore = 0.0

    for date, value in values[:years]:

        amount_in_crore, _ = to_financial_crore(
            value,
            financial_currency,
            period_end=date,
            period_type="annual",
        )

        if amount_in_crore is None:
            return None

        total_inr_crore += amount_in_crore

    return total_inr_crore


# ============================================================
# 5. ROCE CALCULATION
# ============================================================

def calculate_roce(income, balance):
    """
    ROCE = EBIT / Average Capital Employed * 100

    Capital Employed = Total Assets - Current Liabilities.

    This is an approximate calculation.

    EBIT, assets and liabilities are taken from the same
    financial statement currency. The currency therefore
    cancels out in the ratio.
    """

    ebit_values = get_dated_values(
        find_row(income, ["EBIT", "Operating Income"])
    )

    assets_values = get_dated_values(
        find_row(balance, ["Total Assets"])
    )

    liabilities_values = get_dated_values(
        find_row(
            balance,
            [
                "Current Liabilities",
                "Total Current Liabilities",
            ],
        )
    )

    if not ebit_values or not assets_values or not liabilities_values:
        return None

    ebit = ebit_values[0][1]

    assets = assets_values[0][1]

    liabilities = liabilities_values[0][1]

    capital_employed = assets - liabilities

    if len(assets_values) >= 2 and len(liabilities_values) >= 2:

        previous_capital = (
            assets_values[1][1]
            - liabilities_values[1][1]
        )

        average_capital = (
            capital_employed + previous_capital
        ) / 2

    else:

        average_capital = capital_employed

    if average_capital <= 0:
        return None

    return (ebit / average_capital) * 100


# ============================================================
# 6. FINANCIAL STATEMENT LABELS
# ============================================================

REVENUE_LABELS = [
    "Operating Revenue",
    "Total Revenue",
    "Revenue",
]

PROFIT_LABELS = [
    "Net Income",
    "Net Income Common Stockholders",
    "Net Income From Continuing Operation Net Minority Interest",
    "Net Income Continuous Operations",
]


# ============================================================
# 7. COLLECT ONE COMPANY
# ============================================================

def collect_company(symbol, company_name):

    print(
        f"\nFetching fundamentals: "
        f"{company_name} ({symbol})"
    )

    ticker = yf.Ticker(symbol)

    try:

        info = ticker.get_info()

        if not isinstance(info, dict) or not info:

            raise ValueError(
                "Yahoo Finance returned no company information."
            )

    except Exception as error:

        print(f"  FAILED: {error}")

        return None

    # --------------------------------------------------------
    # Financial statement currency
    # --------------------------------------------------------

    quote_currency = (
        info.get("currency")
        or "INR"
    )

    financial_currency = (
        info.get("financialCurrency")
        or quote_currency
    )

    quote_currency = str(quote_currency).upper()

    financial_currency = str(financial_currency).upper()

    print(f"  Share quotation currency: {quote_currency}")

    print(f"  Financial statement currency: {financial_currency}")

    if financial_currency not in ["INR", "USD"]:

        print(
            f"  WARNING: Currency {financial_currency} "
            f"is not supported for conversion."
        )

        print(
            "  Financial statement amounts will remain blank "
            "where conversion is required."
        )

    # --------------------------------------------------------
    # Retrieve statements
    # --------------------------------------------------------

    income = get_statement(
        ticker,
        "income_stmt",
    )

    quarterly_income = get_statement(
        ticker,
        "quarterly_income_stmt",
    )

    balance = get_statement(
        ticker,
        "balance_sheet",
    )

    cashflow = get_statement(
        ticker,
        "cashflow",
    )

    # --------------------------------------------------------
    # Direct Yahoo Finance fields
    # --------------------------------------------------------

    # Market capitalization is quoted in INR for these NSE
    # listings, so it does not use financialCurrency.

    market_cap = to_crore(
        info.get("marketCap")
    )

    current_price = safe_number(
        info.get("currentPrice")
        or info.get("regularMarketPrice")
    )

    high_52 = safe_number(
        info.get("fiftyTwoWeekHigh")
    )

    low_52 = safe_number(
        info.get("fiftyTwoWeekLow")
    )

    stock_pe = safe_number(
        info.get("trailingPE")
    )

    book_value = safe_number(
        info.get("bookValue")
    )

    dividend_yield = to_percent(
        info.get("dividendYield")
    )

    roe = to_percent(
        info.get("returnOnEquity")
    )

    debt_to_equity = safe_number(
        info.get("debtToEquity")
    )

    sales_growth = to_percent(
        info.get("revenueGrowth")
    )

    profit_growth = to_percent(
        info.get("earningsGrowth")
    )

    # Yahoo's freeCashflow information field is a trailing
    # financial amount without a specific period-end date.
    # Convert it using the latest available USD/INR rate.

    free_cash_flow, free_cash_flow_fx = to_financial_crore(
        info.get("freeCashflow"),
        financial_currency,
        use_latest_rate=True,
    )

    ev_ebitda = safe_number(
        info.get("enterpriseToEbitda")
    )

    eps = safe_number(
        info.get("trailingEps")
    )

    face_value = safe_number(
        info.get("faceValue")
    )

    industry_pe = safe_number(
        info.get("industryPE")
    )

    # --------------------------------------------------------
    # Quarterly financial amounts
    # --------------------------------------------------------

    # get_latest_value() returns (date, value).

    quarterly_sales_date, quarterly_sales_raw = get_latest_value(
        quarterly_income,
        REVENUE_LABELS,
    )

    quarterly_profit_date, quarterly_profit_raw = get_latest_value(
        quarterly_income,
        PROFIT_LABELS,
    )

    quarterly_sales, quarterly_sales_fx = to_financial_crore(
        quarterly_sales_raw,
        financial_currency,
        period_end=quarterly_sales_date,
        period_type="quarter",
    )

    quarterly_net_profit, quarterly_profit_fx = to_financial_crore(
        quarterly_profit_raw,
        financial_currency,
        period_end=quarterly_profit_date,
        period_type="quarter",
    )

    quarterly_sales_period = (
        quarterly_sales_date.date().isoformat()
        if quarterly_sales_date is not None
        else None
    )

    quarterly_profit_period = (
        quarterly_profit_date.date().isoformat()
        if quarterly_profit_date is not None
        else None
    )

    # --------------------------------------------------------
    # Calculated financial metrics
    # --------------------------------------------------------

    roce = calculate_roce(
        income,
        balance,
    )

    quarterly_sales_variation = calculate_quarterly_yoy(
        quarterly_income,
        REVENUE_LABELS,
        financial_currency,
    )

    quarterly_profit_variation = calculate_quarterly_yoy(
        quarterly_income,
        PROFIT_LABELS,
        financial_currency,
    )

    # Fallback for quarterly profit growth.

    if quarterly_profit_variation is None:

        quarterly_profit_variation = to_percent(
            info.get("earningsQuarterlyGrowth")
        )

    sales_3y = calculate_cagr(
        income,
        REVENUE_LABELS,
        3,
        financial_currency,
    )

    sales_5y = calculate_cagr(
        income,
        REVENUE_LABELS,
        5,
        financial_currency,
    )

    profit_3y = calculate_cagr(
        income,
        PROFIT_LABELS,
        3,
        financial_currency,
    )

    profit_5y = calculate_cagr(
        income,
        PROFIT_LABELS,
        5,
        financial_currency,
    )

    fcf_3y = calculate_fcf_sum(
        cashflow,
        3,
        financial_currency,
    )

    fcf_5y = calculate_fcf_sum(
        cashflow,
        5,
        financial_currency,
    )

    # --------------------------------------------------------
    # Build company record
    # --------------------------------------------------------

    now = datetime.now(timezone.utc)

    record = {

        "SnapshotDate": now.date().isoformat(),

        "LastUpdated": now.isoformat(
            timespec="seconds"
        ),

        "CompanySymbol": symbol,

        "CompanyName": company_name,

        "Currency": quote_currency,

        "FinancialCurrency": financial_currency,

        "MarketCap_Cr": market_cap,

        "CurrentPrice": current_price,

        "High52Week": high_52,

        "Low52Week": low_52,

        "StockPE": stock_pe,

        "BookValue": book_value,

        "DividendYieldPct": dividend_yield,

        "ROCE_Pct": roce,

        "ROE_Pct": roe,

        "FaceValue": face_value,

        "DebtToEquity": debt_to_equity,

        "IndustryPE": industry_pe,

        "SalesGrowthPct": sales_growth,

        "FreeCashFlow_Cr": free_cash_flow,

        "FreeCashFlowFXRate": free_cash_flow_fx,

        "ProfitGrowthPct": profit_growth,

        "QuarterlySales_Cr": quarterly_sales,

        "QuarterlySalesPeriodEnd": quarterly_sales_period,

        "QuarterlySalesFXRate": quarterly_sales_fx,

        "QuarterlyNetProfit_Cr": quarterly_net_profit,

        "QuarterlyProfitPeriodEnd": quarterly_profit_period,

        "QuarterlyProfitFXRate": quarterly_profit_fx,

        "QuarterlySalesVariationPct": quarterly_sales_variation,

        "QuarterlyProfitVariationPct": quarterly_profit_variation,

        "SalesGrowth3YearsPct": sales_3y,

        "SalesGrowth5YearsPct": sales_5y,

        "FreeCashFlow3Years_Cr": fcf_3y,

        "FreeCashFlow5Years_Cr": fcf_5y,

        "ProfitVariation3YearsPct": profit_3y,

        "ProfitVariation5YearsPct": profit_5y,

        "EV_EBITDA": ev_ebitda,

        "EPS": eps,
    }

    # --------------------------------------------------------
    # Data availability report
    # --------------------------------------------------------

    metadata_columns = [
        "SnapshotDate",
        "LastUpdated",
        "CompanySymbol",
        "CompanyName",
        "Currency",
        "FinancialCurrency",
        "QuarterlySalesPeriodEnd",
        "QuarterlyProfitPeriodEnd",
        "FreeCashFlowFXRate",
        "QuarterlySalesFXRate",
        "QuarterlyProfitFXRate",
    ]

    metric_columns = [
        column
        for column in COLUMNS
        if column not in metadata_columns
    ]

    available = sum(
        record[column] is not None
        for column in metric_columns
    )

    print(
        f"  Retrieved {available} of "
        f"{len(metric_columns)} financial metrics."
    )

    if quarterly_sales is not None:

        print(
            f"  Latest quarterly sales: "
            f"Rs. {quarterly_sales:,.2f} Cr "
            f"({quarterly_sales_period})"
        )

        if quarterly_sales_fx is not None:

            print(
                f"  Quarterly sales FX rate: "
                f"1 USD = Rs. {quarterly_sales_fx:.4f}"
            )

    else:

        print(
            "  Latest quarterly sales: Not available"
        )

    if quarterly_net_profit is not None:

        print(
            f"  Latest quarterly net profit: "
            f"Rs. {quarterly_net_profit:,.2f} Cr "
            f"({quarterly_profit_period})"
        )

        if quarterly_profit_fx is not None:

            print(
                f"  Quarterly profit FX rate: "
                f"1 USD = Rs. {quarterly_profit_fx:.4f}"
            )

    else:

        print(
            "  Latest quarterly net profit: Not available"
        )

    if quarterly_sales_variation is not None:

        print(
            f"  Quarterly sales YoY: "
            f"{quarterly_sales_variation:.2f}%"
        )

    if quarterly_profit_variation is not None:

        print(
            f"  Quarterly profit YoY: "
            f"{quarterly_profit_variation:.2f}%"
        )

    return record


# ============================================================
# 8. SAVE HISTORICAL SNAPSHOTS
# ============================================================

def save_data(records):

    if not records:

        print(
            "\nNo new data collected. "
            "Existing CSV was not changed."
        )

        return

    new_data = pd.DataFrame(
        records
    ).reindex(columns=COLUMNS)

    if OUTPUT_FILE.exists():

        try:

            old_data = pd.read_csv(
                OUTPUT_FILE
            )

            old_data = old_data.reindex(
                columns=COLUMNS
            )

            combined = pd.concat(
                [old_data, new_data],
                ignore_index=True,
            )

        except Exception as error:

            print(
                f"\nCould not read existing CSV: {error}"
            )

            print(
                "Existing file was not overwritten."
            )

            return

    else:

        combined = new_data

    # Keep one snapshot per company per date.

    combined = combined.drop_duplicates(
        subset=[
            "CompanySymbol",
            "SnapshotDate",
        ],
        keep="last",
    )

    combined = combined.sort_values(
        [
            "SnapshotDate",
            "CompanyName",
        ]
    )

    try:

        combined.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig",
        )

        print(
            "\nFundamentals saved successfully."
        )

        print(
            f"File: {OUTPUT_FILE}"
        )

        print(
            f"Total historical rows: {len(combined)}"
        )

    except Exception as error:

        print(
            f"\nCould not save CSV: {error}"
        )


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 65)

    print(
        "STOCK MARKET FUNDAMENTALS COLLECTOR"
    )

    print(
        "Source: Yahoo Finance through yfinance"
    )

    print(
        "Financial statement currency conversion: Enabled"
    )

    print("=" * 65)

    records = []

    for symbol, company_name in STOCKS.items():

        try:

            record = collect_company(
                symbol,
                company_name,
            )

            if record is not None:

                records.append(record)

        except Exception as error:

            print(
                f"\nUnexpected error for {symbol}: {error}"
            )

    print("\n" + "=" * 65)

    print(
        f"Successful companies: "
        f"{len(records)} / {len(STOCKS)}"
    )

    save_data(records)

    print("=" * 65)

    print(
        "COLLECTION FINISHED"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()

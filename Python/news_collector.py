
import pandas as pd
import feedparser
import requests
from pathlib import Path
from urllib.parse import quote
from datetime import datetime, timezone
import calendar
import csv
import re
import html


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_DIR / "Data" / "RAW"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Stock_News.csv"


# --------------------------------------------------
# 2. STOCKS TO TRACK
# --------------------------------------------------

STOCKS = {
    "RELIANCE.NS": {
        "company": "Reliance Industries",
        "search": "Reliance Industries stock India"
    },
    "HDFCBANK.NS": {
        "company": "HDFC Bank",
        "search": "HDFC Bank stock India"
    },
    "INFY.NS": {
        "company": "Infosys",
        "search": "Infosys stock India"
    },
    "ICICIBANK.NS": {
        "company": "ICICI Bank",
        "search": "ICICI Bank stock India"
    },
    "SBIN.NS": {
        "company": "State Bank of India",
        "search": "State Bank of India stock India"
    }
}

MARKET_NEWS = {
    "MARKET": {
        "company": "Indian Stock Market",
        "search": "Indian stock market NIFTY SENSEX"
    }
}


# --------------------------------------------------
# 3. NEWS CLASSIFICATION
# --------------------------------------------------

HIGHLIGHT_KEYWORDS = [
    "acquisition",
    "merger",
    "block deal",
    "buyback",
    "dividend",
    "record profit",
    "quarterly results",
    "earnings",
    "major investment",
    "regulatory action",
    "rbi",
    "sebi",
    "fraud",
    "investigation",
    "resignation",
    "management change",
    "layoffs",
    "expansion"
]


def clean_text(value):

    if not value:
        return ""

    value = html.unescape(str(value))

    # Remove HTML tags.
    value = re.sub(r"<[^>]*>", " ", value)

    # Replace repeated whitespace and line breaks.
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def classify_news(title):

    title_lower = title.lower()

    is_highlight = any(
        keyword in title_lower
        for keyword in HIGHLIGHT_KEYWORDS
    )

    if any(word in title_lower for word in
           ["results", "earnings", "profit", "revenue"]):

        category = "Financial Results"

    elif any(word in title_lower for word in
             ["rbi", "sebi", "regulation", "policy"]):

        category = "Regulatory"

    elif any(word in title_lower for word in
             ["acquisition", "merger", "deal", "investment"]):

        category = "Corporate Action"

    elif any(word in title_lower for word in
             ["share", "stock", "market", "nifty", "sensex"]):

        category = "Market Movement"

    else:

        category = "General Business"

    return category, is_highlight


# --------------------------------------------------
# 4. STANDARDIZE PUBLISHED DATE
# --------------------------------------------------

def parse_published_date(entry):

    try:

        # Preferred method: use Google's parsed RSS date.
        published_parsed = entry.get("published_parsed")

        if published_parsed:

            timestamp = calendar.timegm(published_parsed)

            return datetime.fromtimestamp(
                timestamp,
                tz=timezone.utc
            )

        # Fallback: parse the original published text.
        published = entry.get("published", "")

        if published:

            parsed_date = pd.to_datetime(
                published,
                utc=True,
                errors="coerce"
            )

            if pd.notna(parsed_date):
                return parsed_date.to_pydatetime()

    except Exception as error:

        print(f"Date parsing warning: {error}")

    # Keep invalid dates empty instead of inserting text.
    return None


# --------------------------------------------------
# 5. FETCH NEWS FROM GOOGLE NEWS RSS
# --------------------------------------------------

def fetch_news(ticker, company, search_query):

    print(f"Fetching news for {company}...")

    encoded_query = quote(search_query + " when:7d")

    rss_url = (
        "https://news.google.com/rss/search?q="
        + encoded_query
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    try:

        response = requests.get(
            rss_url,
            headers=headers,
            timeout=20
        )

        response.raise_for_status()

        feed = feedparser.parse(response.content)

        news_records = []

        for entry in feed.entries:

            title = clean_text(
                entry.get("title", "No title")
            )

            link = entry.get("link", "")

            if not link:
                continue

            published_date = parse_published_date(entry)

            source_data = entry.get("source", {})

            source = clean_text(
                source_data.get("title", "Unknown")
                if isinstance(source_data, dict)
                else "Unknown"
            )

            category, is_highlight = classify_news(title)

            record = {
                "Ticker": ticker,
                "Company": company,
                "NewsTitle": title,
                "NewsSource": source,
                "PublishedDate": published_date,
                "NewsURL": link,
                "Category": category,
                "IsHighlight": bool(is_highlight),
                "Sentiment": "Pending"
            }

            news_records.append(record)

        print(f"Collected {len(news_records)} articles.")

        return news_records

    except Exception as error:

        print(f"Error fetching {company}: {error}")

        return []


# --------------------------------------------------
# 6. COLLECT ALL NEWS
# --------------------------------------------------

def main():

    all_news = []

    # Company-specific news.
    for ticker, details in STOCKS.items():

        news = fetch_news(
            ticker,
            details["company"],
            details["search"]
        )

        all_news.extend(news)

    # General Indian market news.
    for ticker, details in MARKET_NEWS.items():

        news = fetch_news(
            ticker,
            details["company"],
            details["search"]
        )

        all_news.extend(news)

    if not all_news:

        print("\nNo news collected. Check your internet connection.")
        return

    # --------------------------------------------------
    # 7. CREATE AND VALIDATE DATAFRAME
    # --------------------------------------------------

    COLUMNS = [
        "Ticker",
        "Company",
        "NewsTitle",
        "NewsSource",
        "PublishedDate",
        "NewsURL",
        "Category",
        "IsHighlight",
        "Sentiment"
    ]

    news_df = pd.DataFrame(
        all_news,
        columns=COLUMNS
    )

    # Standardize all dates as UTC.
    news_df["PublishedDate"] = pd.to_datetime(
        news_df["PublishedDate"],
        utc=True,
        errors="coerce"
    )

    # Remove duplicate articles for the same ticker.
    news_df.drop_duplicates(
        subset=["Ticker", "NewsURL"],
        inplace=True
    )

    # Sort using actual datetime values.
    news_df.sort_values(
        by="PublishedDate",
        ascending=False,
        na_position="last",
        inplace=True
    )

    # Export dates in one consistent format.
    news_df["PublishedDate"] = (
        news_df["PublishedDate"]
        .dt.strftime("%Y-%m-%d %H:%M:%S")
    )

    # Replace missing dates with empty CSV fields.
    news_df["PublishedDate"] = (
        news_df["PublishedDate"].fillna("")
    )

    # --------------------------------------------------
    # 8. SAVE CSV
    # --------------------------------------------------

    try:

        news_df.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig",
            sep=",",
            quoting=csv.QUOTE_MINIMAL,
            lineterminator="\n"
        )

        print("\n----------------------------------")
        print("NEWS COLLECTION COMPLETED")
        print("----------------------------------")

        print("Total articles:", len(news_df))

        print(
            "Highlighted articles:",
            int(news_df["IsHighlight"].sum())
        )

        print("Saved file:", OUTPUT_FILE)

        print("\nNews by ticker:")

        print(news_df.groupby("Ticker").size())

        print("\nCSV column validation:")

        print("Expected columns:", len(COLUMNS))
        print("Actual columns:", len(news_df.columns))

        print("\nDate validation:")

        print(
            "Valid dates:",
            news_df["PublishedDate"].ne("").sum()
        )

        print(
            "Missing dates:",
            news_df["PublishedDate"].eq("").sum()
        )

        print("\nFirst five records:")

        print(
            news_df.head(5).to_string(index=False)
        )

    except PermissionError:

        print("\nClose Stock_News.csv if it is open in Excel.")

        print("Then run this script again.")

    except Exception as error:

        print("\nError saving news CSV:", error)


# --------------------------------------------------
# 9. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    main()

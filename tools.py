
import os
import requests
import yfinance as yf
import pandas as pd

from urllib.parse import urlparse
from bs4 import BeautifulSoup
from tavily import TavilyClient
from langchain_core.tools import tool
from dotenv import load_dotenv


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


def get_tavily_client():
    """Initialize Tavily client using the environment API key."""

    if not TAVILY_API_KEY:
        raise ValueError(
            "TAVILY_API_KEY is missing. Add it to your .env file."
        )

    return TavilyClient(api_key=TAVILY_API_KEY)


# ============================================================
# 2. GENERAL FORMATTING HELPERS
# ============================================================

def _num(value):
    """Convert a value to float, returning None for invalid values."""

    try:
        if value is None or pd.isna(value):
            return None

        result = float(value)

        if not pd.notna(result):
            return None

        return result

    except (TypeError, ValueError, OverflowError):
        return None


def fmt_num(value, digits=2):
    """Format a number with commas and decimal places."""

    return (
        "n/a"
        if value is None
        else f"{value:,.{digits}f}"
    )


def fmt_pct(value, digits=1, signed=False):
    """Format a percentage value."""

    if value is None:
        return "n/a"

    if signed:
        return f"{value:+.{digits}f}%"

    return f"{value:.{digits}f}%"


def fmt_big(value):
    """Format large financial values into K, M, B and T notation."""

    if value is None:
        return "n/a"

    for divisor, suffix in (
        (1e12, "T"),
        (1e9, "B"),
        (1e6, "M"),
        (1e3, "K"),
    ):
        if abs(value) >= divisor:
            return f"{value / divisor:,.2f}{suffix}"

    return f"{value:,.2f}"


def get_statement_value(statement, possible_names):
    """Extract the latest available value from a financial statement."""

    if not isinstance(statement, pd.DataFrame) or statement.empty:
        return None

    for name in possible_names:

        if name not in statement.index:
            continue

        values = statement.loc[name]

        if isinstance(values, pd.DataFrame):
            values = values.iloc[0]

        values = values.dropna()

        if not values.empty:
            return _num(values.iloc[0])

    return None


# ============================================================
# 3. WEB SEARCH TOOL
# ============================================================

@tool
def web_search(query: str) -> str:
    """
    Search the internet for financial information, company research,
    business developments and recent market news.

    Returns titles, URLs and relevant content snippets.
    """

    client = get_tavily_client()

    results = client.search(
        query=query,
        max_results=5
    )

    output = []

    for result in results.get("results", []):

        output.append(
            f"Title: {result.get('title', '')}\n"
            f"URL: {result.get('url', '')}\n"
            f"Content: {result.get('content', '')[:500]}"
        )

    return "\n\n---\n\n".join(output)


# ============================================================
# 4. WEB SCRAPING TOOL
# ============================================================

@tool
def web_scrape(url: str) -> str:
    """
    Extract readable text from a public financial news article
    or company website.
    """

    try:

        parsed = urlparse(url)

        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.hostname.lower() == "localhost"
        ):
            return "Invalid URL. A public HTTP or HTTPS URL is required."

        response = requests.get(
            url,
            timeout=10,
            headers={
                "User-Agent": "Mozilla/5.0"
            }
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        # Remove unnecessary HTML elements.
        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript"
        ]):
            tag.decompose()

        text = soup.get_text(
            separator="\n",
            strip=True
        )

        return text[:5000]

    except requests.RequestException as error:

        return f"Could not scrape article: {error}"

    except Exception as error:

        return f"Scraping error: {error}"


# ============================================================
# 5. COMPANY / TICKER RESOLUTION
# ============================================================


def resolve_ticker(query: str) -> str:
    """
    Resolve company names or ticker symbols.

    Examples:
        Apple -> AAPL
        AAPL -> AAPL
        Reliance Industries -> RELIANCE.NS
        RELIANCE.NS -> RELIANCE.NS
        Microsoft -> MSFT
    """

    query = query.strip()

    if not query:
        raise ValueError("Please enter a company name or ticker.")

    # Only validate directly when the input looks like
    # an uppercase ticker symbol.
    looks_like_ticker = (
        query.isupper()
        and " " not in query
    )

    if looks_like_ticker:
        try:
            ticker = yf.Ticker(query)
            history = ticker.history(period="5d")

            if not history.empty:
                return query

        except Exception:
            pass

    # Search company names and unresolved symbols.
    try:
        search_results = yf.Search(
            query,
            max_results=10
        )

        quotes = search_results.quotes or []

        equities = [
            item for item in quotes
            if item.get("quoteType") == "EQUITY"
            and item.get("symbol")
        ]

        if equities:
            return equities[0]["symbol"]

    except Exception as error:
        raise ValueError(
            f"Company search failed: {error}"
        ) from error

    raise ValueError(
        f"Could not find '{query}'. "
        "Try AAPL, MSFT or RELIANCE.NS."
    )

# ============================================================
# 6. TECHNICAL INDICATORS
# ============================================================

def calculate_rsi(prices, period=14):
    """
    Calculate Relative Strength Index (RSI).

    RSI interpretation:
        Above 70 = Traditionally overbought
        Below 30 = Traditionally oversold
        Between 30 and 70 = Neither threshold reached

    These thresholds are indicators, not trading signals.
    """

    delta = prices.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(
        window=period
    ).mean()

    avg_loss = losses.rolling(
        window=period
    ).mean()

    rs = avg_gain / avg_loss.replace(
        0,
        float("nan")
    )

    rsi = 100 - (100 / (1 + rs))

    # Handle zero-loss cases.
    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    # When both gains and losses are zero.
    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain == 0),
        50
    )

    return rsi


def calculate_technical_indicators(history):
    """Calculate moving averages and RSI."""

    history = history.copy()

    history["MA50"] = (
        history["Close"].rolling(50).mean()
    )

    history["MA200"] = (
        history["Close"].rolling(200).mean()
    )

    history["RSI"] = calculate_rsi(
        history["Close"],
        period=14
    )

    return history


# ============================================================
# 7. FUNDAMENTAL FINANCIAL DATA
# ============================================================

def fetch_fundamental_data(ticker, company=None):
    """
    Fetch financial statements and fundamental metrics.

    Data includes:
        Income statement
        Balance sheet
        Cash flow statement
        Profit margin
        Revenue growth
        Debt-to-equity
        Return on equity
        Current ratio
        Dividend yield
    """

    if company is None:
        company = yf.Ticker(ticker)

    # Retrieve available financial statements.
    try:
        income = company.financials
    except Exception:
        income = pd.DataFrame()

    try:
        balance = company.balance_sheet
    except Exception:
        balance = pd.DataFrame()

    try:
        cashflow = company.cashflow
    except Exception:
        cashflow = pd.DataFrame()

    # Income statement.
    revenue = get_statement_value(
        income,
        [
            "Total Revenue",
            "Operating Revenue"
        ]
    )

    net_income = get_statement_value(
        income,
        [
            "Net Income",
            "Net Income Common Stockholders"
        ]
    )

    operating_income = get_statement_value(
        income,
        [
            "Operating Income"
        ]
    )

    # Balance sheet.
    total_debt = get_statement_value(
        balance,
        [
            "Total Debt",
            "Long Term Debt"
        ]
    )

    total_cash = get_statement_value(
        balance,
        [
            "Cash And Cash Equivalents",
            "Cash Cash Equivalents And Short Term Investments"
        ]
    )

    total_assets = get_statement_value(
        balance,
        [
            "Total Assets"
        ]
    )

    total_liabilities = get_statement_value(
        balance,
        [
            "Total Liabilities Net Minority Interest",
            "Total Liabilities"
        ]
    )

    # Cash flow statement.
    operating_cash_flow = get_statement_value(
        cashflow,
        [
            "Operating Cash Flow",
            "Cash Flow From Continuing Operating Activities"
        ]
    )

    free_cash_flow = get_statement_value(
        cashflow,
        [
            "Free Cash Flow"
        ]
    )

    # Additional company ratios.
    try:
        info = company.info or {}
    except Exception:
        info = {}

    return {

        # Income statement.
        "revenue": revenue,
        "net_income": net_income,
        "operating_income": operating_income,

        # Balance sheet.
        "total_debt": total_debt,
        "total_cash": total_cash,
        "total_assets": total_assets,
        "total_liabilities": total_liabilities,

        # Cash flow.
        "operating_cash_flow": operating_cash_flow,
        "free_cash_flow": free_cash_flow,

        # Fundamental ratios.
        "profit_margin": _num(
            info.get("profitMargins")
        ),

        "revenue_growth": _num(
            info.get("revenueGrowth")
        ),

        "debt_to_equity": _num(
            info.get("debtToEquity")
        ),

        "return_on_equity": _num(
            info.get("returnOnEquity")
        ),

        "current_ratio": _num(
            info.get("currentRatio")
        ),

        "dividend_yield": _num(
            info.get("dividendYield")
        ),

        "book_value": _num(
            info.get("bookValue")
        ),
    }


# ============================================================
# 8. COMPLETE MARKET DATA
# ============================================================

def fetch_market_data(ticker: str) -> dict:
    """
    Fetch complete market information for a company.

    Includes:
        Company profile
        Current available market price
        Daily price change
        Market capitalization
        P/E ratio
        EPS
        52-week high and low
        One-year return
        Moving averages
        RSI
        Fundamental data
        Historical price data
    """

    company = yf.Ticker(ticker)

    # Retrieve two years of historical price data.
    history = company.history(
        period="2y"
    )

    if history.empty:
        raise ValueError(
            f"No market data found for {ticker}."
        )

    history = history.dropna(
        subset=["Close"]
    )

    if len(history) < 2:
        raise ValueError(
            f"Insufficient historical data for {ticker}."
        )

    # Calculate technical indicators.
    history = calculate_technical_indicators(
        history
    )

    latest = history.iloc[-1]

    price = _num(
        latest["Close"]
    )

    previous_price = _num(
        history["Close"].iloc[-2]
    )

    # Use approximately one year of trading data.
    year_history = history.tail(252)

    low_52w = _num(
        year_history["Low"].min()
    )

    high_52w = _num(
        year_history["High"].max()
    )

    first_year_price = _num(
        year_history["Close"].iloc[0]
    )

    # Retrieve company information.
    try:
        info = company.info or {}
    except Exception:
        info = {}

    # Retrieve market capitalization.
    market_cap = _num(
        info.get("marketCap")
    )

    if market_cap is None:

        try:
            market_cap = _num(
                company.fast_info.get("market_cap")
            )
        except Exception:
            market_cap = None

    # Retrieve fundamentals.
    fundamentals = fetch_fundamental_data(
        ticker,
        company=company
    )

    # Calculate daily percentage change.
    if previous_price not in (None, 0):

        change_pct = (
            (price / previous_price - 1) * 100
        )

    else:
        change_pct = None

    # Calculate one-year price return.
    if first_year_price not in (None, 0):

        ret_1y = (
            (price / first_year_price - 1) * 100
        )

    else:
        ret_1y = None

    return {

        # Company details.
        "ticker": ticker,

        "name": (
            info.get("shortName")
            or info.get("longName")
            or ticker
        ),

        "currency": info.get(
            "currency",
            ""
        ),

        "sector": info.get(
            "sector",
            "Unknown"
        ),

        "industry": info.get(
            "industry",
            "Unknown"
        ),

        "exchange": info.get(
            "exchange",
            "Unknown"
        ),

        "as_of": history.index[-1].strftime(
            "%d %b %Y"
        ),

        # Market information.
        "price": price,
        "change_pct": change_pct,
        "market_cap": market_cap,

        "pe": _num(
            info.get("trailingPE")
        ),

        "forward_pe": _num(
            info.get("forwardPE")
        ),

        "eps": _num(
            info.get("trailingEps")
        ),

        "beta": _num(
            info.get("beta")
        ),

        # Historical performance.
        "high_52w": high_52w,
        "low_52w": low_52w,
        "ret_1y": ret_1y,

        # Technical indicators.
        "ma50": _num(
            latest["MA50"]
        ),

        "ma200": _num(
            latest["MA200"]
        ),

        "rsi": _num(
            latest["RSI"]
        ),

        # Fundamental metrics converted to percentages.
        "profit_margin": (
            fundamentals["profit_margin"] * 100
            if fundamentals["profit_margin"] is not None
            else None
        ),

        "revenue_growth": (
            fundamentals["revenue_growth"] * 100
            if fundamentals["revenue_growth"] is not None
            else None
        ),

        "debt_to_equity": fundamentals[
            "debt_to_equity"
        ],

        # Complete financial statement information.
        "fundamentals": fundamentals,

        # Historical data for Plotly charts.
        "history": year_history,
    }


# ============================================================
# 9. FINANCIAL SUMMARY FOR AI AGENTS
# ============================================================

def market_summary_text(market: dict) -> str:
    """
    Convert structured financial data into readable text.

    This summary is passed to the financial analysis,
    critic and report generation chains.
    """

    fundamentals = market["fundamentals"]

    currency = market["currency"]

    # Convert ROE into percentage.
    roe = fundamentals["return_on_equity"]

    roe_pct = (
        roe * 100
        if roe is not None
        else None
    )

    return "\n".join([

        # Company information.
        f"Company: {market['name']} ({market['ticker']})",

        f"Sector: {market['sector']}",

        f"Industry: {market['industry']}",

        f"Exchange: {market['exchange']}",

        f"Currency: {currency}",

        f"Data as of: {market['as_of']}",

        # Market price information.
        "\nMARKET DATA",

        f"Last closing price: "
        f"{fmt_num(market['price'])} {currency}",

        f"Daily change: "
        f"{fmt_pct(market['change_pct'], 2, True)}",

        f"Market capitalization: "
        f"{fmt_big(market['market_cap'])} {currency}",

        # Valuation metrics.
        "\nVALUATION METRICS",

        f"Trailing P/E: {fmt_num(market['pe'])}",

        f"Forward P/E: {fmt_num(market['forward_pe'])}",

        f"EPS: {fmt_num(market['eps'])}",

        # Historical performance.
        "\nHISTORICAL PERFORMANCE",

        f"52-week low: "
        f"{fmt_num(market['low_52w'])} {currency}",

        f"52-week high: "
        f"{fmt_num(market['high_52w'])} {currency}",

        f"One-year return: "
        f"{fmt_pct(market['ret_1y'], 2, True)}",

        # Technical indicators.
        "\nTECHNICAL INDICATORS",

        f"50-day moving average: "
        f"{fmt_num(market['ma50'])}",

        f"200-day moving average: "
        f"{fmt_num(market['ma200'])}",

        f"RSI (14): {fmt_num(market['rsi'])}",

        # Fundamental ratios.
        "\nFUNDAMENTAL METRICS",

        f"Profit margin: "
        f"{fmt_pct(market['profit_margin'])}",

        f"Revenue growth: "
        f"{fmt_pct(market['revenue_growth'])}",

        f"Debt/Equity: "
        f"{fmt_num(market['debt_to_equity'])}",

        f"Return on equity: "
        f"{fmt_pct(roe_pct)}",

        f"Current ratio: "
        f"{fmt_num(fundamentals['current_ratio'])}",

        f"Dividend yield: "
        f"{fmt_pct(
            fundamentals['dividend_yield'] * 100
            if fundamentals['dividend_yield'] is not None
            else None
        )}",

        # Financial statements.
        "\nFINANCIAL STATEMENT DATA",

        f"Revenue: "
        f"{fmt_big(fundamentals['revenue'])} {currency}",

        f"Net income: "
        f"{fmt_big(fundamentals['net_income'])} {currency}",

        f"Operating income: "
        f"{fmt_big(fundamentals['operating_income'])} {currency}",

        f"Total debt: "
        f"{fmt_big(fundamentals['total_debt'])} {currency}",

        f"Total cash: "
        f"{fmt_big(fundamentals['total_cash'])} {currency}",

        f"Total assets: "
        f"{fmt_big(fundamentals['total_assets'])} {currency}",

        f"Total liabilities: "
        f"{fmt_big(fundamentals['total_liabilities'])} {currency}",

        f"Operating cash flow: "
        f"{fmt_big(fundamentals['operating_cash_flow'])} {currency}",

        f"Free cash flow: "
        f"{fmt_big(fundamentals['free_cash_flow'])} {currency}",

        "\nNote: Missing metrics are marked as n/a. "
        "Values depend on financial data availability."
    ])


# ============================================================
# 10. FINANCIAL NEWS RETRIEVAL
# ============================================================

def fetch_news(
    query: str,
    days: int = 14,
    max_results: int = 6
) -> list:
    """
    Retrieve recent financial news using Tavily.

    Returns:
        title
        url
        date
        snippet
    """

    client = get_tavily_client()

    try:

        response = client.search(
            query=query,
            topic="news",
            days=days,
            max_results=max_results
        )

    except Exception:

        # Fallback to a normal web search.
        response = client.search(
            query=query,
            max_results=max_results
        )

    news = []

    for item in response.get("results", []):

        news.append({

            "title": item.get(
                "title",
                ""
            ),

            "url": item.get(
                "url",
                ""
            ),

            "date": (
                item.get("published_date") or ""
            )[:16],

            "snippet": (
                item.get("content") or ""
            )[:500],

        })

    return news


# ============================================================
# 11. QUICK COMPANY VALIDATION
# ============================================================

def validate_company(query: str) -> dict:
    """
    Resolve a company and return its basic identity.

    Useful for validating a company before starting
    the full research pipeline.
    """

    ticker = resolve_ticker(query)

    try:

        company = yf.Ticker(ticker)

        info = company.info or {}

        return {

            "valid": True,

            "ticker": ticker,

            "name": (
                info.get("shortName")
                or info.get("longName")
                or ticker
            ),

            "sector": info.get(
                "sector",
                "Unknown"
            ),

            "industry": info.get(
                "industry",
                "Unknown"
            ),

            "currency": info.get(
                "currency",
                ""
            ),

        }

    except Exception as error:

        return {

            "valid": False,

            "ticker": ticker,

            "error": str(error)

        }

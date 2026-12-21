
import re
import time

from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from agents import (
    research_chain,
    combined_analysis_chain,
    sentiment_chain,
    financial_report_chain,
    critic_chain,
)

from tools import (
    web_search,
    resolve_ticker,
    fetch_market_data,
    market_summary_text,
    fetch_news,
    web_scrape,
)


# ============================================================
# CONFIGURATION
# ============================================================

NEWS_DAYS = 14
MAX_NEWS_RESULTS = 4

AGENT_RECURSION_LIMIT = 15

# Rate-limit handling
MAX_TRANSIENT_RETRIES = 1
MAX_RETRY_WAIT_SECONDS = 20

# Context limits
MAX_RESEARCH_CHARS = 1800
MAX_NEWS_CHARS = 900
MAX_MARKET_CHARS = 1800
MAX_DOCUMENT_CHARS = 5000
MAX_DOCUMENT_TOP_K = 5


# ============================================================
# LANGGRAPH STATE
# ============================================================

class ResearchState(TypedDict, total=False):

    # User query and company information
    query: str
    ticker: str
    name: str
    company_id: int

    # Market data
    market: dict
    market_text: str

    # News
    headlines: list
    news_text: str
    sentiment_score: float
    article: str
    news_error: str
    sentiment_error: str

    # Company document RAG
    document_context: str
    document_sources: list
    document_error: str

    # AI analysis
    research: str
    market_analysis: str
    fundamental_analysis: str
    risk_analysis: str
    combined_analysis: str

    # Final output
    report: str
    feedback: str

    # Execution information
    timings: dict
    total_time: float


# ============================================================
# GENERAL HELPERS
# ============================================================

def to_text(value):
    """Convert different tool/model response formats into text."""

    if value is None:
        return ""

    if isinstance(value, str):
        return value

    if isinstance(value, list):
        return "\n".join(
            to_text(item)
            for item in value
        )

    if isinstance(value, dict):

        if "text" in value:
            return str(value["text"])

        if "content" in value:
            return to_text(value["content"])

        return str(value)

    if hasattr(value, "content"):
        return to_text(value.content)

    return str(value)


def compact_text(value, max_chars=1000):
    """Limit context length before sending information to an LLM."""

    text = to_text(value).strip()

    if len(text) <= max_chars:
        return text

    shortened = text[:max_chars]

    if " " in shortened:
        shortened = shortened.rsplit(" ", 1)[0]

    return shortened + "\n[Truncated for context efficiency.]"


# ============================================================
# RATE LIMIT HANDLING
# ============================================================

def is_rate_limit_error(error):

    message = str(error).lower()

    return any(token in message for token in (
        "429",
        "rate_limit",
        "rate limit",
        "tokens per minute",
        "tpm",
        "otpm",
        "tpd",
        "tokens per day",
    ))


def is_quota_exhausted(error):

    message = str(error).lower()

    return any(token in message for token in (
        "tokens per day",
        "tpd",
        "output tokens per minute",
        "otpm",
        "expected output tokens exceed",
    ))


def invoke_llm(
    function,
    *args,
    operation="LLM operation",
    **kwargs
):
    """
    Invoke an LLM chain.

    Retry at most once for a short transient rate limit.
    Do not retry exhausted daily quotas.
    """

    try:

        return function(*args, **kwargs)

    except Exception as error:

        if not is_rate_limit_error(error):
            raise

        if is_quota_exhausted(error):

            raise RuntimeError(
                f"{operation} stopped: model quota/output limit "
                "is exhausted. Check Groq model limits or lower "
                "the requested output."
            ) from error

        match = re.search(
            r"try again in\s+([\d.]+)\s*s",
            str(error),
            re.IGNORECASE,
        )

        if not match:
            raise

        wait_seconds = float(match.group(1)) + 1

        if wait_seconds > MAX_RETRY_WAIT_SECONDS:

            raise RuntimeError(
                f"{operation} stopped: Groq requested a "
                f"{wait_seconds:.1f}s wait, which exceeds "
                "the pipeline retry threshold."
            ) from error

        print(
            f"[RATE LIMIT] {operation}: waiting "
            f"{wait_seconds:.1f}s before one retry."
        )

        time.sleep(wait_seconds)

        try:

            return function(*args, **kwargs)

        except Exception as retry_error:

            if is_rate_limit_error(retry_error):

                raise RuntimeError(
                    f"{operation} is still rate-limited after "
                    "one retry. Check model quota."
                ) from retry_error

            raise


# ============================================================
# NEWS SENTIMENT HELPERS
# ============================================================

def parse_sentiment(raw, count):
    """Parse numbered sentiment labels returned by the LLM."""

    labels = ["neutral"] * count

    for number, label in re.findall(
        r"(\d+)\s*[:.\-]\s*(positive|neutral|negative)",
        to_text(raw).lower(),
    ):

        index = int(number) - 1

        if 0 <= index < count:
            labels[index] = label

    return labels


def sentiment_score(labels):

    if not labels:
        return 0.0

    return (
        labels.count("positive")
        - labels.count("negative")
    ) / len(labels)


def format_news(headlines):

    if not headlines:
        return "No recent financial news was found."

    parts = []

    for index, item in enumerate(headlines, 1):

        parts.append(
            f"{index}. "
            f"[{item.get('sentiment', 'neutral').upper()}] "
            f"{item.get('title', '')}\n"
            f"Date: {item.get('date', 'Unknown')}\n"
            f"Summary: {item.get('snippet', '')}\n"
            f"URL: {item.get('url', '')}"
        )

    return "\n\n".join(parts)


def classify_headlines(headlines, company):
    """
    Classify news headlines.

    If sentiment classification fails, continue with neutral labels.
    """

    if not headlines:
        return [], None

    numbered = "\n".join(
        f"{i + 1}. {item.get('title', '')}"
        for i, item in enumerate(headlines)
    )

    try:

        response = invoke_llm(
            sentiment_chain.invoke,
            {
                "company": company,
                "headlines": numbered,
            },
            operation="News sentiment",
        )

        return (
            parse_sentiment(response, len(headlines)),
            None,
        )

    except Exception as error:

        return (
            ["neutral"] * len(headlines),
            str(error),
        )


# ============================================================
# MARKET DATA
# ============================================================

def get_market(query):
    """Resolve company ticker and retrieve market information."""

    ticker = resolve_ticker(query)

    market = fetch_market_data(ticker)

    return ticker, market


# ============================================================
# ARTICLE EXTRACTION
# ============================================================

def read_article(headlines):
    """
    Scrape the first available news article.

    This does not invoke another LLM agent.
    """

    for item in headlines[:1]:

        url = item.get("url")

        if not url:
            continue

        try:

            content = web_scrape.invoke({
                "url": url
            })

            content = to_text(content)

            if content and not content.lower().startswith((
                "could not scrape",
                "invalid url",
                "scraping error",
            )):

                return compact_text(
                    content,
                    1600,
                )

        except Exception as error:

            return (
                f"Article extraction unavailable: {error}"
            )

    return ""


# ============================================================
# COMPANY DATABASE LOOKUP
# ============================================================

def get_company_id(ticker):
    """
    Find an existing company using its ticker.

    This function does not create a new company.
    Company records are created when research is saved.
    """

    from database.connection import get_db_session
    from database.models import Company

    from sqlalchemy import select

    with get_db_session() as session:

        company = session.scalar(
            select(Company).where(
                Company.ticker == ticker
            )
        )

        if company is None:
            return None

        return company.id


# ============================================================
# COMPANY-SPECIFIC DOCUMENT RETRIEVAL
# ============================================================

def retrieve_company_documents(ticker, question):
    """
    Retrieve relevant PDF chunks associated with a company.

    Retrieval is filtered using company_id, so documents belonging
    to other companies are not mixed into this research.

    Returns:
        company_id
        retrieved chunks
        formatted document context
    """

    try:

        company_id = get_company_id(ticker)

    except Exception as error:

        print(
            f"[DOCUMENT DATABASE WARNING] "
            f"Could not find company: {error}"
        )

        return None, [], ""

    if company_id is None:

        print(
            f"[DOCUMENT RAG] No company record found for {ticker}."
        )

        return None, [], ""

    from rag.retriever import retrieve_relevant_chunks

    chunks = retrieve_relevant_chunks(
        question=question,
        company_id=company_id,
        top_k=MAX_DOCUMENT_TOP_K,
    )

    if not chunks:

        print(
            f"[DOCUMENT RAG] No relevant documents found for {ticker}."
        )

        return company_id, [], ""

    context_parts = []

    for chunk in chunks:

        context_parts.append(
            f"Source file: {chunk.get('filename', 'Unknown')}\n"
            f"Page: {chunk.get('page_number') or 'Unknown'}\n"
            f"Content:\n{chunk['content']}"
        )

    document_context = "\n\n---\n\n".join(
        context_parts
    )

    document_context = compact_text(
        document_context,
        MAX_DOCUMENT_CHARS,
    )

    print(
        f"[DOCUMENT RAG] Retrieved {len(chunks)} passages "
        f"for {ticker}."
    )

    return (
        company_id,
        chunks,
        document_context,
    )


# ============================================================
# LANGGRAPH WORKFLOW
# ============================================================

def build_research_workflow(
    on_step=None,
    timings=None,
):

    timings = timings if timings is not None else {}

    active = set()
    started = {}

    # --------------------------------------------------------
    # PROGRESS CALLBACKS
    # --------------------------------------------------------

    def begin(step):

        active.add(step)

        started[step] = time.perf_counter()

        if on_step:
            on_step(step, "running")

    def finish(step):

        if step not in active:
            return

        elapsed = (
            time.perf_counter()
            - started[step]
        )

        timings[step] = elapsed

        active.discard(step)

        if on_step:
            on_step(step, "done", elapsed)

    def fail(step):

        if step not in active:
            return

        elapsed = (
            time.perf_counter()
            - started[step]
        )

        timings[step] = elapsed

        active.discard(step)

        if on_step:
            on_step(step, "error", elapsed)

    # ========================================================
    # NODE 1: DATA COLLECTION
    # ========================================================

    def data_collection_node(state):

        begin("market")
        begin("news")

        query = state["query"]

        with ThreadPoolExecutor(max_workers=2) as pool:

            market_future = pool.submit(
                get_market,
                query,
            )

            news_future = pool.submit(
                fetch_news,
                f"{query} stock financial news",
                NEWS_DAYS,
                MAX_NEWS_RESULTS,
            )

            # Retrieve market data.
            try:

                ticker, market = market_future.result()

                finish("market")

            except Exception:

                fail("market")
                raise

            # Retrieve news independently.
            try:

                headlines = news_future.result() or []

                news_error = ""

            except Exception as error:

                headlines = []

                news_error = str(error)

        # Classify headlines.
        labels, sentiment_error = classify_headlines(
            headlines,
            market.get("name", ticker),
        )

        for item, label in zip(headlines, labels):

            item["sentiment"] = label

        # Read the top article.
        article = read_article(headlines)

        # Format collected information.
        news_text = format_news(headlines)

        market_text = market_summary_text(market)

        finish("news")

        return {
            "ticker": ticker,
            "name": market.get("name", ticker),
            "market": market,
            "market_text": market_text,
            "headlines": headlines,
            "news_text": news_text,
            "sentiment_score": sentiment_score(labels),
            "article": article,
            "news_error": news_error,
            "sentiment_error": sentiment_error or "",
        }

    # ========================================================
    # NODE 2: COMPANY RESEARCH + DOCUMENT RAG
    # ========================================================

    def research_node(state):

        # Preserve existing Streamlit progress key.
        begin("writer")

        search_query = (
            f"{state['name']} {state['ticker']} "
            "company business model products competitors "
            "recent developments financial results "
            "official announcements"
        )

        # ----------------------------------------------------
        # WEB RESEARCH
        # ----------------------------------------------------

        search_raw = web_search.invoke({
            "query": search_query
        })

        research_raw = to_text(search_raw)

        # ----------------------------------------------------
        # COMPANY-SPECIFIC PDF RETRIEVAL
        # ----------------------------------------------------

        document_error = ""

        try:

            company_id, document_sources, document_context = (
                retrieve_company_documents(
                    ticker=state["ticker"],
                    question=(
                        f"Financial performance, revenue, "
                        f"profitability, business model, risks, "
                        f"growth and recent developments of "
                        f"{state['name']}"
                    ),
                )
            )

        except Exception as error:

            company_id = None
            document_sources = []
            document_context = ""

            document_error = str(error)

            print(
                f"[DOCUMENT RETRIEVAL WARNING] {error}"
            )

        if not document_context:

            document_context = (
                "No relevant uploaded company documents "
                "were retrieved for this research."
            )

        # ----------------------------------------------------
        # RESEARCH AGENT
        # ----------------------------------------------------

        research_summary = invoke_llm(
            research_chain.invoke,
            {
                "company": state["name"],
                "ticker": state["ticker"],

                "research": compact_text(
                    research_raw,
                    MAX_RESEARCH_CHARS,
                ),

                "news": compact_text(
                    state.get("news_text", ""),
                    MAX_NEWS_CHARS,
                ),

                "document_context": compact_text(
                    document_context,
                    MAX_DOCUMENT_CHARS,
                ),
            },
            operation="Company research summary",
        )

        research = compact_text(
            research_summary,
            MAX_RESEARCH_CHARS,
        )

        return {
            "research": research,

            "company_id": company_id,

            "document_sources": document_sources,

            "document_context": document_context,

            "document_error": document_error,
        }

    # ========================================================
    # NODE 3: COMBINED FINANCIAL ANALYSIS
    # ========================================================

    def combined_analysis_node(state):

        document_context = state.get(
            "document_context",
            "",
        )

        if not document_context:

            document_context = (
                "No relevant uploaded company documents "
                "were retrieved."
            )

        combined = invoke_llm(
            combined_analysis_chain.invoke,
            {
                "company": state["name"],

                "ticker": state["ticker"],

                "market_data": compact_text(
                    state["market_text"],
                    MAX_MARKET_CHARS,
                ),

                "research": compact_text(
                    state.get("research", ""),
                    MAX_RESEARCH_CHARS,
                ),

                "news": compact_text(
                    state.get("news_text", ""),
                    MAX_NEWS_CHARS,
                ),

                "document_context": compact_text(
                    document_context,
                    MAX_DOCUMENT_CHARS,
                ),
            },
            operation="Combined financial analysis",
        )

        combined = compact_text(
            combined,
            5000,
        )

        text = to_text(combined)

        # ----------------------------------------------------
        # EXTRACT INDIVIDUAL ANALYSIS SECTIONS
        # ----------------------------------------------------

        def section(start, stops):

            lower = text.lower()

            position = lower.find(
                start.lower()
            )

            if position < 0:
                return text

            end_positions = [
                lower.find(
                    stop.lower(),
                    position + len(start),
                )
                for stop in stops
            ]

            end_positions = [
                position
                for position in end_positions
                if position >= 0
            ]

            end = (
                min(end_positions)
                if end_positions
                else len(text)
            )

            return text[position:end].strip()

        market_analysis = section(
            "## Market Analysis",
            [
                "## Fundamental Analysis",
                "## Risk Assessment",
            ],
        )

        fundamental_analysis = section(
            "## Fundamental Analysis",
            [
                "## Risk Assessment",
                "## Strengths and Weaknesses",
            ],
        )

        risk_analysis = section(
            "## Risk Assessment",
            [
                "## Strengths and Weaknesses",
                "## Data Limitations",
            ],
        )

        return {
            "combined_analysis": text,

            "market_analysis": market_analysis,

            "fundamental_analysis": fundamental_analysis,

            "risk_analysis": risk_analysis,
        }

    # ========================================================
    # NODE 4: FINANCIAL REPORT GENERATION
    # ========================================================

    def report_node(state):

        document_context = state.get(
            "document_context",
            "",
        )

        if not document_context:

            document_context = (
                "No relevant uploaded company documents "
                "were retrieved for this report."
            )

        report = invoke_llm(
            financial_report_chain.invoke,
            {
                "company": state["name"],

                "ticker": state["ticker"],

                "market_data": compact_text(
                    state["market_text"],
                    1500,
                ),

                "research": compact_text(
                    state.get("research", ""),
                    1400,
                ),

                "combined_analysis": compact_text(
                    state.get("combined_analysis", ""),
                    3500,
                ),

                "news": compact_text(
                    state.get("news_text", ""),
                    700,
                ),

                "article": compact_text(
                    state.get("article", ""),
                    700,
                ),

                "document_context": compact_text(
                    document_context,
                    MAX_DOCUMENT_CHARS,
                ),
            },
            operation="Financial report generation",
        )

        report = to_text(report).strip()

        if not report:

            raise RuntimeError(
                "The report generator returned an empty report."
            )

        finish("writer")

        return {
            "report": report
        }

    # ========================================================
    # NODE 5: CRITIC / FACT CHECKER
    # ========================================================

    def critic_node(state):

        begin("critic")

        document_context = state.get(
            "document_context",
            "",
        )

        if not document_context:

            document_context = (
                "No relevant uploaded company documents "
                "were retrieved."
            )

        feedback = invoke_llm(
            critic_chain.invoke,
            {
                "report": compact_text(
                    state["report"],
                    2200,
                ),

                "market_data": compact_text(
                    state["market_text"],
                    1200,
                ),

                "document_context": compact_text(
                    document_context,
                    MAX_DOCUMENT_CHARS,
                ),
            },
            operation="Report fact-check",
        )

        feedback = to_text(feedback)

        finish("critic")

        return {
            "feedback": feedback
        }

    # ========================================================
    # BUILD LANGGRAPH
    # ========================================================

    graph = StateGraph(ResearchState)

    graph.add_node(
        "data_collection",
        data_collection_node,
    )

    graph.add_node(
        "research",
        research_node,
    )

    graph.add_node(
        "combined_analysis",
        combined_analysis_node,
    )

    graph.add_node(
        "report_generation",
        report_node,
    )

    graph.add_node(
        "critic_review",
        critic_node,
    )

    graph.add_edge(
        START,
        "data_collection",
    )

    graph.add_edge(
        "data_collection",
        "research",
    )

    graph.add_edge(
        "research",
        "combined_analysis",
    )

    graph.add_edge(
        "combined_analysis",
        "report_generation",
    )

    graph.add_edge(
        "report_generation",
        "critic_review",
    )

    graph.add_edge(
        "critic_review",
        END,
    )

    return graph.compile(), active, fail


# ============================================================
# PUBLIC PIPELINE FUNCTION
# ============================================================

def run_research_pipeline(
    query: str,
    on_step=None,
) -> dict:

    query = (query or "").strip()

    if not query:

        raise ValueError(
            "Please enter a company name or ticker."
        )

    timings = {}

    graph, active, fail = build_research_workflow(
        on_step=on_step,
        timings=timings,
    )

    start_time = time.perf_counter()

    try:

        result = graph.invoke(
            {"query": query},
            config={
                "recursion_limit": AGENT_RECURSION_LIMIT
            },
        )

        result["query"] = query

        result["timings"] = timings

        result["total_time"] = (
            time.perf_counter()
            - start_time
        )

        # ----------------------------------------------------
        # DATABASE PERSISTENCE
        # ----------------------------------------------------

        try:

            from database.connection import DATABASE_URL

            from database.repository import (
                save_research_result
            )

            if DATABASE_URL:

                run_id = save_research_result(result)

                result["database"] = {
                    "saved": True,
                    "run_id": run_id,
                }

                print(
                    f"[DATABASE] Research saved. "
                    f"Run ID: {run_id}"
                )

            else:

                result["database"] = {
                    "saved": False,
                    "message": (
                        "DATABASE_URL is not configured."
                    ),
                }

        except Exception as db_error:

            result["database"] = {
                "saved": False,
                "error": str(db_error),
            }

            print(
                f"[DATABASE WARNING] "
                f"Could not save research: {db_error}"
            )

        # ----------------------------------------------------
        # DOCUMENT RETRIEVAL SUMMARY
        # ----------------------------------------------------

        result["document_summary"] = {
            "company_id": result.get("company_id"),
            "retrieved_chunks": len(
                result.get("document_sources", [])
            ),
            "document_error": result.get("document_error", ""),
        }

        return result

    except Exception:

        for step in list(active):
            fail(step)

        raise


# ============================================================
# DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        "FINSIGHT AI - FINANCIAL RESEARCH PLATFORM"
    )

    print("=" * 60)

    company_query = input(
        "Enter a company name or ticker: "
    ).strip()

    def show_progress(
        step,
        status,
        seconds=None,
    ):

        suffix = (
            f" ({seconds:.1f}s)"
            if seconds is not None
            else ""
        )

        print(
            f"[{status.upper()}] {step}{suffix}"
        )

    result = run_research_pipeline(
        company_query,
        on_step=show_progress,
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    for key, heading in (

        ("market_text", "MARKET DATA"),

        ("research", "COMPANY RESEARCH"),

        ("document_context", "RETRIEVED COMPANY DOCUMENTS"),

        ("combined_analysis", "COMBINED FINANCIAL ANALYSIS"),

        ("report", "FINAL RESEARCH REPORT"),

        ("feedback", "CRITIC REVIEW"),

        ("document_summary", "DOCUMENT RETRIEVAL STATUS"),

        ("database", "DATABASE STATUS"),

    ):

        print(
            f"\n{'=' * 60}\n{heading}\n{'=' * 60}"
        )

        print(
            result.get(key, "Not available")
        )

    # --------------------------------------------------------
    # EXECUTION TIMINGS
    # --------------------------------------------------------

    print("\nEXECUTION TIMINGS")

    for step, seconds in result.get(
        "timings",
        {},
    ).items():

        print(
            f"{step}: {seconds:.2f}s"
        )

    print(
        f"Total: {result.get('total_time', 0):.2f}s"
    )

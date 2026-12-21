
import math

from datetime import date, datetime

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from database.connection import SessionLocal

from database.models import (
    Company,
    ResearchRun,
    NewsArticle,
    AgentExecution,
)


# ============================================================
# 1. JSON CONVERSION
# ============================================================

def json_safe(value):
    """
    Convert Python, NumPy and Pandas-compatible values
    into JSON serializable values.
    """

    if value is None:
        return None

    if isinstance(value, (str, int, bool)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            json_safe(item)
            for item in value
        ]

    # Handle NumPy scalar types.
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (ValueError, TypeError):
            pass

    return str(value)


# ============================================================
# 2. CREATE OR UPDATE COMPANY
# ============================================================

def get_or_create_company(session, market):
    """
    Find an existing company or insert a new company.
    """

    ticker = market["ticker"]

    company = session.scalar(
        select(Company).where(
            Company.ticker == ticker
        )
    )

    if company is None:

        company = Company(
            ticker=ticker,
            name=market["name"],
            exchange=market.get("exchange"),
            currency=market.get("currency"),
            sector=market.get("sector"),
            industry=market.get("industry"),
        )

        session.add(company)

    else:

        # Refresh available company information.
        company.name = market["name"]
        company.exchange = market.get("exchange")
        company.currency = market.get("currency")
        company.sector = market.get("sector")
        company.industry = market.get("industry")

    session.flush()

    return company


# ============================================================
# 3. GET REGISTERED COMPANIES
# ============================================================

def get_companies():
    """
    Retrieve registered companies for the application UI.

    Used by the document upload section to associate
    uploaded financial PDFs with a company.

    Returns:
        [
            {
                "id": 1,
                "ticker": "AAPL",
                "name": "Apple Inc."
            }
        ]
    """

    if SessionLocal is None:

        raise RuntimeError(
            "Database is not configured. Check DATABASE_URL."
        )

    with SessionLocal() as session:

        companies = session.scalars(
            select(Company).order_by(
                Company.name.asc()
            )
        ).all()

        return [
            {
                "id": company.id,
                "ticker": company.ticker,
                "name": company.name,
            }
            for company in companies
        ]


# ============================================================
# 4. SAVE RESEARCH RESULT
# ============================================================

def save_research_result(result: dict) -> int:
    """
    Save a complete FinSight AI research result.

    Saves:
        Company information
        Market snapshot
        Financial research
        Market analysis
        Fundamental analysis
        Risk analysis
        Generated report
        Critic feedback
        News articles
        Agent execution outputs
        Document retrieval information

    Returns:
        Database research_run ID.
    """

    if SessionLocal is None:

        raise RuntimeError(
            "Database is not configured. Check DATABASE_URL."
        )

    market = result.get("market")

    if not market:

        raise ValueError(
            "Market data is missing from the research result."
        )

    # Exclude historical Pandas DataFrame from JSON storage.
    market_snapshot = {
        key: value
        for key, value in market.items()
        if key != "history"
    }

    market_snapshot = json_safe(
        market_snapshot
    )

    with SessionLocal.begin() as session:

        # ----------------------------------------------------
        # SAVE COMPANY
        # ----------------------------------------------------

        company = get_or_create_company(
            session,
            market
        )

        # ----------------------------------------------------
        # SAVE RESEARCH RUN
        # ----------------------------------------------------

        research_run = ResearchRun(

            company_id=company.id,

            query=result.get(
                "query",
                market["ticker"]
            ),

            status="completed",

            data_as_of=market.get("as_of"),

            market_snapshot=market_snapshot,

            sentiment_score=result.get(
                "sentiment_score"
            ),

            research_text=result.get(
                "research"
            ),

            market_analysis=result.get(
                "market_analysis"
            ),

            fundamental_analysis=result.get(
                "fundamental_analysis"
            ),

            risk_analysis=result.get(
                "risk_analysis"
            ),

            report_text=result.get(
                "report"
            ),

            critic_feedback=result.get(
                "feedback"
            ),

            duration_seconds=result.get(
                "total_time"
            ),
        )

        session.add(research_run)

        session.flush()

        run_id = research_run.id

        # ----------------------------------------------------
        # SAVE NEWS ARTICLES
        # ----------------------------------------------------

        headlines = result.get(
            "headlines",
            []
        )

        for headline in headlines:

            article = NewsArticle(

                run_id=run_id,

                title=headline.get(
                    "title",
                    "Untitled"
                )[:500],

                url=headline.get(
                    "url",
                    ""
                ),

                published_date=headline.get(
                    "date"
                ),

                snippet=headline.get(
                    "snippet"
                ),

                sentiment=headline.get(
                    "sentiment",
                    "neutral"
                ),
            )

            session.add(article)

        # ----------------------------------------------------
        # PREPARE DOCUMENT RETRIEVAL OUTPUT
        # ----------------------------------------------------

        document_sources = result.get(
            "document_sources",
            []
        )

        document_context = result.get(
            "document_context",
            ""
        )

        document_error = result.get(
            "document_error",
            ""
        )

        document_summary = result.get(
            "document_summary",
            {}
        )

        # ----------------------------------------------------
        # SAVE AGENT OUTPUTS
        # ----------------------------------------------------

        agent_outputs = {

            "Financial Research Agent": result.get(
                "research"
            ),

            "Market Analysis Agent": result.get(
                "market_analysis"
            ),

            "Fundamental Analysis Agent": result.get(
                "fundamental_analysis"
            ),

            "News Sentiment Analysis": result.get(
                "news_text"
            ),

            "Risk Assessment Agent": result.get(
                "risk_analysis"
            ),

            "Financial Report Generator": result.get(
                "report"
            ),

            "Critic Agent": result.get(
                "feedback"
            ),

            "Document RAG Retrieval": (
                document_context
                if document_context
                else "No relevant company documents retrieved."
            ),

            "Document Retrieval Status": json_safe({
                "company_id": result.get("company_id"),
                "retrieved_chunks": len(document_sources),
                "document_error": document_error,
                "summary": document_summary,
            }),

        }

        for agent_name, output in agent_outputs.items():

            if output is None or output == "":
                continue

            execution = AgentExecution(

                run_id=run_id,

                agent_name=agent_name,

                status="completed",

                output_text=(
                    output
                    if isinstance(output, str)
                    else str(output)
                ),

            )

            session.add(execution)

    return run_id


# ============================================================
# 5. GET RECENT RESEARCH
# ============================================================

def get_recent_research(limit=10):
    """
    Retrieve recent financial research sessions.

    Returns a list of dictionaries.
    """

    if SessionLocal is None:

        raise RuntimeError(
            "Database is not configured."
        )

    with SessionLocal() as session:

        query = (
            select(ResearchRun, Company)
            .join(
                Company,
                ResearchRun.company_id == Company.id
            )
            .order_by(
                ResearchRun.created_at.desc()
            )
            .limit(limit)
        )

        rows = session.execute(
            query
        ).all()

        results = []

        for research, company in rows:

            results.append({

                "id": research.id,

                "ticker": company.ticker,

                "company_name": company.name,

                "status": research.status,

                "sentiment_score": research.sentiment_score,

                "created_at": (
                    research.created_at.isoformat()
                    if research.created_at
                    else None
                ),

                "duration_seconds": research.duration_seconds,

            })

        return results


# ============================================================
# 6. GET RESEARCH BY ID
# ============================================================

def get_research_by_id(run_id: int):
    """
    Retrieve a complete research report using its ID.

    Includes:
        Company details
        Market snapshot
        Financial analyses
        Report
        Critic feedback
        News articles
        Agent outputs
    """

    if SessionLocal is None:

        raise RuntimeError(
            "Database is not configured."
        )

    with SessionLocal() as session:

        query = (
            select(ResearchRun)
            .options(
                joinedload(ResearchRun.company),
                joinedload(ResearchRun.news_articles),
                joinedload(ResearchRun.agent_executions),
            )
            .where(
                ResearchRun.id == run_id
            )
        )

        research = session.scalars(
            query
        ).unique().one_or_none()

        if research is None:
            return None

        company = research.company

        if company is None:
            company_data = None

        else:

            company_data = {

                "ticker": company.ticker,

                "name": company.name,

                "sector": company.sector,

                "industry": company.industry,

                "currency": company.currency,

            }

        return {

            "id": research.id,

            "company": company_data,

            "status": research.status,

            "data_as_of": research.data_as_of,

            "market_snapshot": research.market_snapshot,

            "sentiment_score": research.sentiment_score,

            "research": research.research_text,

            "market_analysis": research.market_analysis,

            "fundamental_analysis": research.fundamental_analysis,

            "risk_analysis": research.risk_analysis,

            "report": research.report_text,

            "feedback": research.critic_feedback,

            "duration_seconds": research.duration_seconds,

            "created_at": (
                research.created_at.isoformat()
                if research.created_at
                else None
            ),

            "news": [

                {
                    "title": item.title,
                    "url": item.url,
                    "date": item.published_date,
                    "snippet": item.snippet,
                    "sentiment": item.sentiment,
                }

                for item in research.news_articles

            ],

            "agent_executions": [

                {
                    "agent_name": item.agent_name,
                    "status": item.status,
                    "output": item.output_text,
                    "error": item.error_message,
                }

                for item in research.agent_executions

            ],

        }

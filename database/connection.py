
import os

from contextlib import contextmanager

from dotenv import load_dotenv

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


# ============================================================
# 2. DATABASE ENGINE
# ============================================================

engine = None
SessionLocal = None

if DATABASE_URL:

    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        echo=False
    )

    SessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False
    )


# ============================================================
# 3. CONNECTION CHECK
# ============================================================

def check_db_connection():
    """Check whether PostgreSQL is reachable."""

    if engine is None:
        raise RuntimeError(
            "DATABASE_URL is not configured in .env"
        )

    try:

        with engine.connect() as connection:

            connection.execute(
                text("SELECT 1")
            )

        return True

    except Exception as error:

        raise RuntimeError(
            f"Database connection failed: {error}"
        ) from error


# ============================================================
# 4. DATABASE INITIALIZATION
# ============================================================

def init_db():
    """
    Initialize PostgreSQL.

    1. Check database connection.
    2. Enable pgvector extension.
    3. Create application tables.
    """

    if engine is None:
        raise RuntimeError(
            "DATABASE_URL is missing. Configure it in .env."
        )

    check_db_connection()

    # Enable pgvector.
    with engine.begin() as connection:

        connection.execute(
            text("CREATE EXTENSION IF NOT EXISTS vector")
        )

    # Import models before creating tables.
    from database.models import Base

    Base.metadata.create_all(
        bind=engine
    )

    return True


# ============================================================
# 5. SESSION MANAGEMENT
# ============================================================

@contextmanager
def get_db_session():
    """Provide a database session with safe cleanup."""

    if SessionLocal is None:
        raise RuntimeError(
            "Database session is unavailable. "
            "Check DATABASE_URL."
        )

    session = SessionLocal()

    try:

        yield session

        session.commit()

    except Exception:

        session.rollback()

        raise

    finally:

        session.close()


# ============================================================
# 6. DATABASE SHUTDOWN
# ============================================================

def close_db():
    """Dispose of database connection pool."""

    if engine is not None:
        engine.dispose()

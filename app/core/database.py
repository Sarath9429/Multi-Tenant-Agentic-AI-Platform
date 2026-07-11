"""
database.py — SQLAlchemy engine, session factory, and Base model.

Uses a context-managed session pattern so every request gets a clean
session that is committed on success and rolled back on error.
"""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.pool import NullPool
from loguru import logger

from app.core.config import settings

# NullPool is used here for simplicity (prototype).
# In production, use QueuePool with pool_size=10, max_overflow=20.
engine = create_engine(
    settings.database_url,
    poolclass=NullPool,
    echo=(settings.app_env == "development"),
)

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)

Base = declarative_base()


def get_db():
    """
    FastAPI dependency that yields a database session.
    Guarantees rollback on exception and close on exit.

    Note: Routes that modify data must call db.commit() explicitly.
    This avoids unnecessary commits on read-only GET requests.

    Usage:
        @router.post("/example")
        def example(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db():
    """Create all tables defined via Base.metadata."""
    logger.info("Initializing database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables ready.")


def check_db_connection():
    """Health check — returns True if DB is reachable."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        logger.error(f"DB connection failed: {e}")
        return False

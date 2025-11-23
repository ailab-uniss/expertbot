"""
ExpertBot — Database setup (SQLAlchemy).
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from app.config.settings import get_settings

Base = declarative_base()


def setup_database():
    """Create the engine and session factory from application settings."""
    settings = get_settings()
    url = settings.DATABASE_URL

    # SQLite doesn't support connection-pool tuning
    if url.startswith("sqlite"):
        engine = create_engine(
            url,
            connect_args={"check_same_thread": False},
        )
    else:
        engine = create_engine(
            url,
            pool_size=10,
            max_overflow=10,
            pool_timeout=30,
            pool_recycle=1800,
        )

    session_local = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, session_local

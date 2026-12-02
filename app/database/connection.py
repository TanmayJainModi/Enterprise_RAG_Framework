import os
import socket
from typing import AsyncGenerator
from urllib.parse import urlparse
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

# Load Enviornment variables from our .env files
load_dotenv()

# Define the Base clas of all ORM Models
class Base(DeclarativeBase):
    pass

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://rag_admin:rag_secret_password@localhost:5432/enterprise_rag",
)

def is_postgres_available(timeout: float = 0.5) -> bool:
    """Fast probe to check if the PostgreSQL TCP socket is listening."""
    try:
        clean_url = DATABASE_URL.replace("postgresql+asyncpg://", "http://")
        parsed = urlparse(clean_url)
        host = parsed.hostname or "localhost"
        port = parsed.port or 5432
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False

# Create the async engine with a connection pool
engine = create_async_engine(
    DATABASE_URL,
    echo = False, # Set true if you want to see raw SQL queries in console
    pool_size = 10, # Keep up tp 10 connections alive in the pool
    max_overflow = 20, # Allow up to 20 temporary connections during traffic spikes
    connect_args = {"timeout": 3.0}, # Fast fail if Postgres is not reachable
)


# Session factory for generatinf database sessions
async_session_factory = async_sessionmaker(
    bind = engine,
    class_ = AsyncSession,
    expire_on_commit = False,
)

async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    " Dependency that yields an async database session and ensures cleanup."
    async with async_session_factory() as session:
        try:
            yield session 

        finally:
            await session.close()
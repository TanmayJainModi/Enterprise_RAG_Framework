import asyncio
from app.database.connection import engine, Base, is_postgres_available
from app.database.models import Document, DocumentChunk , IngestionJob

async def init_database():
    if not is_postgres_available():
        print("[Database] Notice: PostgreSQL port is not currently reachable. Skipping table creation.")
        return

    print("Connecting to PostgreSQL and creating tables...")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        print("All tables (documents, document_chunks, ingestion_jobs) created successfully!")
    except Exception as e:
        print(f"Warning: PostgreSQL table initialization skipped: {e}")

if __name__ == "__main__":
    asyncio.run(init_database())
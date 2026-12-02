"""Verification script for PostgreSQL connection and schema inspection."""

import os
from dotenv import load_dotenv
import psycopg2

load_dotenv()

DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "enterprise_rag")
DB_USER = os.getenv("POSTGRES_USER", "rag_admin")
DB_PASS = os.getenv("POSTGRES_PASSWORD", "rag_secret_password")


def test_postgres():
    print(f"Connecting to PostgreSQL at {DB_HOST}:{DB_PORT}/{DB_NAME} as '{DB_USER}'...")
    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASS,
    )
    cursor = conn.cursor()

    # 1. Check version and current database
    cursor.execute("SELECT version();")
    version = cursor.fetchone()[0]
    print(f"\nConnected successfully!")
    print(f"PostgreSQL Version: {version}")

    cursor.execute("SELECT current_database(), current_user;")
    db, user = cursor.fetchone()
    print(f"Active Database:    {db}")
    print(f"Connected User:     {user}")

    # 2. Check existing tables
    cursor.execute(
        """
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'public';
        """
    )
    tables = cursor.fetchall()
    print(f"\nTables in 'public' schema: {[t[0] for t in tables] if tables else 'None yet (ready for Part C initialization)'}")

    cursor.close()
    conn.close()
    print("\nPostgreSQL is fully operational and healthy!")


if __name__ == "__main__":
    test_postgres()

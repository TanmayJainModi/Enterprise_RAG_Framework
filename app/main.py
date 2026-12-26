"""
FastAPI Application Entry Point (Task 4.4 & Phase 5)

Enterprise Hybrid RAG Platform API
"""

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Optional
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Ensure offline HuggingFace cache is used immediately without network retries
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\huggingface")
os.environ.setdefault("TORCH_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\torch")

load_dotenv()

from app.api import demo
from app.api.routes import demo_upkeep, router as rag_router
from app.database.init_db import init_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events: initialize database schema on startup.
    """
    if os.getenv("TESTING", "0") != "1":
        print("[FastAPI Startup] Ensuring database tables are initialized...")
        try:
            await init_database()
            print("[FastAPI Startup] Database tables ready.")
        except Exception as e:
            print(f"[FastAPI Startup] Warning: Could not initialize database on startup: {e}")

    upkeep = asyncio.create_task(demo_upkeep()) if demo.ENABLED else None

    yield

    if upkeep:
        upkeep.cancel()

    print("[FastAPI Shutdown] Shutting down service.")


app = FastAPI(
    title="Enterprise Hybrid RAG Platform",
    description="Production-grade Hybrid Retrieval Intelligence Platform with Two-Stage Reranking, Hierarchical Context & Claim Verification.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(rag_router)


@app.get("/")
def root():
    return {
        "service": "Enterprise Hybrid RAG Platform",
        "version": "1.0.0",
        "status": "OPERATIONAL",
        "documentation": "/docs",
        "dashboard": "/dashboard",
        "endpoints": {
            "health": "GET /v1/health",
            "ingest": "POST /v1/ingest",
            "ask": "POST /v1/ask",
        },
    }


@app.get("/sample-document", response_class=FileResponse)
def get_sample_document():
    """The SLA policy the dashboard's example questions refer to."""
    path = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "company_sla_policy.txt"
    return FileResponse(path, media_type="text/plain")


@app.get("/dashboard", response_class=FileResponse)
def get_dashboard():
    dashboard_path = Path(__file__).resolve().parent / "static" / "dashboard.html"
    return FileResponse(dashboard_path)


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("APP_PORT", 8001))
    host = os.getenv("APP_HOST", "0.0.0.0")
    uvicorn.run("app.main:app", host=host, port=port, reload=True)

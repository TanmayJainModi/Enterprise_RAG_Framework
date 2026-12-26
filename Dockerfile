# Production Multi-Stage Dockerfile for Enterprise Hybrid RAG Platform
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    HF_HOME=/models \
    TORCH_HOME=/models/torch \
    BM25_INDEX_PATH=/data/bm25_index.pkl \
    APP_HOST=0.0.0.0 \
    APP_PORT=8000

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install python packages
COPY requirements.txt .
# CPU build of PyTorch: the default Linux one adds several GB of GPU libraries
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Models ship in the image, because the app runs with Hugging Face downloads turned off
RUN HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download as d; \
[d(m, ignore_patterns=['*.bin', '*.onnx', 'onnx/*']) for m in ('BAAI/bge-small-en-v1.5', 'BAAI/bge-reranker-base')]" \
    && mkdir -p /data

# Copy application source code and data assets
COPY app/ ./app/
COPY data/ ./data/
COPY evals/ ./evals/

# Expose FastAPI port
EXPOSE 8000

# Healthcheck probe against GET /v1/health
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/v1/health || exit 1

# Launch production server via Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

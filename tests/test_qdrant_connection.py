"""Verification script for Qdrant vector database connectivity and collection creation."""

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "enterprise_knowledge")
VECTOR_DIM = int(os.getenv("DENSE_VECTOR_DIM", 384))


def test_qdrant_connectivity():
    print(f"Connecting to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}...")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # 1. Ping / check collections
    collections_response = client.get_collections()
    print("Connected successfully to Qdrant!")

    # 2. Check or create collection
    existing_collections = [col.name for col in collections_response.collections]
    if COLLECTION_NAME not in existing_collections:
        print(f"Creating collection '{COLLECTION_NAME}' (dim={VECTOR_DIM}, distance=Cosine)...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print(f"Collection '{COLLECTION_NAME}' created successfully.")
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists.")

    # 3. Inspect collection info
    col_info = client.get_collection(collection_name=COLLECTION_NAME)
    print(f"Collection status: {col_info.status}")
    print(f"Points count: {col_info.points_count or 0}")
    print("\nQdrant is fully operational and ready for Phase 1 ingestion!")


if __name__ == "__main__":
    test_qdrant_connectivity()

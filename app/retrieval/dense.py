"""
Dense Vector Retrieval Engine (Phase 1: task 1.4)

Implemnets sematic vector search using:
    - Embeddig Model: BAAI?bge-small-en-v1.5 (384dims, Cosine Similarity)
    - Vector Database: Qdrant
    - Parent-Child payload preservation
"""

import os
import uuid
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Forces HuggingFace / PyTorch cache to remain on D: drive and use offline cache immediately
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\huggingface")
os.environ.setdefault("TORCH_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\torch")

load_dotenv()

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.ingestion.chunker import HierarchicalChunk


class DenseRetriever:
    """
    Manages dense vector indexing and semantic retrieval using Qdrant and BGE embeddings.
    """

    def __init__(
        self, 
        host: Optional[str] = None,
        port: Optional[str] = None,
        collection_name: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.host = host or os.getenv("QDRANT_HOST", "localhost")
        self.port = port or int(os.getenv("QDRANT_PORT", 6333))
        self.collection_name = collection_name or os.getenv(
            "QDRANT_COLLECTION_NAME", "enterprise_knowledge"
        )
        self.model_name = model_name or os.getenv(
            "DENSE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
        )
        self.vector_dim = int(os.getenv("DENSE_VECTOR_DIM", 384))


        # 1. Initialize Qdrant client
        self.client = QdrantClient(host=self.host, port=self.port, timeout=5.0)

        # 2. Load local Embedding Model (cached on D: drive)
        print(f"[DenseRetriever] Loading embedding model: {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)

        # 3. Ensure target Qdrant collection exists
        self._ensure_collection_exists()


    def _ensure_collection_exists(self) -> None:
        """Creates the Qdrant collection and payload indexes if they do not exist."""
        try:
            collections = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in collections:
                print(f"[DenseRetriever] Creating Qdrant collection: {self.collection_name}...")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_dim,
                        distance=models.Distance.COSINE,
                    ),
                )

                # Create payload index for tenant filtering
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="tenant_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
                print(f"[DenseRetriever] Collection '{self.collection_name}' ready.")
        except Exception as e:
            print(f"[DenseRetriever] Warning: Could not connect to Qdrant at {self.host}:{self.port}: {e}")


    def _generate_uuid(self, chunk_id: str) -> str:
        """Converts arbitrary chunk IDs into RFC 4122 complaint UUIDs for Qdrant."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    def index_chunks(self, chunks: List[HierarchicalChunk], batch_size: int = 64) -> int:
        """
        Embeds child chunks and upserts points with full parent metadata into Qdrant.
        """

        if not chunks:
            return 0

        total_indexed = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            child_texts = [c.child_text for c in batch]

            # Generate dense embeddings (normalized for consine distance)
            embeddings = self.model.encode(
                child_texts,
                batch_size=len(batch),
                show_progress_bar=False,
                normalize_embeddings=True,
            )

            points = []
            for chunk, vector in zip(batch, embeddings):
                point_id = self._generate_uuid(chunk.chunk_id)
                payload = {
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "chunk_index": chunk.chunk_index,
                    "child_text": chunk.child_text,
                    "parent_text": chunk.parent_text,
                    "token_count": chunk.token_count,
                    **chunk.metadata
                }
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=vector.tolist(),
                        payload=payload,
                    )
                )

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            total_indexed += len(points)


        return total_indexed

    def remove_document(self, filename: str, tenant_id: str) -> None:
        """Deletes every point of a document, all versions included."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                        models.FieldCondition(key="filename", match=models.MatchValue(value=filename)),
                    ]
                )
            ),
            wait=True,
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
        tenant_id: str = "default",
    ) -> List[Dict[str, Any]]:
        """
        Encodes query and retrieves top-k matching child chunks filtered by tenant.
        """
        # Embed query
        query_vector = self.model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()

        # Build tenant isolation filter
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=tenant_id),
                )
            ]
        )

        search_response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
        )

        formatted_results = []
        for hit in search_response.points:
            formatted_results.append(
                {
                    "chunk_id": hit.payload.get("chunk_id"),
                    "parent_id": hit.payload.get("parent_id"),
                    "score": float(hit.score),
                    "child_text": hit.payload.get("child_text"),
                    "parent_text": hit.payload.get("parent_text"),
                    "metadata": {
                        k: v
                        for k, v in hit.payload.items()
                        if k not in ("child_text", "parent_text")
                    },
                }
            )


        return formatted_results
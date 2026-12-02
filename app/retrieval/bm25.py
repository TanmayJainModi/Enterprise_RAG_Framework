"""
Sparse Keyword Retrieval Engine using BM25 (Phase 1: Task 1.4)

Provides exact token and keyword matching using the Okapi BM25 algorithm.
Pairs 1:1 with Qdrant dense vector chunks for Reciprocal Rank Fusion (RRF).
"""

import os
import re
import pickle
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi

from app.ingestion.chunker import HierarchicalChunk

class SparseRetriever:
    """
    Manages in memory and disk persisted BM25 keyword index for exact match retrieval.
    """

    def __init__(self, persistence_path: Optional[str] = None):
        self.persistence_path = persistence_path or r"D:\PROJECTS\EnterpriseRAG\.cache\bm25_index.pkl"
        self.chunks: List[HierarchicalChunk] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None
        # Auto-load existing index from disk if present
        if os.path.exists(self.persistence_path):
            self.load()

    
    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        Tokenizes text into lowercase alphanumeric keywords, preserving technical identifiers with hyphens/underscores (e.g. 'ERR-502', 'SOC-2').
        """

        # Lowercase and split on whitespace and punctuation, keepingg alphanumeric + hyphen/underscore
        tokens = re.findall(r"[a-zA-Z0-9_\-]+", text.lower())
        return [t for t in tokens if len(t) > 1]


    def index_chunks(self, chunks: List[HierarchicalChunk]) -> int:
        """
        Build the BM25 index over the provided child chunks and persists to disk.
        """
        if not chunks:
            return 0

        # Avoid duplicate chunks by chunk_id
        existing_ids = {c.chunk_id for c in self.chunks}
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]

        if not new_chunks:
            return 0

        self.chunks.extend(new_chunks)

        # Tokenize all child chunks for BM25
        self.corpus_tokens = [self.tokenize(c.child_text) for c in self.chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens)

        # Persist to disk
        self.save()
        return len(new_chunks)

    def search(
        self,
        query: str,
        top_k: int = 20,
        tenant_id: str = "default",
    ) -> List[Dict[str, Any]]:
        """
        Calculates BM25 scores against the tokenized query and return the top-k chunks. 
        Applies tenant filtering to match multi-tenant security reqquirements.
        """

        if not self.bm25 or not self.chunks:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []


        # GGet raw BM25 scores for all documents in the corpus
        scores = self.bm25.get_scores(query_tokens)

        # Pair scores with their corresponding chunks and apply tenant filter
        scored_candidates = []
        for score, chunk in zip(scores, self.chunks):
            # Only consider positive scores and matching tenant
            chunk_tenant = chunk.metadata.get("tenant_id", "default")
            if score > 0.0 and chunk_tenant == tenant_id:
                scored_candidates.append((score, chunk))


        # Sort descending by score
        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        # Slice to top_k and format
        results = []
        for score, chunk in scored_candidates[:top_k]:
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "score": float(score),
                    "child_text": chunk.child_text,
                    "parent_text": chunk.parent_text,
                    "metadata": chunk.metadata,
                }
            )

        return results

    def save(self) -> None:
        """Serializes the index and chunks to disk on D: drive."""
        os.makedirs(os.path.dirname(self.persistence_path), exist_ok=True)
        with open(self.persistence_path, "wb") as f:
            pickle.dump(
                {
                    "chunks": self.chunks,
                    "corpus_tokens": self.corpus_tokens,
                    "bm25": self.bm25,
                },
                f,
            )

    def load(self) -> None:
        """Loads serialized BM25 index from ddisk."""
        try:
            with open(self.persistence_path, "rb") as f:
                data = pickle.load(f)
                self.chunks = data.get("chunks", [])
                self.corpus_tokens = data.get("corpus_tokens", [])
                self.bm25 = data.get("bm25")

            print(f"[SparseRetriever] Loaded {len(self.chunks)} chunks from {self.persistence_path}")

        except Exception as e:
            print(f"[SparseRetriever] Failed to load inex from {self.persistence_path}: {e}")
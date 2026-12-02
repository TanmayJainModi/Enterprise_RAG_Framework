"""
Retrieval Evaluation Engine & Quantitative Benchmarking (Task 5.2)

Evaluates and compares:
1. Dense-Only Retrieval (Vector Cosine Similarity via BAAI/bge-small-en-v1.5)
2. BM25-Only Retrieval (Lexical Inverted Index)
3. Hybrid Retrieval (Reciprocal Rank Fusion - RRF)
4. Hybrid + Cross-Encoder Reranking (bge-reranker-base)

Calculates standard Information Retrieval (IR) metrics:
- Hit Rate @ K (Hit@1, Hit@3, Hit@5)
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@5)
"""

import os
import sys
import json
import math
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Ensure offline HuggingFace cache is used immediately without network retries
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\huggingface")
os.environ.setdefault("TORCH_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\torch")

# Force UTF-8 on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import HierarchicalChunker
from app.retrieval.bm25 import SparseRetriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.reranker import CrossEncoderReranker


def calculate_dcg(relevance_scores: List[int], k: int) -> float:
    """Calculates Discounted Cumulative Gain at rank k."""
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        dcg += (2**rel - 1) / math.log2(i + 2)
    return dcg


def calculate_ndcg(relevance_scores: List[int], k: int) -> float:
    """Calculates Normalized Discounted Cumulative Gain at rank k."""
    actual_dcg = calculate_dcg(relevance_scores, k)
    ideal_scores = sorted(relevance_scores, reverse=True)
    ideal_dcg = calculate_dcg(ideal_scores, k)
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


class RetrievalBenchmarkHarness:
    """
    Executes comparative retrieval evaluation over the Golden Benchmark Dataset.
    """

    def __init__(self, dataset_path: Path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        # Filter for answerable queries (where ground truth document exists)
        self.queries = [q for q in raw_data if q.get("ground_truth_doc") is not None]
        print(f"Loaded {len(self.queries)} answerable golden evaluation queries.")

        # Initialize engines
        self.parser = DocumentParser()
        self.chunker = HierarchicalChunker(child_size=150, child_overlap=30, parent_max_size=800)
        self.sparse_retriever = SparseRetriever(persistence_path=r"D:\PROJECTS\EnterpriseRAG\.cache\bm25_eval_index.pkl")
        self.dense_retriever = DenseRetriever(collection_name="eval_collection")
        self.fusion = ReciprocalRankFusion()
        self.reranker = CrossEncoderReranker()

        self._index_corpus()

    def _index_corpus(self):
        """Indexes sample documents into evaluation stores."""
        corpus_path = Path(r"D:\PROJECTS\EnterpriseRAG\data\sample_docs\company_sla_policy.txt")
        if not corpus_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

        parsed_doc = self.parser.parse_file(corpus_path, tenant_id="eval_tenant")
        chunks = self.chunker.chunk_document(parsed_doc)
        print(f"Indexing {len(chunks)} chunks into evaluation BM25 index...")
        self.sparse_retriever.index_chunks(chunks)

        self.indexed_chunks = chunks
        print(f"Encoding {len(chunks)} chunks using {self.dense_retriever.model_name}...")
        self.chunk_embeddings = self.dense_retriever.model.encode(
            [c.child_text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        try:
            self.dense_retriever.index_chunks(chunks)
            self.has_dense = True
        except Exception:
            self.has_dense = False

    def _in_memory_dense_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        import numpy as np
        query_emb = self.dense_retriever.model.encode(query, normalize_embeddings=True, show_progress_bar=False)
        similarities = np.dot(self.chunk_embeddings, query_emb)
        top_indices = np.argsort(similarities)[::-1][:top_k]
        hits = []
        for idx in top_indices:
            c = self.indexed_chunks[idx]
            hits.append({
                "id": c.chunk_id,
                "chunk_id": c.chunk_id,
                "parent_id": c.parent_id,
                "document_id": c.metadata.get("document_id", "doc_eval"),
                "child_text": c.child_text,
                "parent_text": c.parent_text,
                "filename": c.metadata.get("filename", "unknown"),
                "section_title": c.metadata.get("section_title"),
                "page_number": c.metadata.get("page_number"),
                "score": float(similarities[idx]),
            })
        return hits

    def evaluate_retrievers(self) -> Dict[str, Dict[str, float]]:
        """Runs comparative retrieval benchmark across all strategies."""
        results = {
            "Dense Only": {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0, "ndcg@5": 0.0},
            "BM25 Only": {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0, "ndcg@5": 0.0},
            "Hybrid (RRF)": {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0, "ndcg@5": 0.0},
            "Hybrid + Reranker": {"hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0, "ndcg@5": 0.0},
        }

        total = len(self.queries)
        if total == 0:
            return results

        for item in self.queries:
            query = item["question"]
            expected_section = item["ground_truth_section"].lower()
            key_phrases = [kp.lower() for kp in item.get("key_phrases", [])]

            def is_relevant(chunk: Dict[str, Any]) -> int:
                text = (chunk.get("child_text", "") + " " + chunk.get("section_title", "")).lower()
                if expected_section in text:
                    return 2
                for kp in key_phrases:
                    if kp in text:
                        return 1
                return 0

            # 1. Dense Search
            if self.has_dense:
                dense_hits = self.dense_retriever.search(query=query, top_k=10, tenant_id="eval_tenant")
            else:
                dense_hits = self._in_memory_dense_search(query=query, top_k=10)

            # 2. BM25 Search
            bm25_hits = self.sparse_retriever.search(query=query, top_k=10, tenant_id="eval_tenant")

            # 3. Hybrid Search (RRF)
            fused_hits = self.fusion.fuse(
                dense_results=dense_hits,
                sparse_results=bm25_hits,
                top_k=10,
            )

            # 4. Hybrid + Cross-Encoder Reranker
            reranked_hits = self.reranker.rerank(
                query=query,
                candidates=fused_hits,
                top_n=5,
            )

            # Evaluate each pipeline
            for name, candidates in [
                ("Dense Only", dense_hits[:5]),
                ("BM25 Only", bm25_hits[:5]),
                ("Hybrid (RRF)", fused_hits[:5]),
                ("Hybrid + Reranker", reranked_hits[:5]),
            ]:
                rel_scores = [is_relevant(c) for c in candidates]
                # Hit@1, Hit@3, Hit@5
                if any(r > 0 for r in rel_scores[:1]):
                    results[name]["hit@1"] += 1
                if any(r > 0 for r in rel_scores[:3]):
                    results[name]["hit@3"] += 1
                if any(r > 0 for r in rel_scores[:5]):
                    results[name]["hit@5"] += 1

                # MRR
                rr = 0.0
                for rank_idx, rel in enumerate(rel_scores, 1):
                    if rel > 0:
                        rr = 1.0 / rank_idx
                        break
                results[name]["mrr"] += rr

                # nDCG@5
                results[name]["ndcg@5"] += calculate_ndcg(rel_scores, 5)

        # Normalize metrics over total queries
        for name in results:
            for metric in results[name]:
                results[name][metric] = round(results[name][metric] / total, 4)

        return results


def print_retrieval_table(results: Dict[str, Dict[str, float]]):
    """Prints standard Information Retrieval benchmark table."""
    print("\n" + "=" * 90)
    print("      QUANTITATIVE RETRIEVAL BENCHMARK RESULTS (Task 5.2)")
    print("=" * 90)
    print(f"{'Retrieval Configuration':<26} | {'Hit@1':<8} | {'Hit@3':<8} | {'Hit@5':<8} | {'MRR':<8} | {'nDCG@5':<8}")
    print("-" * 90)
    for name, m in results.items():
        print(f"{name:<26} | {m['hit@1']:<8.2%} | {m['hit@3']:<8.2%} | {m['hit@5']:<8.2%} | {m['mrr']:<8.4f} | {m['ndcg@5']:<8.4f}")
    print("=" * 90 + "\n")


def run_retrieval_benchmark():
    dataset_file = Path(r"D:\PROJECTS\EnterpriseRAG\evals\dataset.json")
    benchmark = RetrievalBenchmarkHarness(dataset_file)
    results = benchmark.evaluate_retrievers()
    print_retrieval_table(results)
    return results


if __name__ == "__main__":
    run_retrieval_benchmark()

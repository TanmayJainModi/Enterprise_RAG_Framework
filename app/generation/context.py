"""
Hierarchical Context Reconstruction & Deduplication (Phase 3: Task 3.1 & 3.2)

Swaps retrieved child chunks for expanded parent sections, deduplicates overlapping
parent contexts, and builds standardized numbered citation blocks [1], [2], [3] for the LLM.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class CitationBlock(BaseModel):
    """Represents a deduplicated, expanded parent context block with citation index."""
    citation_id: int   # 1 ,2 ,3
    parent_id: str     # Unique parent section ID
    filename: str    
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    parent_text: str            # Full expanded geneartive context(~800 words)
    highest_score: float       # Best cross-encoder score among matching children
    matched_child_ids: List[str] = Field(default_factory=list)


class ReconstructedContext(BaseModel):
    """The complete formatted context ready for propmt injection alongside citation metadata."""
    formatted_prompt_text: str          # Final string with [1], [2] headers
    blocks: List[CitationBlock]         # List of inividual citation blocks
    total_words: int                    # Total words for token estimation



class ContextReconstructor:
    """
    Manages expansion from child search hits to deduplicate parent context blocks.
    """

    def __init__(self, max_context_words: int = 3500):
        self.max_context_words = max_context_words

    def reconstruct(self, retrieved_chunks: List[Dict[str, Any]]) -> ReconstructedContext:
        """
        Deduplicates parent contexts from retrieved child chunks and builds numbered citation blocks.
        Args:
            retrieved_chunks: Top-K chunk dictionaries returned by HybridRetriever / CrossEncoder.
        Returns:
            ReconstructedContext with formatted prompt string and citation block registry.
        """

        if not retrieved_chunks:
            return ReconstructedContext(
                formatted_prompt_text="No relevatn context found in knowledge base.",
                blocks=[],
                total_words=0,
            )

        # 1. Group child chunks by parent_id to deduplicate overlapping sections
        parent_groups: Dict[str, Dict[str, Any]] = {}

        for chunk in retrieved_chunks:
            parent_id = chunk.get("parent_id") or chunk.get("chunk_id") or chunk.get("id", "unknown_parent")
            score = float(chunk.get("rerank_score", chunk.get("score", 0.0)))
            metadata = chunk.get("metadata", {})
            child_id = str(chunk.get("chunk_id") or chunk.get("id") or "chunk_0")

            if parent_id not in parent_groups:
                parent_groups[parent_id] = {
                    "parent_id": parent_id,
                    "filename": chunk.get("filename") or metadata.get("filename", "unknown document"),
                    "section_title": chunk.get("section_title") or metadata.get("section_title"),
                    "page_number": chunk.get("page_number") if chunk.get("page_number") is not None else metadata.get("page_number"),
                    "parent_text": chunk.get("parent_text") or chunk.get("child_text", ""),
                    "highest_score": score,
                    "matched_child_ids": [child_id],
                }

            else:
                # If another child chunk belongs to the same parent section , record it
                parent_groups[parent_id]["matched_child_ids"].append(child_id)
                if score > parent_groups[parent_id]["highest_score"]:
                    parent_groups[parent_id]["highest_score"] = score
        
        # 2. Sort parent sections by highest child relevance score descending
        sorted_parents = list(parent_groups.values())
        sorted_parents.sort(key=lambda x: x["highest_score"], reverse = True)

        # 3. Assemble CitationBlocks an format prompt text with word budget control
        blocks: List[CitationBlock] = []
        formatted_sections: List[str] = []
        accumulated_words = 0

        for idx, item in enumerate(sorted_parents, start=1):
            parent_words = len(item["parent_text"].split())

            # Respect word budget to avoid exceeding LLM context limits
            if accumulated_words + parent_words > self.max_context_words and blocks:
                break

            block = CitationBlock(
                citation_id=idx,
                parent_id=item["parent_id"],
                filename=item["filename"],
                section_title=item["section_title"],
                page_number=item["page_number"],
                parent_text=item["parent_text"],
                highest_score=item["highest_score"],
                matched_child_ids=item["matched_child_ids"],
            )
            blocks.append(block)

            # Build header with metadata
            header_parts = [f"Source: {block.filename}"]
            if block.section_title:
                header_parts.append(f"Section: {block.section_title}")
            if block.page_number is not None:
                header_parts.append(f"Page: {block.page_number}")

            header_str = " | ".join(header_parts)
            formatted_entry = f"[{block.citation_id}] ({header_str})\n{block.parent_text.strip()}"
            formatted_sections.append(formatted_entry)

            accumulated_words += parent_words
    
        formatted_prompt = "\n\n".join(formatted_sections)

        return ReconstructedContext(
            formatted_prompt_text=formatted_prompt,
            blocks=blocks,
            total_words=accumulated_words,
        )
"""
Hierarchical Parent-Child Chunking Engine (Phase 1: Task 1.4)

Purpose:
    Generates granular chuild chunks for high-precision vector & BM25 search while preserving the full surrounding parent context for LLM generation.
"""

import re
import uuid
from typing import List, Optional
from pydantic import BaseModel, Field
from app.ingestion.parser import ParsedDocument, ParsedSection


class HierarchicalChunk(BaseModel):
    """Represents a child search chunk paired with its parent generative context."""
    chunk_id: str
    parent_id: str
    chunk_index: int
    child_text: str      # ~150 words: embedded in Qdrant & indexed in BM25
    parent_text: str     # ~800 words: injected into LLM prompt
    token_count: int     # Word/token count of child_text
    metadata: dict = Field(default_factory=dict)


class HierarchicalChunker:
    """
    Slices parsed documents into hierarchical parent-child chunks.

    Default parameters:
    - child_size: 150 words (optimal for vector embedding precision)
    - child_overlap: 30 words (prevents boundary fragmentation)
    - parent_max_size: 800 words (fits comfortable in LLM context windows)
    """

    def __init__(
        self, 
        child_size: int = 150,
        child_overlap: int = 30,
        parent_max_size: int = 800,
    ):
        self.child_size = child_size
        self.child_overlap = child_overlap
        self.parent_max_size = parent_max_size


    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """Splits text into complete sentences to avoid cutting words in half."""
        # Split on sentence ending punctuation followed by space or newline
        sentences  =re.split(r"(?<=[.!?])\s+|\n{2,}", text)
        return [s.strip() for s in sentences if s.strip()]


    def _create_child_chunks_from_parent(
        self,
        parent_text: str,
        parent_id: str,
        base_metadata: dict,
    ) -> List[HierarchicalChunk]:

        """Generates sliding-windopw child chunks from a single parent section."""
        sentences = self._split_into_sentences(parent_text)
        if not sentences:
            return []

        chunks: List[HierarchicalChunk] = []
        current_words: List[str] = []
        current_sentences: List[str] = []
        chunk_idx = 0

        for sentence in sentences:
            sentence_words = sentence.split()
            current_words.extend(sentence_words)
            current_sentences.append(sentence)


            # Once we reach child_size, create a child chunk
            if len(current_words) >= self.child_size:
                child_text = " ".join(current_sentences).strip()
                chunks.append(
                    HierarchicalChunk(
                        chunk_id=f"{parent_id}_c{chunk_idx}",
                        parent_id=parent_id,
                        chunk_index=chunk_idx,
                        child_text=child_text,
                        parent_text=parent_text,
                        token_count=len(current_words),
                        metadata=base_metadata,
                    )
                )
                chunk_idx += 1

                # Keep overlap words from the end for the next chunk
                overlap_words = current_words[-self.child_overlap :] if self.child_overlap > 0 else []
                current_words = list(overlap_words)
                current_sentences = [" ".join(overlap_words)] if overlap_words else []


        # Catch any trailing sentences as the final child chunk
        if current_sentences and any(s.strip() for s in current_sentences):
            child_text = " ".join(current_sentences).strip()
            # Only add if it's not identical to the last created chunk
            if not chunks or chunks[-1].child_text != child_text:
                chunks.append(
                    HierarchicalChunk(
                        chunk_id=f"{parent_id}_c{chunk_idx}",
                        parent_id=parent_id,
                        chunk_index=chunk_idx,
                        child_text=child_text,
                        parent_text=parent_text,
                        token_count=len(current_words),
                        metadata=base_metadata,
                    )
                )


        return chunks


    def chunk_document(self, parsed_doc: ParsedDocument) -> List[HierarchicalChunk]:
        """
        Main entry point: takes a ParsedDocument and returns all HierarchicalChunks ready for dual-indexing (Qdrant + BM25).
        """
        all_chunks: List[HierarchicalChunk] = []

        tenant_id = parsed_doc.metadata.get("tenant_id", "default")
        version = parsed_doc.metadata.get("version", 1)

        for sec_idx, section in enumerate(parsed_doc.sections):
            parent_id = f"{tenant_id}_{parsed_doc.filename}_v{version}_s{sec_idx}"
            parent_text = section.content.strip()

            if not parent_text:
                continue

            metadata = {
                "filename": parsed_doc.filename,
                "file_type": parsed_doc.file_type,
                "section_title": section.title,
                "page_number": section.page_number,
                "tenant_id": tenant_id,
                "version": version,
            }

            chunks = self._create_child_chunks_from_parent(
                parent_text=parent_text,
                parent_id = parent_id,
                base_metadata=metadata,
            )
            all_chunks.extend(chunks)


        return all_chunks
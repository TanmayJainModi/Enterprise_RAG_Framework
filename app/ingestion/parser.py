import re
from pathlib import Path
from typing import List, Optional
import pymupdf
from pydantic import BaseModel, Field

"""
Multi-Format Document Parser Module (Phase 1: Task 1.2).

Purpose:
    Provides unified ingestion and structural parsing for enterprise documents across multiple file formats: Markdown (.md), Plain Text (.txt), and PDF (.pdf).


Key Responsibilities:
    1. Multi-Format Extraction:
        - Markdown: Preserves heading hierarchy (#, ##, ###), tables, and code blocks.
        - Plain Text: Normalizes whitespace and chunks by natural paragraph breaks.
        - PDF: Extracts clean text page-by-page using PyMuPDF while tracking exact page numbers.

    2. Structural Metadata Preservation:
        - Captures section titles, page numbers, tenant IDs, document versions, and byte counts.
        - Prevents chunk fragmentation by keeping logical sections intact for parent-child chunking.

    3. Standardized Output:
        - Emits stringly typed Pydantic models (ParsedDocument and ParsedSection) ready for downstream hashing, chunking and embedding engines.

"""

class ParsedSection(BaseModel):
    """Respresents a coherent section, heading block, or page within a document."""
    title: str
    content: str
    page_number: Optional[int] = None
    metadata: dict = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    """Standardised output produced by and document parser."""
    filename: str
    file_type:str # markdown, 'pdf' or 'text'
    raw_text: str # Combined full text of the document
    sections: List[ParsedSection]
    metadata: dict = Field(default_factory=dict)


class DocumentParser:
    """Multi-format parser supporting Markdown, Plain Text, and PDF"""

    @staticmethod
    def _parse_markdown(content: str) -> List[ParsedSection]:
        """Splits markdown by headings(# Header, ## Subheader) to keep section context intact."""
        sections = []
        # Regex to split on markdown headigs while keeping the heading text
        pattern = r"(^#{1,4}\s+.+$)"
        parts = re.split(pattern, content, flags = re.MULTILINE)


        current_title = "Introduction"
        current_content = []


        for part in parts:
            part_stripped = part.strip()
            if not part_stripped:
                continue

            # If part starts with '#, it's a new heading
            if re.match(r"^#{1,4}\s+", part_stripped):
                if current_content:
                    sections.append(
                        ParsedSection(
                            title=current_title,
                            content="\n".join(current_content).strip(),
                        )
                    )
                    current_content = []
                current_title = re.sub(r"^#{1,4}\s+","", part_stripped)

            else:
                current_content.append(part_stripped)

        if current_content:
            sections.append(
                ParsedSection(
                    title=current_title,
                    content="\n".join(current_content).strip(),
                )
            )

        return sections if sections else [ParsedSection(title="Document", content=content.strip())]


    @staticmethod
    def _parse_text(content: str) -> List[ParsedSection]:
        """Normalizes plain text and chunks by natural double-newline paragraphs."""
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        sections = []
        for idx, para in enumerate(paragraphs):
            sections.append(
                ParsedSection(
                    title=f"Section {idx}",
                    content=para,
                )
            )
        return sections if sections else [ParsedSection(title="Document", content = content.strip())]


    @staticmethod
    def _parse_pdf(file_path: Path) -> List[ParsedSection]:
        """Extracts text page-by-page from PDF using PyMuPDF, capturing page numbers."""
        doc = pymupdf.open(file_path)
        sections = []

        for page_index in range(len(doc)):
            page = doc[page_index]
            text = page.get_text("text").strip()
            if text:
                sections.append(
                    ParsedSection(
                        title=f"Page {page_index + 1}",
                        content = text,
                        page_number=page_index + 1,
                    )
                )

        doc.close()
        return sections


    def parse_file(
        self, file_path: str | Path,
        tenant_id: str = "default",
        version: int = 1,
    ) -> ParsedDocument:
        """Parses a file path into a standardized ParsedDocument object."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")


        ext = path.suffix.lower()

        if ext in [".md", ".markdown"]:
            file_type = "markdown"
            content = path.read_text(encoding="utf-8", errors="replace")
            sections = self._parse_markdown(content)
            raw_text = content

        elif ext in [".txt"]:
            file_type = "text"
            content = path.read_text(encoding="utf-8", errors="replace")
            sections = self._parse_text(content)
            raw_text = content

        elif ext == ".pdf":
            file_type = "pdf"
            sections = self._parse_pdf(path)
            raw_text = "\n\n".join(s.content for s in sections)

        else:
            raise ValueError(f"Unsupported file format '{ext}'. Allowed: .md, .txt, .pdf")

        return ParsedDocument(
            filename=path.name,
            file_type=file_type,
            raw_text=raw_text,
            sections = sections,
            metadata={
                "tenant_id": tenant_id,
                "verison": version,
                "file_size_bytes": path.stat().st_size,
                "section_count": len(sections)
            },
        )
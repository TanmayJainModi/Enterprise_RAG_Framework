import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.parser import DocumentParser


def test_document_parser():
    parser = DocumentParser()

    md_path = Path("enterprise_rag_specification.md")
    txt_path = Path("data/sample_docs/company_sla_policy.txt")
    pdf_path = Path("SolarNova_Final_Question_and_Answer.pdf")

    print("=" * 60)
    print("RUNNING MULTI-FORMAT DOCUMENT PARSER TEST (TASK 1.2)")
    print("=" * 60)

    # 1. Test Markdown Parsing
    print(f"\n[1/3] Testing Markdown Parsing: {md_path.name}")
    assert md_path.exists(), f"Markdown file not found: {md_path}"
    parsed_md = parser.parse_file(md_path, tenant_id="tenant_eng", version=1)

    print(f"  [OK] Filename:      {parsed_md.filename}")
    print(f"  [OK] File Type:     {parsed_md.file_type}")
    print(f"  [OK] Total Length:  {len(parsed_md.raw_text)} characters")
    print(f"  [OK] Section Count: {len(parsed_md.sections)}")
    print(f"  [OK] Sample Headers: {[s.title for s in parsed_md.sections[:4]]}")
    assert parsed_md.file_type == "markdown"
    assert len(parsed_md.sections) > 0

    # 2. Test Plain Text Parsing
    print(f"\n[2/3] Testing Plain Text Parsing: {txt_path.name}")
    assert txt_path.exists(), f"Text file not found: {txt_path}"
    parsed_txt = parser.parse_file(txt_path, tenant_id="tenant_legal", version=1)

    print(f"  [OK] Filename:      {parsed_txt.filename}")
    print(f"  [OK] File Type:     {parsed_txt.file_type}")
    print(f"  [OK] Total Length:  {len(parsed_txt.raw_text)} characters")
    print(f"  [OK] Section Count: {len(parsed_txt.sections)}")
    print(f"  [OK] First Section: '{parsed_txt.sections[0].title}' -> '{parsed_txt.sections[0].content[:60]}...'")
    assert parsed_txt.file_type == "text"
    assert len(parsed_txt.sections) > 0

    # 3. Test PDF Parsing
    print(f"\n[3/3] Testing PDF Parsing: {pdf_path.name}")
    assert pdf_path.exists(), f"PDF file not found: {pdf_path}"
    parsed_pdf = parser.parse_file(pdf_path, tenant_id="tenant_energy", version=1)

    print(f"  [OK] Filename:      {parsed_pdf.filename}")
    print(f"  [OK] File Type:     {parsed_pdf.file_type}")
    print(f"  [OK] Total Length:  {len(parsed_pdf.raw_text)} characters")
    print(f"  [OK] Pages Extracted: {len(parsed_pdf.sections)}")
    print(f"  [OK] First Page Sample: Title='{parsed_pdf.sections[0].title}', PageNum={parsed_pdf.sections[0].page_number}")
    print(f"  [OK] Preview Page 1: {parsed_pdf.sections[0].content[:120].strip()}...")
    assert parsed_pdf.file_type == "pdf"
    assert len(parsed_pdf.sections) > 0
    assert parsed_pdf.sections[0].page_number == 1

    print("\n" + "=" * 60)
    print("ALL 3 PARSERS (MARKDOWN, TEXT, PDF) PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    test_document_parser()

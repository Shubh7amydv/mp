"""
Text extraction module supporting PDF, DOCX, Markdown, and Plaintext files.
Preserves page numbers, section headers, and character offsets.
"""
import io
import re
from typing import NamedTuple
import pymupdf
import docx
from backend.app.core.logging import logger


class ExtractedPage(NamedTuple):
    page_number: int | None
    section_title: str | None
    text: str


class ExtractionResult(NamedTuple):
    pages: list[ExtractedPage]
    total_characters: int
    page_count: int | None
    is_scanned_warning: bool
    detected_injections: list[str]


def clean_text(raw_text: str) -> str:
    """
    Normalizes whitespace and cleans formatting artifacts while preserving punctuation and line structure.
    """
    if not raw_text:
        return ""
    # Normalize unicode whitespace
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Replace multiple vertical linebreaks with double linebreaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Replace non-breaking spaces and tabs with single space
    text = re.sub(r"[ \t]+", " ", text)
    # Strip leading/trailing whitespaces per line
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def extract_pdf(content_bytes: bytes) -> tuple[list[ExtractedPage], bool]:
    """
    Extracts text per page from PDF using PyMuPDF.
    Returns list of ExtractedPage and a boolean flag indicating if the PDF appears scanned/empty.
    """
    pages: list[ExtractedPage] = []
    total_text_len = 0

    with pymupdf.open(stream=content_bytes, filetype="pdf") as doc:
        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            cleaned = clean_text(text)
            total_text_len += len(cleaned)

            # Try to identify top heading on the page if present
            section_title = None
            lines = [l.strip() for l in cleaned.split("\n") if l.strip()]
            if lines and len(lines[0]) < 80:
                section_title = lines[0]

            pages.append(ExtractedPage(page_number=page_idx, section_title=section_title, text=cleaned))

    is_scanned = total_text_len < 30 and len(pages) > 0
    return pages, is_scanned


def extract_docx(content_bytes: bytes) -> list[ExtractedPage]:
    """
    Extracts text and headings from DOCX using python-docx.
    """
    file_stream = io.BytesIO(content_bytes)
    doc = docx.Document(file_stream)
    pages: list[ExtractedPage] = []
    current_section = None
    section_paragraphs: list[str] = []

    for para in doc.paragraphs:
        text = clean_text(para.text)
        if not text:
            continue

        if para.style and para.style.name and para.style.name.startswith("Heading"):
            if section_paragraphs:
                pages.append(
                    ExtractedPage(
                        page_number=len(pages) + 1,
                        section_title=current_section,
                        text="\n\n".join(section_paragraphs)
                    )
                )
                section_paragraphs = []
            current_section = text
        else:
            section_paragraphs.append(text)

    if section_paragraphs:
        pages.append(
            ExtractedPage(
                page_number=len(pages) + 1,
                section_title=current_section,
                text="\n\n".join(section_paragraphs)
            )
        )

    if not pages:
        # Fallback if document had no headings
        full_text = "\n\n".join(clean_text(p.text) for p in doc.paragraphs if clean_text(p.text))
        pages.append(ExtractedPage(page_number=1, section_title=None, text=full_text))

    return pages


def extract_text_or_markdown(content_bytes: bytes) -> list[ExtractedPage]:
    """
    Extracts text from TXT or Markdown files, segmenting by markdown headers (#, ##) where feasible.
    """
    raw_text = content_bytes.decode("utf-8", errors="replace")
    cleaned = clean_text(raw_text)

    # Split markdown sections by headers if markdown
    sections = re.split(r"\n(?=#{1,3}\s+)", cleaned)
    pages: list[ExtractedPage] = []

    for idx, sec in enumerate(sections, start=1):
        sec_clean = clean_text(sec)
        if not sec_clean:
            continue
        first_line = sec_clean.split("\n")[0]
        section_title = None
        if first_line.startswith("#"):
            section_title = first_line.lstrip("#").strip()

        pages.append(ExtractedPage(page_number=idx, section_title=section_title, text=sec_clean))

    if not pages:
        pages.append(ExtractedPage(page_number=1, section_title=None, text=cleaned))

    return pages


def extract_document(filename: str, content_bytes: bytes) -> ExtractionResult:
    """
    Extracts structured text from a document based on file extension.
    """
    ext = filename.lower().split(".")[-1]
    is_scanned = False

    if ext == "pdf":
        pages, is_scanned = extract_pdf(content_bytes)
    elif ext == "docx":
        pages = extract_docx(content_bytes)
    elif ext in ["txt", "md", "markdown"]:
        pages = extract_text_or_markdown(content_bytes)
    else:
        # Fallback plaintext
        raw_text = content_bytes.decode("utf-8", errors="replace")
        pages = [ExtractedPage(page_number=1, section_title=None, text=clean_text(raw_text))]

    total_chars = sum(len(p.text) for p in pages)
    page_count = len(pages) if pages else 0

    # Scan for indirect prompt injections
    all_text = "\n".join(p.text for p in pages)
    from backend.app.core.security import detect_indirect_prompt_injection
    _, injections = detect_indirect_prompt_injection(all_text)

    if is_scanned:
        logger.warning(f"Document '{filename}' appears to be a scanned image PDF with little or no extractable text.")

    return ExtractionResult(
        pages=pages,
        total_characters=total_chars,
        page_count=page_count,
        is_scanned_warning=is_scanned,
        detected_injections=injections,
    )

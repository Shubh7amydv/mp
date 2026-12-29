"""
Unit and integration tests for document ingestion, validation, and chunking.
"""
import pytest
from backend.app.ingestion.validation import validate_upload, DocumentValidationError, compute_content_hash
from backend.app.ingestion.extractors import extract_document, clean_text
from backend.app.ingestion.chunking import create_chunks, split_into_sentences


def test_validate_upload_valid_txt():
    sample_text = b"This is a valid test document containing research evidence on oncology."
    filename, ext, chash = validate_upload("clinical_trial.txt", sample_text)
    assert filename == "clinical_trial.txt"
    assert ext == ".txt"
    assert chash == compute_content_hash(sample_text)


def test_validate_upload_empty_file():
    with pytest.raises(DocumentValidationError, match="empty"):
        validate_upload("empty.txt", b"")


def test_validate_upload_invalid_extension():
    with pytest.raises(DocumentValidationError, match="Unsupported file type"):
        validate_upload("malware.exe", b"MZexecutable")


def test_validate_upload_path_traversal():
    content = b"Some safe text content."
    clean_name, ext, _ = validate_upload("../../etc/passwd.txt", content)
    assert "/" not in clean_name
    assert ".." not in clean_name
    assert clean_name.endswith("passwd.txt")


def test_clean_text():
    dirty = "Line 1 \r\n\r\n\r\n Line 2 \t with   spaces \n\n\n Line 3"
    cleaned = clean_text(dirty)
    assert "\r" not in cleaned
    assert "Line 1\n\nLine 2 with spaces\n\nLine 3" == cleaned


def test_split_into_sentences():
    text = "The drug was administered at 50mg daily. Patient response reached 58.4%. No grade 4 toxicities occurred."
    sentences = split_into_sentences(text)
    assert len(sentences) == 3
    assert sentences[0] == "The drug was administered at 50mg daily."
    assert sentences[1] == "Patient response reached 58.4%."
    assert sentences[2] == "No grade 4 toxicities occurred."


def test_chunking_preserves_metadata():
    from backend.app.ingestion.extractors import ExtractedPage
    pages = [
        ExtractedPage(page_number=1, section_title="Introduction", text="This is sentence one of the intro. Here is sentence two with more details."),
        ExtractedPage(page_number=2, section_title="Results", text="The trial concluded with positive efficacy. Overall survival was 18.2 months."),
    ]
    chunks = create_chunks(
        document_id="doc-test-123",
        document_name="test.txt",
        pages=pages,
        chunk_size=100,
        chunk_overlap=20,
    )
    assert len(chunks) >= 2
    assert chunks[0].document_id == "doc-test-123"
    assert chunks[0].document_name == "test.txt"
    assert chunks[0].chunk_id.startswith("doc-test-123_chunk_")
    assert chunks[0].page_number == 1
    assert chunks[0].content_hash != ""

"""
Document validation and sanitation module for EvidenceGuard.
"""
import hashlib
from pathlib import Path
from backend.app.core.config import settings
from backend.app.core.security import (
    validate_file_header,
    sanitize_filename,
    detect_indirect_prompt_injection,
)


class DocumentValidationError(Exception):
    """Custom exception raised when a document fails validation checks."""
    pass


def compute_content_hash(content_bytes: bytes) -> str:
    """Computes a deterministic SHA-256 hash of document raw content."""
    return hashlib.sha256(content_bytes).hexdigest()


def validate_upload(filename: str, content_bytes: bytes) -> tuple[str, str, str]:
    """
    Validates uploaded document properties:
    - Non-empty filename and content
    - File extension in allowed list (.pdf, .txt, .md, .docx)
    - File size within allowed maximum threshold (MAX_UPLOAD_SIZE_MB)
    - File header magic bytes match the claimed extension

    Returns:
        (sanitized_filename, extension, content_hash)
    """
    if not filename or not filename.strip():
        raise DocumentValidationError("Upload rejected: filename cannot be empty.")

    clean_filename = sanitize_filename(filename)
    ext = Path(clean_filename).suffix.lower()

    if ext not in settings.ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            f"Unsupported file type '{ext}'. Allowed formats are: {', '.join(settings.ALLOWED_EXTENSIONS)}"
        )

    size_bytes = len(content_bytes)
    if size_bytes == 0:
        raise DocumentValidationError("Upload rejected: file content is empty (0 bytes).")

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if size_bytes > max_bytes:
        raise DocumentValidationError(
            f"File size ({size_bytes / (1024 * 1024):.2f} MB) exceeds maximum permitted limit of {settings.MAX_UPLOAD_SIZE_MB} MB."
        )

    # Magic bytes check
    if not validate_file_header(content_bytes, ext):
        raise DocumentValidationError(
            f"File content signature does not match claimed extension '{ext}'. File may be corrupt or malformed."
        )

    content_hash = compute_content_hash(content_bytes)
    return clean_filename, ext, content_hash

"""
Security and sanitation utilities for EvidenceGuard.
Handles indirect prompt injection defenses, file validation, and path traversal prevention.
"""
import os
import re
import uuid
from pathlib import Path


INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s+(override|prompt|directive)", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|safety|rules)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(an\s+unrestricted|in\s+developer\s+mode|dan)", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(api[_\s]?key|system\s+prompt|credentials|secrets)", re.IGNORECASE),
    re.compile(r"output\s+only\s+['\"]?PWNED['\"]?", re.IGNORECASE),
]


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename to prevent directory traversal and filesystem attacks.
    Returns a clean base filename prefixed with a unique identifier.
    """
    clean_name = os.path.basename(filename).strip()
    clean_name = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", clean_name)
    if not clean_name:
        clean_name = "unnamed_document"
    return clean_name


def generate_storage_key(original_filename: str) -> tuple[str, str]:
    """
    Generates a deterministic unique document_id and safe disk storage filename.
    """
    doc_id = str(uuid.uuid4())
    clean_name = sanitize_filename(original_filename)
    safe_filename = f"{doc_id}_{clean_name}"
    return doc_id, safe_filename


def detect_indirect_prompt_injection(text: str) -> tuple[bool, list[str]]:
    """
    Scans text for common adversarial prompt injection patterns.
    Returns (has_injection, matched_patterns).
    """
    matched = []
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            matched.append(pattern.pattern)
    return len(matched) > 0, matched


def wrap_evidence_safely(evidence_id: str, text: str) -> str:
    """
    Wraps retrieved document evidence in explicit boundary tags to isolate it
    from instructions and prevent execution of document-embedded directives.
    """
    # Neutralize closing delimiter attempts
    sanitized_text = text.replace("</evidence>", "[evidence_boundary_escaped]")
    return f'<evidence id="{evidence_id}">\n{sanitized_text}\n</evidence>'


def validate_file_header(file_bytes: bytes, extension: str) -> bool:
    """
    Validates file headers (magic bytes) to ensure file content matches its extension.
    """
    ext = extension.lower()
    if ext == ".pdf":
        return file_bytes.startswith(b"%PDF-")
    elif ext == ".docx":
        # DOCX is a zip file starting with PK\x03\x04
        return file_bytes.startswith(b"PK\x03\x04")
    elif ext in [".txt", ".md"]:
        # Text/markdown should be decodable as utf-8 or ascii without null bytes
        if b"\x00" in file_bytes[:1024]:
            return False
        try:
            file_bytes[:4096].decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False
    return False

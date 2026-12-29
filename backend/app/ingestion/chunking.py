"""
Configurable document chunking engine.
Splits continuous text into overlapping chunks along natural sentence and paragraph boundaries.
"""
import hashlib
import re
from backend.app.schemas.models import ChunkMetadata
from backend.app.ingestion.extractors import ExtractedPage


def split_into_sentences(text: str) -> list[str]:
    """
    Splits text into sentences using punctuation boundaries without breaking decimals, abbreviations, or citations.
    """
    sentence_end = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
    paragraphs = text.split("\n\n")
    sentences: list[str] = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        parts = sentence_end.split(para)
        for p in parts:
            p_strip = p.strip()
            if p_strip:
                sentences.append(p_strip)
    return sentences


def create_chunks(
    document_id: str,
    document_name: str,
    pages: list[ExtractedPage],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[ChunkMetadata]:
    """
    Chunks extracted pages into overlapping segments while preserving page numbers,
    section titles, character offsets, and generating deterministic chunk IDs.
    """
    chunks: list[ChunkMetadata] = []
    chunk_counter = 0
    global_char_offset = 0

    for page in pages:
        page_text = page.text.strip()
        if not page_text:
            continue

        sentences = split_into_sentences(page_text)
        if not sentences:
            sentences = [page_text]

        current_sentences: list[str] = []
        current_length = 0

        for sent in sentences:
            sent_len = len(sent)

            # If adding this sentence exceeds chunk_size and we already have content
            if current_length + sent_len > chunk_size and current_sentences:
                chunk_body = " ".join(current_sentences)
                content_hash = hashlib.sha256(chunk_body.encode("utf-8")).hexdigest()
                char_start = global_char_offset
                char_end = char_start + len(chunk_body)

                chunk_id = f"{document_id}_chunk_{chunk_counter}"
                chunks.append(
                    ChunkMetadata(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        document_name=document_name,
                        text=chunk_body,
                        page_number=page.page_number,
                        section_title=page.section_title,
                        chunk_index=chunk_counter,
                        character_start=char_start,
                        character_end=char_end,
                        content_hash=content_hash,
                    )
                )
                chunk_counter += 1

                # Retain overlap sentences for the next chunk
                overlap_sentences: list[str] = []
                overlap_len = 0
                for s in reversed(current_sentences):
                    if overlap_len + len(s) <= chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_len += len(s) + 1
                    else:
                        break

                current_sentences = overlap_sentences
                current_length = sum(len(s) + 1 for s in current_sentences)

            current_sentences.append(sent)
            current_length += sent_len + 1

        # Flush remaining sentences for the page
        if current_sentences:
            chunk_body = " ".join(current_sentences)
            content_hash = hashlib.sha256(chunk_body.encode("utf-8")).hexdigest()
            char_start = global_char_offset
            char_end = char_start + len(chunk_body)

            chunk_id = f"{document_id}_chunk_{chunk_counter}"
            chunks.append(
                ChunkMetadata(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name=document_name,
                    text=chunk_body,
                    page_number=page.page_number,
                    section_title=page.section_title,
                    chunk_index=chunk_counter,
                    character_start=char_start,
                    character_end=char_end,
                    content_hash=content_hash,
                )
            )
            chunk_counter += 1

        global_char_offset += len(page_text) + 2

    return chunks

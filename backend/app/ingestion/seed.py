"""
Seed utility for populating EvidenceGuard with curated reference corpora.
Allows instant zero-setup demonstration of retrieval, claim verification, and hallucination detection.
"""
from pathlib import Path
from sqlalchemy.orm import Session
from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.core.security import generate_storage_key
from backend.app.database.models import DocumentModel, ChunkModel
from backend.app.ingestion.validation import validate_upload
from backend.app.ingestion.extractors import extract_document
from backend.app.ingestion.chunking import create_chunks
from backend.app.retrieval.embeddings import embedding_engine
from backend.app.retrieval.vector_store import vector_store


def seed_sample_corpora(db: Session, force: bool = False) -> list[str]:
    """
    Scans data/sample/ for reference corpora and indexes them if not already indexed.
    Returns list of newly indexed document filenames.
    """
    sample_dir = settings.DATA_DIR / "sample"
    if not sample_dir.exists():
        logger.warning(f"Sample directory not found: {sample_dir}")
        return []

    sample_files = sorted(list(sample_dir.glob("*.txt")) + list(sample_dir.glob("*.md")) + list(sample_dir.glob("*.pdf")))
    indexed_names: list[str] = []

    for file_path in sample_files:
        try:
            content_bytes = file_path.read_bytes()
            clean_name, ext, content_hash = validate_upload(file_path.name, content_bytes)

            existing = db.query(DocumentModel).filter(DocumentModel.content_hash == content_hash).first()
            if existing and not force:
                logger.debug(f"Sample corpus '{clean_name}' already indexed.")
                continue

            doc_id, disk_filename = generate_storage_key(clean_name)
            save_path = settings.UPLOADS_DIR / disk_filename
            save_path.write_bytes(content_bytes)

            extraction = extract_document(clean_name, content_bytes)
            chunks = create_chunks(
                document_id=doc_id,
                document_name=clean_name,
                pages=extraction.pages,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
            )

            if not chunks:
                logger.warning(f"No chunks extracted from '{clean_name}'.")
                continue

            doc_record = DocumentModel(
                id=doc_id,
                filename=clean_name,
                file_type=ext,
                file_size_bytes=len(content_bytes),
                page_count=extraction.page_count,
                chunk_count=len(chunks),
                content_hash=content_hash,
                status="indexed",
            )
            db.add(doc_record)

            chunk_records = [
                ChunkModel(
                    id=c.chunk_id,
                    document_id=doc_id,
                    document_name=clean_name,
                    text=c.text,
                    page_number=c.page_number,
                    section_title=c.section_title,
                    chunk_index=c.chunk_index,
                    character_start=c.character_start,
                    character_end=c.character_end,
                    content_hash=c.content_hash,
                )
                for c in chunks
            ]
            db.add_all(chunk_records)
            db.commit()

            # Encode and add to FAISS
            chunk_texts = [c.text for c in chunks]
            chunk_ids = [c.chunk_id for c in chunks]
            doc_ids = [doc_id for _ in chunks]

            embeddings = embedding_engine.encode(chunk_texts, normalize=True)
            vector_store.add(chunk_ids, doc_ids, embeddings)

            indexed_names.append(clean_name)
            logger.info(f"Seeded document '{clean_name}' ({len(chunks)} chunks) into index.")

        except Exception as e:
            logger.error(f"Error seeding sample document '{file_path.name}': {e}")
            db.rollback()

    return indexed_names

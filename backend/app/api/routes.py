"""
FastAPI REST API routes for EvidenceGuard.
Handles document lifecycle, grounded query processing, verification, and baseline comparison.
"""
import time
import uuid
import json
from pathlib import Path
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import func

from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.core.security import generate_storage_key
from backend.app.database.db import get_db
from backend.app.database.models import DocumentModel, ChunkModel, QueryAuditModel
from backend.app.schemas.models import (
    DocumentMetadata,
    ChunkMetadata,
    QueryRequest,
    QueryResponse,
    HealthResponse,
    BaselineComparisonResponse,
    LatencyBreakdown,
    ClaimItem,
)
from backend.app.ingestion.validation import validate_upload, DocumentValidationError
from backend.app.ingestion.extractors import extract_document
from backend.app.ingestion.chunking import create_chunks
from backend.app.retrieval.embeddings import embedding_engine
from backend.app.retrieval.vector_store import vector_store
from backend.app.retrieval.dense_retriever import retriever
from backend.app.generation.answer_service import answer_service
from backend.app.verification.claim_segmenter import segment_into_atomic_claims
from backend.app.verification.evidence_matcher import match_claims_to_evidence
from backend.app.verification.nli_verifier import nli_verifier
from backend.app.verification.abstention import abstention_engine
from backend.app.ingestion.seed import seed_sample_corpora

router = APIRouter(prefix="/api", tags=["EvidenceGuard"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)):
    """Safe health check endpoint returning application status, storage size, and active models."""
    doc_count = db.query(func.count(DocumentModel.id)).scalar() or 0
    chunk_count = db.query(func.count(ChunkModel.id)).scalar() or 0

    # Calculate storage size
    storage_size = 0
    if settings.STORAGE_DIR.exists():
        storage_size = sum(f.stat().st_size for f in settings.STORAGE_DIR.rglob("*") if f.is_file())

    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        environment=settings.APP_ENV,
        embedding_model="fallback_hash" if embedding_engine.using_fallback else settings.EMBEDDING_MODEL,
        generation_provider=settings.GENERATION_PROVIDER,
        verifier_mode="nli_neural" if nli_verifier.is_loaded else "fallback_heuristic",
        indexed_documents_count=doc_count,
        indexed_chunks_count=chunk_count,
        storage_size_bytes=storage_size,
    )


@router.get("/config")
def get_public_config():
    """Returns safe, non-sensitive configuration parameters for the UI."""
    return {
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "allowed_extensions": settings.ALLOWED_EXTENSIONS,
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
        "top_k": settings.TOP_K,
        "generation_provider": settings.GENERATION_PROVIDER,
        "embedding_model": "fallback_hash" if embedding_engine.using_fallback else settings.EMBEDDING_MODEL,
        "verifier_mode": "nli_neural" if nli_verifier.is_loaded else "fallback_heuristic",
        "abstention_enabled": settings.ENABLE_ABSTENTION,
        "abstention_support_threshold": settings.ABSTENTION_SUPPORT_THRESHOLD,
    }


@router.post("/documents/upload", response_model=list[DocumentMetadata], status_code=status.HTTP_201_CREATED)
async def upload_documents(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    """
    Ingests and indexes one or more documents.
    Extracts text, creates chunks, computes embeddings, and updates vector store and metadata DB.
    """
    results: list[DocumentMetadata] = []

    for file in files:
        original_name = file.filename or "unnamed"
        content_bytes = await file.read()

        try:
            # 1. Validation & sanitization
            clean_name, ext, content_hash = validate_upload(original_name, content_bytes)

            # 2. Check for duplicate content
            existing = db.query(DocumentModel).filter(DocumentModel.content_hash == content_hash).first()
            if existing:
                results.append(
                    DocumentMetadata(
                        document_id=existing.id,
                        filename=existing.filename,
                        file_type=existing.file_type,
                        file_size_bytes=existing.file_size_bytes,
                        page_count=existing.page_count,
                        chunk_count=existing.chunk_count,
                        content_hash=existing.content_hash,
                        upload_timestamp=existing.upload_timestamp.isoformat(),
                        status="indexed",
                        error_message="Document already indexed (duplicate content hash).",
                    )
                )
                continue

            doc_id, disk_filename = generate_storage_key(clean_name)
            save_path = settings.UPLOADS_DIR / disk_filename
            with open(save_path, "wb") as f:
                f.write(content_bytes)

            # 3. Extraction
            extraction = extract_document(clean_name, content_bytes)

            # 4. Chunking
            chunks = create_chunks(
                document_id=doc_id,
                document_name=clean_name,
                pages=extraction.pages,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
            )

            if not chunks:
                raise DocumentValidationError("No text chunks could be extracted from the document.")

            # 5. Database persistence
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

            # 6. Embedding & FAISS indexing
            chunk_texts = [c.text for c in chunks]
            chunk_ids = [c.chunk_id for c in chunks]
            doc_ids = [doc_id for _ in chunks]

            embeddings = embedding_engine.encode(chunk_texts, normalize=True)
            vector_store.add(chunk_ids, doc_ids, embeddings)

            results.append(
                DocumentMetadata(
                    document_id=doc_id,
                    filename=clean_name,
                    file_type=ext,
                    file_size_bytes=len(content_bytes),
                    page_count=extraction.page_count,
                    chunk_count=len(chunks),
                    content_hash=content_hash,
                    upload_timestamp=doc_record.upload_timestamp.isoformat(),
                    status="indexed",
                )
            )
            logger.info(f"Successfully indexed document '{clean_name}' ({doc_id}) with {len(chunks)} chunks.")

        except DocumentValidationError as ve:
            logger.warning(f"Validation failure for '{original_name}': {ve}")
            results.append(
                DocumentMetadata(
                    document_id=str(uuid.uuid4()),
                    filename=original_name,
                    file_type=Path(original_name).suffix,
                    file_size_bytes=len(content_bytes),
                    page_count=0,
                    chunk_count=0,
                    content_hash="",
                    upload_timestamp="",
                    status="failed",
                    error_message=str(ve),
                )
            )
        except Exception as e:
            logger.error(f"Unexpected error processing '{original_name}': {e}")
            db.rollback()
            results.append(
                DocumentMetadata(
                    document_id=str(uuid.uuid4()),
                    filename=original_name,
                    file_type=Path(original_name).suffix,
                    file_size_bytes=len(content_bytes),
                    page_count=0,
                    chunk_count=0,
                    content_hash="",
                    upload_timestamp="",
                    status="failed",
                    error_message=f"Internal extraction error: {str(e)}",
                )
            )

    return results


@router.post("/documents/seed")
def seed_sample_documents(db: Session = Depends(get_db)):
    """Seeds the index with curated reference corpora from data/sample/."""
    seeded = seed_sample_corpora(db)
    return {"message": f"Successfully processed sample corpora. {len(seeded)} new documents indexed.", "seeded_files": seeded}


@router.get("/documents", response_model=list[DocumentMetadata])
def list_documents(db: Session = Depends(get_db)):
    """Lists all indexed documents and their metadata."""
    docs = db.query(DocumentModel).order_by(DocumentModel.upload_timestamp.desc()).all()
    return [
        DocumentMetadata(
            document_id=d.id,
            filename=d.filename,
            file_type=d.file_type,
            file_size_bytes=d.file_size_bytes,
            page_count=d.page_count,
            chunk_count=d.chunk_count,
            content_hash=d.content_hash,
            upload_timestamp=d.upload_timestamp.isoformat(),
            status=d.status,
            error_message=d.error_message,
        )
        for d in docs
    ]


@router.get("/documents/{document_id}")
def get_document_details(document_id: str, db: Session = Depends(get_db)):
    """Retrieves metadata and chunks for a specific document."""
    doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    chunks = db.query(ChunkModel).filter(ChunkModel.document_id == document_id).order_by(ChunkModel.chunk_index).all()

    return {
        "document": DocumentMetadata(
            document_id=doc.id,
            filename=doc.filename,
            file_type=doc.file_type,
            file_size_bytes=doc.file_size_bytes,
            page_count=doc.page_count,
            chunk_count=doc.chunk_count,
            content_hash=doc.content_hash,
            upload_timestamp=doc.upload_timestamp.isoformat(),
            status=doc.status,
            error_message=doc.error_message,
        ),
        "chunks": [
            ChunkMetadata(
                chunk_id=c.id,
                document_id=c.document_id,
                document_name=c.document_name,
                text=c.text,
                page_number=c.page_number,
                section_title=c.section_title,
                chunk_index=c.chunk_index,
                character_start=c.character_start,
                character_end=c.character_end,
                content_hash=c.content_hash,
            )
            for c in chunks
        ],
    }


@router.delete("/documents/{document_id}")
def delete_document(document_id: str, db: Session = Depends(get_db)):
    """Deletes a document, its database chunks, and removes vector embeddings from FAISS index."""
    doc = db.query(DocumentModel).filter(DocumentModel.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    # 1. Remove from vector index
    deleted_vectors = vector_store.delete_document(document_id)

    # 2. Remove file from storage
    matching_files = list(settings.UPLOADS_DIR.glob(f"{document_id}_*"))
    for mf in matching_files:
        try:
            mf.unlink()
        except Exception as e:
            logger.warning(f"Failed to unlink file {mf}: {e}")

    # 3. Delete from database (cascade deletes chunks)
    db.delete(doc)
    db.commit()

    logger.info(f"Deleted document '{doc.filename}' ({document_id}) and {deleted_vectors} vector index entries.")
    return {"message": f"Document '{doc.filename}' successfully deleted.", "deleted_chunks": deleted_vectors}


@router.post("/query", response_model=QueryResponse)
async def query_pipeline(req: QueryRequest, db: Session = Depends(get_db)):
    """
    Full EvidenceGuard end-to-end pipeline:
    Retrieval -> Grounded Generation -> Claim Segmentation -> Evidence Matching -> Claim Verification -> Abstention Policy
    """
    total_start = time.perf_counter()

    # 1. Retrieval
    t_ret0 = time.perf_counter()
    evidence = retriever.retrieve(req.question, db, top_k=req.top_k)
    ret_latency = (time.perf_counter() - t_ret0) * 1000.0

    # 2. Answer Generation
    (
        raw_answer,
        cand_claims,
        is_insufficient,
        gen_warnings,
        gen_mode,
        gen_latency,
    ) = await answer_service.generate(req.question, evidence, provider_name=req.provider)

    # 3. Claim Segmentation & Evidence Matching
    t_ver0 = time.perf_counter()
    claims: list[ClaimItem] = []
    ver_mode = "nli_neural" if nli_verifier.is_loaded else "fallback_heuristic"

    if req.verification_enabled:
        segmented_claims = segment_into_atomic_claims(raw_answer)
        matched_pairs = match_claims_to_evidence(segmented_claims, evidence)
        claims = nli_verifier.verify_all(matched_pairs)

    ver_latency = (time.perf_counter() - t_ver0) * 1000.0

    # 4. Abstention Policy Evaluation
    final_answer = raw_answer
    all_warnings = list(gen_warnings)
    abstention_info = None

    if req.abstention_enabled:
        abstention_info, abs_warnings, final_answer = abstention_engine.evaluate_policy(
            raw_answer=raw_answer,
            claims=claims,
            evidence_list=evidence,
            is_generation_insufficient=is_insufficient,
        )
        all_warnings.extend(abs_warnings)
    else:
        from backend.app.schemas.models import AbstentionInfo
        abstention_info = AbstentionInfo(is_abstained=False, reason=None, policy_triggered=None)

    total_latency = (time.perf_counter() - total_start) * 1000.0
    latency = LatencyBreakdown(
        retrieval_ms=round(ret_latency, 2),
        generation_ms=round(gen_latency, 2),
        verification_ms=round(ver_latency, 2),
        total_ms=round(total_latency, 2),
    )

    # 5. Audit Logging to Database
    try:
        audit = QueryAuditModel(
            id=str(uuid.uuid4()),
            question=req.question,
            answer=final_answer,
            claims_json=json.dumps([c.model_dump() for c in claims]),
            evidence_json=json.dumps([e.model_dump() for e in evidence]),
            is_abstained=abstention_info.is_abstained,
            abstention_reason=abstention_info.reason,
            generation_mode=gen_mode,
            verifier_mode=ver_mode,
            total_latency_ms=round(total_latency, 2),
        )
        db.add(audit)
        db.commit()
    except Exception as e:
        logger.warning(f"Could not persist query audit: {e}")

    return QueryResponse(
        question=req.question,
        answer=final_answer,
        claims=claims,
        evidence=evidence,
        abstention=abstention_info,
        warnings=all_warnings,
        generation_mode=gen_mode,
        verifier_mode=ver_mode,
        latency=latency,
    )


@router.post("/compare", response_model=BaselineComparisonResponse)
async def compare_baseline(req: QueryRequest, db: Session = Depends(get_db)):
    """
    Executes a side-by-side comparison between Conventional RAG (unverified baseline)
    and Verified EvidenceGuard on the identical question and retrieved context.
    """
    # 1. Retrieval
    evidence = retriever.retrieve(req.question, db, top_k=req.top_k)

    # 2. Baseline generation (Condition B: Conventional RAG)
    t_b0 = time.perf_counter()
    (
        baseline_answer,
        _,
        _,
        b_warnings,
        _,
        _,
    ) = await answer_service.generate(req.question, evidence, provider_name=req.provider)
    b_latency = (time.perf_counter() - t_b0) * 1000.0

    # 3. Verified generation (Condition D: Full EvidenceGuard)
    t_v0 = time.perf_counter()
    segmented_claims = segment_into_atomic_claims(baseline_answer)
    matched_pairs = match_claims_to_evidence(segmented_claims, evidence)
    claims = nli_verifier.verify_all(matched_pairs)

    abstention_info, abs_warnings, verified_answer = abstention_engine.evaluate_policy(
        raw_answer=baseline_answer,
        claims=claims,
        evidence_list=evidence,
        is_generation_insufficient=False,
    )
    v_latency = (time.perf_counter() - t_v0) * 1000.0

    return BaselineComparisonResponse(
        question=req.question,
        baseline_answer=baseline_answer,
        verified_answer=verified_answer,
        claims=claims,
        evidence=evidence,
        abstention=abstention_info,
        warnings=b_warnings + abs_warnings,
        baseline_latency_ms=round(b_latency, 2),
        verified_latency_ms=round(b_latency + v_latency, 2),
    )

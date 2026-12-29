"""
Dense neural retriever for EvidenceGuard.
Executes similarity search in vector index, fetches chunk records, and formats structured Evidence objects.
"""
from sqlalchemy.orm import Session
from backend.app.core.config import settings
from backend.app.schemas.models import EvidenceRecord
from backend.app.retrieval.embeddings import embedding_engine
from backend.app.retrieval.vector_store import vector_store
from backend.app.database.models import ChunkModel


class DenseRetriever:
    def __init__(self):
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        db: Session,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[EvidenceRecord]:
        """
        Retrieves top-k evidence passages for a user query.
        Returns ordered list of EvidenceRecord instances labeled E1, E2, ... En.
        """
        k = top_k or settings.TOP_K
        threshold = min_score if min_score is not None else settings.SIMILARITY_THRESHOLD

        if not query or not query.strip():
            return []

        # 1. Embed query
        query_vec = self.embedding_engine.encode(query, normalize=True)[0]

        # 2. Vector search in FAISS
        raw_matches = self.vector_store.search(query_vec, top_k=k)
        if not raw_matches:
            return []

        chunk_ids = [m[0] for m in raw_matches]
        scores_by_id = {m[0]: m[1] for m in raw_matches}

        # 3. Fetch chunk details from SQLite database
        chunks = db.query(ChunkModel).filter(ChunkModel.id.in_(chunk_ids)).all()
        chunks_by_id = {c.id: c for c in chunks}

        # 4. Construct structured Evidence records in retrieval score order
        evidence_records: list[EvidenceRecord] = []
        seen_texts: set[str] = set()

        idx = 1
        for chunk_id in chunk_ids:
            chunk = chunks_by_id.get(chunk_id)
            if not chunk:
                continue

            score = scores_by_id.get(chunk_id, 0.0)
            # Filter below threshold if strict thresholding is enabled
            if threshold > 0 and score < threshold:
                continue

            # Deduplicate exact text passages
            normalized_snippet = chunk.text.strip().lower()[:120]
            if normalized_snippet in seen_texts:
                continue
            seen_texts.add(normalized_snippet)

            evidence_records.append(
                EvidenceRecord(
                    evidence_id=f"E{idx}",
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    chunk_id=chunk.id,
                    page_number=chunk.page_number,
                    section_title=chunk.section_title,
                    text=chunk.text,
                    retrieval_score=round(float(score), 4),
                )
            )
            idx += 1

        return evidence_records


retriever = DenseRetriever()

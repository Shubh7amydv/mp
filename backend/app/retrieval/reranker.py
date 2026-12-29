"""
Optional reranker and hybrid lexical-dense rank fusion module for EvidenceGuard.
Implements Reciprocal Rank Fusion (RRF) between dense semantic scores and lexical keyword matches.
"""
import re
from backend.app.schemas.models import EvidenceRecord


def compute_lexical_overlap(query: str, text: str) -> float:
    """Computes basic normalized word token overlap between query and passage."""
    q_tokens = set(re.findall(r"\b\w{3,}\b", query.lower()))
    if not q_tokens:
        return 0.0
    t_tokens = set(re.findall(r"\b\w{3,}\b", text.lower()))
    intersection = q_tokens.intersection(t_tokens)
    return len(intersection) / len(q_tokens)


def reciprocal_rank_fusion(
    evidence_list: list[EvidenceRecord],
    query: str,
    rrf_k: int = 60,
    dense_weight: float = 0.7,
    lexical_weight: float = 0.3,
) -> list[EvidenceRecord]:
    """
    Applies Reciprocal Rank Fusion (RRF) combining dense retrieval rank with lexical overlap.
    """
    if len(evidence_list) <= 1:
        return evidence_list

    # Dense ranks: 1, 2, ...
    dense_ranks = {rec.chunk_id: rank for rank, rec in enumerate(evidence_list, start=1)}

    # Lexical ranks: sort by overlap
    lexical_sorted = sorted(
        evidence_list,
        key=lambda r: compute_lexical_overlap(query, r.text),
        reverse=True,
    )
    lexical_ranks = {rec.chunk_id: rank for rank, rec in enumerate(lexical_sorted, start=1)}

    fused_scores = {}
    for rec in evidence_list:
        cid = rec.chunk_id
        d_score = 1.0 / (rrf_k + dense_ranks[cid])
        l_score = 1.0 / (rrf_k + lexical_ranks[cid])
        fused_scores[cid] = (dense_weight * d_score) + (lexical_weight * l_score)

    sorted_records = sorted(evidence_list, key=lambda r: fused_scores[r.chunk_id], reverse=True)

    # Re-assign evidence IDs based on final reranked order
    reranked: list[EvidenceRecord] = []
    for idx, rec in enumerate(sorted_records, start=1):
        reranked.append(
            EvidenceRecord(
                evidence_id=f"E{idx}",
                document_id=rec.document_id,
                document_name=rec.document_name,
                chunk_id=rec.chunk_id,
                page_number=rec.page_number,
                section_title=rec.section_title,
                text=rec.text,
                retrieval_score=round(fused_scores[rec.chunk_id], 4),
            )
        )
    return reranked

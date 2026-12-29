"""
Unit tests for claim segmentation, evidence matching, verification, and abstention policies.
"""
from backend.app.schemas.models import EvidenceRecord, ClaimItem
from backend.app.verification.claim_segmenter import segment_into_atomic_claims, extract_citations
from backend.app.verification.evidence_matcher import match_claims_to_evidence
from backend.app.verification.fallback_verifier import verify_claim_fallback
from backend.app.verification.abstention import AbstentionEngine


def test_extract_citations():
    text = "The oncology trial enrolled 120 patients [E1] across 8 sites [E2, E3]."
    citations = extract_citations(text)
    assert citations == ["E1", "E2", "E3"]


def test_segment_into_atomic_claims():
    answer = (
        "Based on the provided documents, the company achieved total revenue of $12.4 million in Q3 [E1]. "
        "Furthermore, operating margins expanded to 24% while debt was reduced by $3 million [E2]."
    )
    claims = segment_into_atomic_claims(answer)
    assert len(claims) >= 2
    assert "12.4 million" in claims[0].text
    assert "Based on the provided documents" not in claims[0].text
    assert "E1" in claims[0].cited_evidence_ids


def test_fallback_verifier_supported():
    from backend.app.verification.claim_segmenter import SegmentedClaim
    claim = SegmentedClaim(claim_id="C1", text="The trial enrolled 120 patients in Phase 2.", cited_evidence_ids=["E1"])
    ev = EvidenceRecord(
        evidence_id="E1",
        document_id="doc-1",
        document_name="trial.txt",
        chunk_id="c-1",
        text="In the multicenter Phase 2 clinical study, the trial enrolled 120 patients.",
        retrieval_score=0.88,
    )
    result = verify_claim_fallback(claim, [ev])
    assert result.label == "SUPPORTED"
    assert result.requires_review is False


def test_fallback_verifier_contradiction():
    from backend.app.verification.claim_segmenter import SegmentedClaim
    claim = SegmentedClaim(claim_id="C2", text="Company revenue decreased by 15 percent.", cited_evidence_ids=["E1"])
    ev = EvidenceRecord(
        evidence_id="E1",
        document_id="doc-1",
        document_name="fin.txt",
        chunk_id="c-1",
        text="Company quarterly revenue increased by 15 percent year over year.",
        retrieval_score=0.85,
    )
    result = verify_claim_fallback(claim, [ev])
    assert result.label == "CONTRADICTED"
    assert result.requires_review is True


def test_fallback_verifier_insufficient():
    from backend.app.verification.claim_segmenter import SegmentedClaim
    claim = SegmentedClaim(claim_id="C3", text="The CEO announced a new manufacturing facility in Tokyo.", cited_evidence_ids=["E1"])
    ev = EvidenceRecord(
        evidence_id="E1",
        document_id="doc-1",
        document_name="fin.txt",
        chunk_id="c-1",
        text="The corporate headquarters is located in California with regional offices in London.",
        retrieval_score=0.45,
    )
    result = verify_claim_fallback(claim, [ev])
    assert result.label == "INSUFFICIENT_EVIDENCE"
    assert result.requires_review is True


def test_abstention_engine_low_support():
    engine = AbstentionEngine()
    engine.support_threshold = 0.50

    claims = [
        ClaimItem(claim_id="C1", claim_text="Claim A", label="SUPPORTED", explanation="", requires_review=False),
        ClaimItem(claim_id="C2", claim_text="Claim B", label="INSUFFICIENT_EVIDENCE", explanation="", requires_review=True),
        ClaimItem(claim_id="C3", claim_text="Claim C", label="INSUFFICIENT_EVIDENCE", explanation="", requires_review=True),
    ]
    ev = [EvidenceRecord(evidence_id="E1", document_id="d1", document_name="doc.txt", chunk_id="c1", text="text", retrieval_score=0.75)]

    info, warnings, final_ans = engine.evaluate_policy(
        raw_answer="Candidate answer text.",
        claims=claims,
        evidence_list=ev,
    )
    assert info.is_abstained is True
    assert info.policy_triggered == "low_support_ratio"
    assert "insufficient" in final_ans.lower()


def test_abstention_engine_contradiction():
    engine = AbstentionEngine()
    claims = [
        ClaimItem(claim_id="C1", claim_text="Claim A", label="CONTRADICTED", explanation="", requires_review=True),
    ]
    ev = [EvidenceRecord(evidence_id="E1", document_id="d1", document_name="doc.txt", chunk_id="c1", text="text", retrieval_score=0.80)]

    info, warnings, final_ans = engine.evaluate_policy(
        raw_answer="Candidate answer text.",
        claims=claims,
        evidence_list=ev,
    )
    assert info.is_abstained is True
    assert info.policy_triggered == "contradiction_detected"

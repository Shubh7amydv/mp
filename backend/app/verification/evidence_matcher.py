"""
Evidence association module for EvidenceGuard.
Maps segmented claims to candidate evidence records via explicit citations and semantic passage alignment.
"""
import re
from backend.app.schemas.models import EvidenceRecord
from backend.app.verification.claim_segmenter import SegmentedClaim


def compute_token_overlap(claim_text: str, evidence_text: str) -> float:
    """Computes Jaccard/overlap similarity of content words between claim and passage."""
    c_tokens = set(re.findall(r"\b\w{3,}\b", claim_text.lower()))
    if not c_tokens:
        return 0.0
    e_tokens = set(re.findall(r"\b\w{3,}\b", evidence_text.lower()))
    intersection = c_tokens.intersection(e_tokens)
    return len(intersection) / len(c_tokens)


def match_claims_to_evidence(
    claims: list[SegmentedClaim], evidence_list: list[EvidenceRecord]
) -> list[tuple[SegmentedClaim, list[EvidenceRecord]]]:
    """
    Associates each claim with candidate evidence passages.
    Prioritizes explicitly cited passages [E#], augmented by high-overlap passages.
    """
    if not evidence_list:
        return [(c, []) for c in claims]

    ev_by_id = {ev.evidence_id: ev for ev in evidence_list}
    matched_pairs: list[tuple[SegmentedClaim, list[EvidenceRecord]]] = []

    for claim in claims:
        candidate_evidence: list[EvidenceRecord] = []

        # 1. Include explicitly cited evidence IDs
        for cited_id in claim.cited_evidence_ids:
            if cited_id in ev_by_id:
                candidate_evidence.append(ev_by_id[cited_id])

        # 2. If no valid citations or only one, also find highest overlap passage
        best_overlap = 0.0
        best_ev = None
        for ev in evidence_list:
            if ev in candidate_evidence:
                continue
            overlap = compute_token_overlap(claim.text, ev.text)
            if overlap > best_overlap:
                best_overlap = overlap
                best_ev = ev

        # Add best semantic match if overlap is meaningful (> 0.25)
        if best_ev and (best_overlap >= 0.25 or not candidate_evidence):
            candidate_evidence.append(best_ev)

        # Fallback to top-1 evidence if no candidate was found at all
        if not candidate_evidence and evidence_list:
            candidate_evidence.append(evidence_list[0])

        matched_pairs.append((claim, candidate_evidence))

    return matched_pairs

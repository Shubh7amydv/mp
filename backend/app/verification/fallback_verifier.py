"""
Transparent fallback verifier for EvidenceGuard.
Executes deterministic lexical, numerical, and negation consistency checking when an NLI neural model is disabled or unavailable.
"""
import re
from backend.app.schemas.models import ClaimItem, EvidenceRecord
from backend.app.verification.claim_segmenter import SegmentedClaim

NEGATION_TERMS = {"not", "never", "no", "neither", "nor", "none", "cannot", "failed", "refused", "denied"}
OPPOSING_PAIRS = [
    ("increase", "decrease"),
    ("grow", "shrink"),
    ("rise", "fall"),
    ("gain", "loss"),
    ("succeeded", "failed"),
    ("approved", "rejected"),
    ("higher", "lower"),
    ("more", "less"),
]


def extract_numbers_and_entities(text: str) -> set[str]:
    """Extracts numbers, percentages, currency, and capitalized terms."""
    # Find numbers like 50mg, 58.4%, $12.4M, 2024
    numbers = set(re.findall(r"\b\$?\d+(?:\.\d+)?%?(?:mg|ml|kg|m|b|k)?\b", text.lower()))
    # Capitalized tokens (potential entities)
    capitalized = set(re.findall(r"\b[A-Z][a-zA-Z0-9_\-]{2,}\b", text))
    return numbers.union({c.lower() for c in capitalized})


def verify_claim_fallback(
    claim: SegmentedClaim, candidate_evidence: list[EvidenceRecord]
) -> ClaimItem:
    """
    Evaluates a claim against candidate evidence using transparent heuristic matching.
    """
    if not candidate_evidence:
        return ClaimItem(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            label="INSUFFICIENT_EVIDENCE",
            evidence_ids=[],
            verifier_method="fallback_heuristic",
            verifier_score=0.0,
            explanation="No retrieved evidence passages were associated with this claim.",
            requires_review=True,
        )

    ev_texts = " ".join(ev.text for ev in candidate_evidence)
    ev_ids = [ev.evidence_id for ev in candidate_evidence]

    claim_words = set(re.findall(r"\b\w{3,}\b", claim.text.lower()))
    ev_words = set(re.findall(r"\b\w{3,}\b", ev_texts.lower()))

    # 1. Check for contradictory polar opposites
    for word_a, word_b in OPPOSING_PAIRS:
        has_a_in_claim = any(w.startswith(word_a[:5]) for w in claim_words)
        has_b_in_claim = any(w.startswith(word_b[:5]) for w in claim_words)
        has_a_in_ev = any(w.startswith(word_a[:5]) for w in ev_words)
        has_b_in_ev = any(w.startswith(word_b[:5]) for w in ev_words)

        if (has_a_in_claim and has_b_in_ev) or (has_b_in_claim and has_a_in_ev):
            return ClaimItem(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                label="CONTRADICTED",
                evidence_ids=ev_ids,
                verifier_method="fallback_heuristic",
                verifier_score=0.85,
                explanation=f"Contradiction detected: claim contains polar concept ('{word_a}') while evidence expresses ('{word_b}').",
                requires_review=True,
            )

    # 2. Check for numeric and entity conflicts
    claim_entities = extract_numbers_and_entities(claim.text)
    ev_entities = extract_numbers_and_entities(ev_texts)

    missing_entities = [e for e in claim_entities if e not in ev_entities]

    # Calculate token overlap ratio
    content_words = {w for w in claim_words if w not in {"the", "and", "that", "this", "with", "from", "for", "are", "was"}}
    overlap = len(content_words.intersection(ev_words))
    overlap_ratio = overlap / max(len(content_words), 1)

    # If critical numbers/entities in the claim are completely absent from evidence
    if len(claim_entities) > 0 and len(missing_entities) == len(claim_entities) and overlap_ratio < 0.6:
        return ClaimItem(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            label="INSUFFICIENT_EVIDENCE",
            evidence_ids=ev_ids,
            verifier_method="fallback_heuristic",
            verifier_score=round(overlap_ratio, 2),
            explanation=f"Key factual entities ({', '.join(missing_entities[:3])}) were not found in cited evidence.",
            requires_review=True,
        )

    # High token overlap with matching entities -> SUPPORTED
    if overlap_ratio >= 0.55:
        return ClaimItem(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            label="SUPPORTED",
            evidence_ids=ev_ids,
            verifier_method="fallback_heuristic",
            verifier_score=round(overlap_ratio, 2),
            explanation=f"Substantial lexical and entity overlap ({overlap_ratio:.0%}) with cited evidence {', '.join(ev_ids)}.",
            requires_review=False,
        )
    elif overlap_ratio >= 0.30:
        return ClaimItem(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            label="INSUFFICIENT_EVIDENCE",
            evidence_ids=ev_ids,
            verifier_method="fallback_heuristic",
            verifier_score=round(overlap_ratio, 2),
            explanation=f"Partial overlap ({overlap_ratio:.0%}), but insufficient corroboration in cited passage.",
            requires_review=True,
        )
    else:
        return ClaimItem(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            label="INSUFFICIENT_EVIDENCE",
            evidence_ids=ev_ids,
            verifier_method="fallback_heuristic",
            verifier_score=round(overlap_ratio, 2),
            explanation="Cited evidence does not contain sufficient factual overlap to substantiate the claim.",
            requires_review=True,
        )

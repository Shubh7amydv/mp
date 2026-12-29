"""
Claim segmentation engine for EvidenceGuard.
Decomposes answers into atomic propositions, extracts citations [E#], and filters conversational non-factual filler.
"""
import re
from typing import NamedTuple


class SegmentedClaim(NamedTuple):
    claim_id: str
    text: str
    cited_evidence_ids: list[str]


# Conversational filler phrases that do not represent factual propositions
NON_FACTUAL_PATTERNS = [
    re.compile(r"^(based on (the|our) (provided )?(documents?|passages?|text),?)\s*", re.IGNORECASE),
    re.compile(r"^(according to (the|our) (provided )?(documents?|passages?|text),?)\s*", re.IGNORECASE),
    re.compile(r"^(in summary,?|in conclusion,?|to summarize,?)\s*", re.IGNORECASE),
    re.compile(r"^(here is (what|the information),?)\s*", re.IGNORECASE),
    re.compile(r"^(the documents? (state|show|indicate) that,?)\s*", re.IGNORECASE),
]

CITATION_REGEX = re.compile(r"\[(E\d+(?:,\s*E\d+)*)\]")


def extract_citations(text: str) -> list[str]:
    """Extracts all citation identifiers like [E1], [E2] from a text string."""
    citations: list[str] = []
    matches = CITATION_REGEX.findall(text)
    for m in matches:
        parts = [p.strip() for p in m.split(",")]
        for p in parts:
            if p and p not in citations:
                citations.append(p)
    return citations


def clean_claim_text(text: str) -> str:
    """Removes citations and conversational prefixes from a claim."""
    # Remove citations
    text = CITATION_REGEX.sub("", text).strip()
    # Strip conversational prefixes
    for pat in NON_FACTUAL_PATTERNS:
        text = pat.sub("", text).strip()
    # Remove leading numbering or bullet points
    text = re.sub(r"^\s*([0-9]+\.|\-|\*)\s*", "", text).strip()
    return text


def segment_into_atomic_claims(answer: str) -> list[SegmentedClaim]:
    """
    Splits an answer into atomic factual propositions while capturing associated citations.
    """
    if not answer or not answer.strip():
        return []

    # Normalize citations placed after punctuation: e.g. "dose. [E1]" -> "dose [E1]."
    normalized_answer = re.sub(r"([.!?])\s*\[(E\d+(?:,\s*E\d+)*)\]", r" [\2]\1", answer.strip())

    # 1. Split into major sentences (only on sentence-ending punctuation followed by whitespace and capital)
    sentence_splitter = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
    raw_sentences = sentence_splitter.split(normalized_answer)

    atomic_candidates: list[tuple[str, list[str]]] = []

    for raw_sent in raw_sentences:
        sent_clean = raw_sent.strip()
        if not sent_clean:
            continue

        citations = extract_citations(sent_clean)
        text_without_citations = clean_claim_text(sent_clean)

        if len(text_without_citations) < 10:
            continue

        # 2. Clausal decomposition: split compound sentences joined by conjunctions
        # when clauses have sufficient factual substance
        clauses = re.split(r",?\s+(?:and also|furthermore|additionally|moreover|whereas|while)\s+", text_without_citations, flags=re.IGNORECASE)
        if len(clauses) > 1 and all(len(c.strip()) >= 20 for c in clauses):
            for clause in clauses:
                cl_clean = clean_claim_text(clause)
                if len(cl_clean) >= 15:
                    atomic_candidates.append((cl_clean, citations))
        else:
            atomic_candidates.append((text_without_citations, citations))

    # 3. Build SegmentedClaim objects with unique IDs
    claims: list[SegmentedClaim] = []
    for idx, (claim_text, cited_ids) in enumerate(atomic_candidates, start=1):
        # Final sanity check: ensure claim ends with proper punctuation and no stray whitespace before dots
        formatted_text = clean_claim_text(claim_text)
        formatted_text = re.sub(r"\s+([.!?])", r"\1", formatted_text).strip()
        if not formatted_text.endswith((".", "!", "?")):
            formatted_text += "."

        claims.append(
            SegmentedClaim(
                claim_id=f"C{idx}",
                text=formatted_text,
                cited_evidence_ids=cited_ids,
            )
        )

    return claims

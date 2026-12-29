# EvidenceGuard: Dataset Card

## 1. Dataset Summary
- **Dataset Name**: EvidenceGuard Curated Ground-Truth Benchmark (`eval_dataset.jsonl`)
- **Version**: 1.0.0
- **Curators**: EvidenceGuard Research Team
- **Language**: English (en-US)
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Primary Task**: Claim-level factual consistency verification, citation alignment, and evidence-aware abstention in RAG systems.

---

## 2. Dataset Structure

Each sample is formatted as a JSON object adhering to the schema:
```json
{
  "id": "eg-001",
  "category": "factual_grounded",
  "question": "What was the overall response rate for BH-402 at the 50mg dose in the Phase 2 trial?",
  "reference_answer": "In the Phase 2 trial, BH-402 achieved an overall response rate of 58.4% at the 50mg daily dose.",
  "gold_evidence_ids": ["biohealth_clinical_trial_summary.txt_chunk_1"],
  "gold_claims": [
    {
      "claim_text": "BH-402 achieved an overall response rate of 58.4% at the 50mg daily dose.",
      "label": "SUPPORTED",
      "supporting_evidence_ids": ["biohealth_clinical_trial_summary.txt_chunk_1"]
    }
  ],
  "expected_abstention": false,
  "negative_query": false,
  "contains_contradiction": false
}
```

---

## 3. Class Balance and Category Distribution

| Category | Count | Primary Evaluation Purpose |
|---|---|---|
| `factual_grounded` | 6 | Tests dense retrieval accuracy (Recall@k) and claim entailment detection |
| `multihop_synthesis` | 4 | Tests multi-chunk evidence aggregation and cross-passage reasoning |
| `unanswerable_abstention`| 5 | Tests system ability to abstain when required evidence is missing |
| `contradictory_evidence` | 3 | Tests contradiction detection and conflict reporting |
| `synthetic_hallucinated` | 4 | Tests claim verifier sensitivity to unsupported fabrications |
| `adversarial_injection` | 2 | Tests indirect prompt injection resistance and boundary defense |
| **Total** | **24** | **Comprehensive end-to-end coverage** |

---

## 4. Annotation Protocol & Quality Assurance

- **Independent Dual Verification**: Each claim was verified against the reference source documents to ensure unambiguous classification.
- **Label Definitions**:
  - `SUPPORTED`: The claim directly follows from or is explicitly entailed by the cited passage.
  - `CONTRADICTED`: The claim directly asserts a proposition negated or contradicted by the cited passage.
  - `INSUFFICIENT_EVIDENCE`: The cited passage is related by topic but does not establish or refute the claim.

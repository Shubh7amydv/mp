# EvidenceGuard: Experimental Protocol & Evaluation Methodology

## 1. Experimental Conditions

To empirically test the core research questions and hypotheses, the evaluation protocol establishes four controlled experimental conditions:

### Condition A: Retrieval Baseline
- **Description**: Isolates the dense retrieval component (`all-MiniLM-L6-v2` + FAISS).
- **Inputs**: User query $q$, candidate index of $N$ passages.
- **Outputs**: Top-$k$ retrieved chunks ($k \in \{1, 3, 5\}$) with cosine similarity scores.
- **Metrics**: Recall@k, Precision@k, Mean Reciprocal Rank (MRR), Mean Latency (ms).

### Condition B: Conventional RAG (Unverified Baseline)
- **Description**: Conventional pipeline where retrieved context is passed directly to the generator without downstream claim verification or abstention.
- **Inputs**: Query $q$ + Top-$k$ passages.
- **Outputs**: Synthesized text answer.
- **Behavior**: Will attempt to answer even when retrieved evidence is irrelevant or contradictory, accepting all generated claims without validation.
- **Metrics**: Answer Token F1 against reference, Latency (ms), Unsupported Claim Rate (fraction of claims not backed by evidence).

### Condition C: Verified RAG (Post-hoc Claim Verification)
- **Description**: Conventional RAG pipeline augmented with claim segmentation, evidence association, and NLI verification.
- **Inputs**: Generated answer from Condition B + retrieved passages.
- **Outputs**: Atomic claims segmented with verification labels (`SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`), citation links, and claim confidence scores.
- **Behavior**: Surfaces fine-grained warnings for unsupported or contradicted claims, but returns the answer unconditionally.
- **Metrics**: Verification Accuracy, Per-class Precision/Recall/F1, Confusion Matrix, Verification Latency (ms).

### Condition D: Verified RAG with Evidence-Aware Abstention (Full EvidenceGuard)
- **Description**: Full pipeline applying dynamic abstention thresholds:
  1. Low retrieval confidence ($\max \text{sim} < \tau_{\text{retrieval}}$) $\rightarrow$ Abstain.
  2. Contradiction detected $\rightarrow$ Flag discrepancy, abstain from definitive assertion.
  3. Support ratio $< \tau_{\text{support}}$ $\rightarrow$ Refuse definitive answer, state missing evidence.
- **Outputs**: Filtered answer or transparent abstention notice, citations, warnings, claim breakdown.
- **Metrics**: Answer Coverage (%), Abstention Accuracy (%), Unsupported Claim Acceptance Rate (%), End-to-end Latency (ms).

---

## 2. Formal Hypotheses Under Test

- **H1 (Unsupported Claim Reduction)**: Adding claim-level verification (Condition C/D) significantly reduces the proportion of unsupported claims presented to users compared to conventional RAG (Condition B).
- **H2 (Abstention Efficacy)**: Evidence-aware abstention (Condition D) eliminates or drastically suppresses hallucinated assertions when retrieval fails or context is contradictory, yielding higher reliability on answerable subsets at the expense of bounded coverage.
- **H3 (Latency Overhead)**: Claim segmentation and NLI inference introduce measurable computational overhead ($\Delta t$), which must remain within acceptable interactive latency bounds ($< 1500$ ms total response time).
- **H4 (Retrieval Dependency)**: Verification accuracy is bounded by retrieval recall; when relevant passages are missing from Top-$k$, claims are correctly classified as `INSUFFICIENT_EVIDENCE`.

---

## 3. Fair Comparison Safeguards

1. **Identical Retrieval & Embedding**: All conditions utilize identical chunking (size=500, overlap=80), identical embedding weights (`all-MiniLM-L6-v2`), and identical top-$k$ ($k=5$).
2. **Fixed Random Seeds**: Seed is pinned to `42` across all NumPy and PyTorch execution paths.
3. **No Ground Truth Leakage**: System does not access test set reference answers during retrieval, generation, or verification.
4. **Transparent Fallbacks**: If NLI neural inference is evaluated alongside heuristic fallback, the modes are evaluated and reported separately.

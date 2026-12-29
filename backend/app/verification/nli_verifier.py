"""
Natural Language Inference (NLI) Cross-Encoder Verifier for EvidenceGuard.
Evaluates premise-hypothesis entailment, contradiction, and neutral relationships.
"""
from typing import Literal
import numpy as np
from backend.app.schemas.models import ClaimItem, EvidenceRecord
from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.verification.claim_segmenter import SegmentedClaim
from backend.app.verification.fallback_verifier import verify_claim_fallback


class NLIVerifier:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.NLI_MODEL_NAME
        self.tokenizer = None
        self.model = None
        self.is_loaded = False
        self.id2label: dict[int, str] = {}
        self._init_nli_model()

    def _init_nli_model(self) -> None:
        """Attempts to load a lightweight NLI cross-encoder model."""
        if settings.VERIFIER_MODE == "fallback":
            logger.info("Verifier mode configured as 'fallback'. Skipping neural NLI initialization.")
            return

        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            logger.info(f"Attempting to load NLI model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.eval()

            # Inspect model config for label mapping
            if hasattr(self.model.config, "id2label") and self.model.config.id2label:
                self.id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
            else:
                # Default DeBERTa / MNLI convention: 0: contradiction, 1: entailment, 2: neutral
                self.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

            self.is_loaded = True
            logger.info(f"NLI model loaded successfully. Label mapping: {self.id2label}")
        except Exception as e:
            logger.warning(
                f"Could not load NLI model '{self.model_name}' ({e}). "
                f"System will operate using transparent fallback heuristic verifier."
            )
            self.is_loaded = False

    def verify_claim(
        self, claim: SegmentedClaim, candidate_evidence: list[EvidenceRecord]
    ) -> ClaimItem:
        """
        Verifies a single claim against associated evidence passages.
        """
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            return verify_claim_fallback(claim, candidate_evidence)

        if not candidate_evidence:
            return ClaimItem(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                label="INSUFFICIENT_EVIDENCE",
                evidence_ids=[],
                verifier_method="nli_neural",
                verifier_score=0.0,
                explanation="No evidence passages were retrieved for this claim.",
                requires_review=True,
            )

        import torch
        import re

        ev_ids = [ev.evidence_id for ev in candidate_evidence]
        hypothesis = claim.text.strip()

        # Extract constituent sentences from candidate evidence passages
        candidate_sentences: list[str] = []
        for ev in candidate_evidence:
            for s in re.split(r"(?<=[.!?])\s+", ev.text):
                s_clean = s.strip()
                if len(s_clean) >= 12:
                    candidate_sentences.append(s_clean)

        if not candidate_sentences:
            candidate_sentences = [" ".join(ev.text for ev in candidate_evidence)]

        # Score candidate sentences by simple word overlap to prioritize top matches
        h_words = set(re.findall(r"\b\w{3,}\b", hypothesis.lower()))
        def score_sent(s: str) -> float:
            sw = set(re.findall(r"\b\w{3,}\b", s.lower()))
            return len(h_words.intersection(sw)) / max(len(h_words), 1)

        candidate_sentences.sort(key=score_sent, reverse=True)
        eval_sentences = candidate_sentences[:4]  # Evaluate top-4 most relevant sentences

        try:
            pairs = [(s, hypothesis) for s in eval_sentences]
            inputs = self.tokenizer(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits.cpu().numpy()
                probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)

            # Class index mapping from self.id2label
            contra_idx = next((i for i, l in self.id2label.items() if "contra" in l), 0)
            entail_idx = next((i for i, l in self.id2label.items() if "entail" in l), 1)
            neutral_idx = next((i for i, l in self.id2label.items() if "neutral" in l), 2)

            max_contra_prob = float(np.max(probs[:, contra_idx]))
            max_entail_prob = float(np.max(probs[:, entail_idx]))
            best_entail_sent_idx = int(np.argmax(probs[:, entail_idx]))
            best_sent = eval_sentences[best_entail_sent_idx]

            # Decision policy:
            # 1. Direct contradiction if any candidate sentence has high contradiction probability
            if max_contra_prob >= 0.60:
                label: Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"] = "CONTRADICTED"
                confidence = max_contra_prob
                explanation = f"NLI cross-encoder flags contradiction ({confidence:.1%} confidence)."
                requires_review = True
            # 2. Entailment if any candidate sentence entails the claim
            elif max_entail_prob >= 0.50:
                label = "SUPPORTED"
                confidence = max_entail_prob
                explanation = f"NLI cross-encoder confirms entailment ({confidence:.1%} confidence) against evidence passage."
                requires_review = confidence < 0.65
            # 3. Otherwise insufficient evidence (neutral)
            else:
                label = "INSUFFICIENT_EVIDENCE"
                confidence = float(np.max(probs[:, neutral_idx]))
                explanation = f"Evidence does not provide sufficient entailment basis (neutral prob: {confidence:.1%})."
                requires_review = True

            return ClaimItem(
                claim_id=claim.claim_id,
                claim_text=claim.text,
                label=label,
                evidence_ids=ev_ids,
                verifier_method="nli_neural",
                verifier_score=round(confidence, 4),
                explanation=explanation,
                requires_review=requires_review,
            )
        except Exception as e:
            logger.error(f"Error during NLI inference on claim '{claim.claim_id}': {e}. Using fallback.")
            return verify_claim_fallback(claim, candidate_evidence)

    def verify_all(
        self, matched_pairs: list[tuple[SegmentedClaim, list[EvidenceRecord]]]
    ) -> list[ClaimItem]:
        """Verifies a collection of (claim, evidence) pairs."""
        return [self.verify_claim(claim, evs) for claim, evs in matched_pairs]


# Global NLI verifier instance
nli_verifier = NLIVerifier()

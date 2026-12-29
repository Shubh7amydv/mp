"""
Evidence-Aware Abstention Policy Engine for EvidenceGuard.
Determines whether to accept an answer, surface critical contradiction warnings, or abstain entirely.
"""
from backend.app.schemas.models import (
    ClaimItem,
    EvidenceRecord,
    AbstentionInfo,
)
from backend.app.core.config import settings


class AbstentionEngine:
    def __init__(self):
        self.support_threshold = settings.ABSTENTION_SUPPORT_THRESHOLD
        self.retrieval_threshold = settings.ABSTENTION_RETRIEVAL_THRESHOLD

    def evaluate_policy(
        self,
        raw_answer: str,
        claims: list[ClaimItem],
        evidence_list: list[EvidenceRecord],
        is_generation_insufficient: bool = False,
    ) -> tuple[AbstentionInfo, list[str], str]:
        """
        Evaluates system reliability criteria to decide whether to provide an answer or abstain.

        Returns:
            (AbstentionInfo, warnings, final_answer)
        """
        warnings: list[str] = []

        # 1. Retrieval Failure Check
        if not evidence_list:
            info = AbstentionInfo(
                is_abstained=True,
                reason="No documents have been indexed or no relevant evidence passages were found.",
                policy_triggered="retrieval_failure",
            )
            final_ans = "EvidenceGuard cannot answer this question because no relevant documents or evidence passages are available."
            return info, ["Zero evidence chunks retrieved."], final_ans

        max_score = max(ev.retrieval_score for ev in evidence_list)
        if max_score < self.retrieval_threshold:
            info = AbstentionInfo(
                is_abstained=True,
                reason=f"Maximum retrieval similarity score ({max_score:.2f}) is below confidence threshold ({self.retrieval_threshold:.2f}).",
                policy_triggered="retrieval_failure",
            )
            final_ans = "The indexed documents do not contain sufficiently relevant evidence to answer this question with confidence."
            return info, [f"Low retrieval score: {max_score:.2f} < {self.retrieval_threshold:.2f}"], final_ans

        # 2. Generator-declared Insufficiency
        if is_generation_insufficient:
            info = AbstentionInfo(
                is_abstained=True,
                reason="The answer generator determined that the retrieved passages do not establish the answer.",
                policy_triggered="insufficient_generation",
            )
            return info, ["Generator flagged evidence as insufficient."], raw_answer

        # 3. Contradiction Detection
        contradicted_claims = [c for c in claims if c.label == "CONTRADICTED"]
        if contradicted_claims:
            warnings.append(
                f"ALERT: {len(contradicted_claims)} claim(s) were flagged as directly CONTRADICTED by retrieved evidence."
            )
            if len(contradicted_claims) == len(claims):
                info = AbstentionInfo(
                    is_abstained=True,
                    reason="All synthesized claims were found to contradict the retrieved evidence passages.",
                    policy_triggered="contradiction_detected",
                )
                final_ans = (
                    "EvidenceGuard has abstained from providing this answer because the candidate claims "
                    "directly conflict with information in the cited source documents."
                )
                return info, warnings, final_ans

        # 4. Support Ratio Thresholding
        total_claims = len(claims)
        if total_claims == 0:
            # Answer had no factual claims extracted
            info = AbstentionInfo(
                is_abstained=False,
                reason=None,
                policy_triggered=None,
            )
            return info, warnings, raw_answer

        supported_claims = [c for c in claims if c.label == "SUPPORTED"]
        support_ratio = len(supported_claims) / total_claims

        if support_ratio < self.support_threshold:
            info = AbstentionInfo(
                is_abstained=True,
                reason=(
                    f"Claim support ratio ({support_ratio:.0%}) falls below minimum reliability "
                    f"threshold ({self.support_threshold:.0%})."
                ),
                policy_triggered="low_support_ratio",
            )
            warnings.append(
                f"Abstention triggered: only {len(supported_claims)}/{total_claims} claims ({support_ratio:.0%}) "
                f"are supported by cited evidence."
            )
            final_ans = (
                f"The available evidence is insufficient to confirm a reliable answer. "
                f"Only {support_ratio:.0%} of factual claims were corroborated by the retrieved documents."
            )
            return info, warnings, final_ans

        # 5. Normal verified answer accepted
        info = AbstentionInfo(
            is_abstained=False,
            reason=None,
            policy_triggered=None,
        )
        return info, warnings, raw_answer


abstention_engine = AbstentionEngine()

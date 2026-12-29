"""
Grounded Answer Service for EvidenceGuard.
Manages provider resolution, latency logging, and prompt execution.
"""
import time
from backend.app.schemas.models import EvidenceRecord
from backend.app.core.config import settings
from backend.app.generation.providers import (
    BaseGenerationProvider,
    ExtractiveGenerationProvider,
    OllamaGenerationProvider,
    OpenAIGenerationProvider,
)


class AnswerService:
    def __init__(self):
        self.providers: dict[str, BaseGenerationProvider] = {
            "extractive": ExtractiveGenerationProvider(),
            "ollama": OllamaGenerationProvider(),
            "openai": OpenAIGenerationProvider(),
        }

    def get_provider(self, override_name: str | None = None) -> BaseGenerationProvider:
        provider_name = override_name or settings.GENERATION_PROVIDER
        return self.providers.get(provider_name, self.providers["extractive"])

    async def generate(
        self,
        question: str,
        evidence_list: list[EvidenceRecord],
        provider_name: str | None = None,
    ) -> tuple[str, list[dict], bool, list[str], str, float]:
        """
        Executes grounded answer generation.
        Returns:
            (answer_text, candidate_claims, insufficient_evidence, warnings, active_provider_name, latency_ms)
        """
        provider = self.get_provider(provider_name)
        start_time = time.perf_counter()

        answer_text, candidate_claims, is_insufficient, warnings = await provider.generate_answer(
            question, evidence_list
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return answer_text, candidate_claims, is_insufficient, warnings, provider.name, round(elapsed_ms, 2)


answer_service = AnswerService()

"""
Modular generation providers for EvidenceGuard.
Includes deterministic extractive synthesizer, Ollama local client, and OpenAI-compatible client.
"""
from abc import ABC, abstractmethod
import json
import re
import httpx
from backend.app.schemas.models import EvidenceRecord
from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.generation.prompts import build_generation_prompt, SYSTEM_INSTRUCTION


class BaseGenerationProvider(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    async def generate_answer(
        self, question: str, evidence_list: list[EvidenceRecord]
    ) -> tuple[str, list[dict], bool, list[str]]:
        """
        Generates an evidence-grounded answer.
        Returns:
            (answer_text, candidate_claims, insufficient_evidence_flag, warnings)
        """
        pass


class ExtractiveGenerationProvider(BaseGenerationProvider):
    """
    Deterministic, zero-API fallback provider.
    Extracts high-relevance factual sentences directly from retrieved evidence passages,
    associates them with source citations [E#], and detects insufficient evidence.
    """
    @property
    def name(self) -> str:
        return "extractive_synthesizer"

    async def generate_answer(
        self, question: str, evidence_list: list[EvidenceRecord]
    ) -> tuple[str, list[dict], bool, list[str]]:
        if not evidence_list:
            return (
                "The indexed documents do not contain sufficient evidence to answer this question.",
                [],
                True,
                ["No retrieved evidence chunks found."],
            )

        q_terms = set(re.findall(r"\b\w{3,}\b", question.lower()))
        # Remove common query stopwords
        stopwords = {"what", "when", "where", "which", "who", "whom", "whose", "why", "how", "does", "did", "the", "and", "about"}
        q_terms = {t for t in q_terms if t not in stopwords}

        scored_sentences: list[tuple[float, str, str]] = []  # (score, sentence, evidence_id)

        for ev in evidence_list:
            sentences = re.split(r"(?<=[.!?])\s+", ev.text)
            for s in sentences:
                s_clean = s.strip()
                if len(s_clean) < 15:
                    continue
                s_words = set(re.findall(r"\b\w{3,}\b", s_clean.lower()))
                if not s_words:
                    continue

                overlap = len(q_terms.intersection(s_words))
                if overlap > 0:
                    score = overlap / (len(q_terms) or 1) + (ev.retrieval_score * 0.5)
                    scored_sentences.append((score, s_clean, ev.evidence_id))

        if not scored_sentences:
            return (
                "The retrieved passages do not contain sufficient evidence to establish a factual answer to this question.",
                [],
                True,
                ["Low token alignment between question terms and retrieved passages."],
            )

        # Sort sentences by relevance score descending
        scored_sentences.sort(key=lambda x: x[0], reverse=True)

        # Select top unique sentences (up to 3)
        selected_sentences: list[str] = []
        candidate_claims: list[dict] = []
        seen_texts: set[str] = set()

        for idx, (score, sent, ev_id) in enumerate(scored_sentences[:4], start=1):
            normalized = sent.lower()[:80]
            if normalized in seen_texts:
                continue
            seen_texts.add(normalized)

            formatted_sentence = f"{sent} [{ev_id}]"
            selected_sentences.append(formatted_sentence)

            candidate_claims.append({
                "claim_id": f"C{len(candidate_claims) + 1}",
                "text": sent,
                "evidence_ids": [ev_id]
            })

        answer = " ".join(selected_sentences)
        return answer, candidate_claims, False, []


class OllamaGenerationProvider(BaseGenerationProvider):
    """
    Local language model generation provider via Ollama REST API.
    """
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.OLLAMA_MODEL

    @property
    def name(self) -> str:
        return f"ollama_{self.model}"

    async def generate_answer(
        self, question: str, evidence_list: list[EvidenceRecord]
    ) -> tuple[str, list[dict], bool, list[str]]:
        prompt = build_generation_prompt(question, evidence_list)
        warnings: list[str] = []

        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                res = await client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": 0.1, "num_predict": 512},
                    },
                )
                if res.status_code == 200:
                    data = res.json()
                    answer_text = data.get("response", "").strip()
                    is_insufficient = (
                        "insufficient evidence" in answer_text.lower()
                        or "do not contain sufficient" in answer_text.lower()
                    )
                    return answer_text, [], is_insufficient, []
                else:
                    warnings.append(f"Ollama returned HTTP status {res.status_code}: {res.text[:150]}")
        except Exception as e:
            warnings.append(f"Ollama connection failed: {e}. Falling back to extractive synthesizer.")

        # Fallback to extractive if Ollama call fails
        extractive = ExtractiveGenerationProvider()
        ans, claims, insuff, fallback_warnings = await extractive.generate_answer(question, evidence_list)
        return ans, claims, insuff, warnings + fallback_warnings


class OpenAIGenerationProvider(BaseGenerationProvider):
    """
    OpenAI-compatible chat completion provider.
    """
    def __init__(self, api_key: str | None = None, model: str | None = None, base_url: str | None = None):
        self.api_key = api_key or settings.OPENAI_API_KEY
        self.model = model or settings.OPENAI_MODEL
        self.base_url = (base_url or settings.OPENAI_BASE_URL).rstrip("/")

    @property
    def name(self) -> str:
        return f"openai_{self.model}"

    async def generate_answer(
        self, question: str, evidence_list: list[EvidenceRecord]
    ) -> tuple[str, list[dict], bool, list[str]]:
        if not self.api_key:
            logger.info("No OpenAI API key configured. Routing to extractive synthesizer.")
            extractive = ExtractiveGenerationProvider()
            return await extractive.generate_answer(question, evidence_list)

        prompt = build_generation_prompt(question, evidence_list)
        warnings: list[str] = []

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 512,
            }

            async with httpx.AsyncClient(timeout=40.0) as client:
                res = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if res.status_code == 200:
                    data = res.json()
                    answer_text = data["choices"][0]["message"]["content"].strip()
                    is_insufficient = (
                        "insufficient evidence" in answer_text.lower()
                        or "do not contain sufficient" in answer_text.lower()
                    )
                    return answer_text, [], is_insufficient, []
                else:
                    warnings.append(f"OpenAI API error {res.status_code}: {res.text[:150]}")
        except Exception as e:
            warnings.append(f"OpenAI API exception: {e}. Falling back to extractive synthesizer.")

        extractive = ExtractiveGenerationProvider()
        ans, claims, insuff, fallback_warnings = await extractive.generate_answer(question, evidence_list)
        return ans, claims, insuff, warnings + fallback_warnings

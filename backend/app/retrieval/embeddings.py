"""
Embedding generator module for EvidenceGuard.
Wraps SentenceTransformer with L2 normalization and a deterministic fallback vectorizer.
"""
import numpy as np
from backend.app.core.config import settings
from backend.app.core.logging import logger


class EmbeddingEngine:
    _instance = None

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.model = None
        self.dimension = 384
        self.using_fallback = False
        self._init_model()

    def _init_model(self) -> None:
        if settings.EMBEDDING_PROVIDER == "fallback":
            logger.info(
                "Embedding provider configured as 'fallback'. "
                "Skipping neural embedding model and using deterministic hashing vectorizer."
            )
            self.using_fallback = True
            self.dimension = 384
            return

        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            # Obtain actual embedding dimension
            test_emb = self.model.encode("test", normalize_embeddings=True)
            self.dimension = int(test_emb.shape[0])
            self.using_fallback = False
            logger.info(f"Embedding model loaded successfully. Dimension: {self.dimension}")
        except Exception as e:
            logger.warning(
                f"Failed to load neural embedding model '{self.model_name}' ({e}). "
                f"Falling back to deterministic TF-IDF feature embedding."
            )
            self.using_fallback = True
            self.dimension = 384

    def encode(self, texts: list[str] | str, normalize: bool = True) -> np.ndarray:
        """
        Encodes a single string or list of strings into dense floating-point vector representations.
        Returns float32 NumPy array of shape (N, dimension).
        """
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        if not self.using_fallback and self.model is not None:
            try:
                embeddings = self.model.encode(
                    texts,
                    normalize_embeddings=normalize,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                return np.asarray(embeddings, dtype=np.float32)
            except Exception as e:
                logger.error(f"Error during neural embedding inference: {e}. Using fallback.")

        # Deterministic hashing/TF-IDF fallback vectorizer
        return self._fallback_encode(texts, normalize=normalize)

    def _fallback_encode(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """
        Deterministic, seed-consistent hashing vectorizer yielding 384-dimensional unit vectors.
        """
        import hashlib
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)

        for i, text in enumerate(texts):
            words = text.lower().split()
            if not words:
                continue
            for word in words:
                # Hash word to bucket
                h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dimension
                sign = 1.0 if (h >> 16) % 2 == 0 else -1.0
                vectors[i, idx] += sign

            if normalize:
                norm = np.linalg.norm(vectors[i])
                if norm > 1e-8:
                    vectors[i] /= norm

        return vectors


# Global singleton instance
embedding_engine = EmbeddingEngine()

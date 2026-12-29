"""
Persistent FAISS vector store with document-level deletion, rebuild, and metadata mapping.
"""
import json
from pathlib import Path
import numpy as np
import faiss
from backend.app.core.config import settings
from backend.app.core.logging import logger


class VectorStore:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index_path = settings.INDEXES_DIR / "chunks.faiss"
        self.metadata_path = settings.INDEXES_DIR / "chunks_map.json"
        self.index: faiss.IndexFlatIP | None = None
        self.chunk_ids: list[str] = []
        self.document_ids: list[str] = []
        self._init_or_load()

    def _init_or_load(self) -> None:
        """Loads existing index from disk if present, else initializes a fresh IndexFlatIP."""
        if self.index_path.exists() and self.metadata_path.exists():
            try:
                self.load()
                return
            except Exception as e:
                logger.warning(f"Could not load existing FAISS index ({e}). Initializing new index.")

        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunk_ids = []
        self.document_ids = []

    def add(self, chunk_ids: list[str], document_ids: list[str], embeddings: np.ndarray) -> None:
        """
        Adds vectors and corresponding chunk/doc IDs to the index.
        """
        if len(chunk_ids) == 0:
            return

        if embeddings.shape[0] != len(chunk_ids):
            raise ValueError(f"Mismatch: {embeddings.shape[0]} embeddings vs {len(chunk_ids)} chunk IDs.")

        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)

        # Ensure float32 contiguous array
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(vectors)
        self.chunk_ids.extend(chunk_ids)
        self.document_ids.extend(document_ids)
        self.save()

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """
        Performs nearest neighbor search using Inner Product (cosine similarity on normalized vectors).
        Returns list of (chunk_id, similarity_score).
        """
        if self.index is None or self.index.ntotal == 0 or len(self.chunk_ids) == 0:
            return []

        k = min(top_k, self.index.ntotal)
        q_vec = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)

        distances, indices = self.index.search(q_vec, k)
        results: list[tuple[str, float]] = []

        for score, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx < len(self.chunk_ids):
                results.append((self.chunk_ids[idx], float(score)))

        return results

    def delete_document(self, document_id: str) -> int:
        """
        Removes all chunks associated with a document_id and rebuilds the index.
        Returns the number of deleted chunks.
        """
        if self.index is None or self.index.ntotal == 0:
            return 0

        keep_indices = [i for i, doc_id in enumerate(self.document_ids) if doc_id != document_id]
        deleted_count = len(self.document_ids) - len(keep_indices)

        if deleted_count == 0:
            return 0

        if len(keep_indices) == 0:
            # Everything deleted
            self.clear()
            return deleted_count

        # Extract remaining vectors and rebuild
        remaining_vectors = np.zeros((len(keep_indices), self.dimension), dtype=np.float32)
        for new_idx, old_idx in enumerate(keep_indices):
            remaining_vectors[new_idx] = self.index.reconstruct(old_idx)

        new_index = faiss.IndexFlatIP(self.dimension)
        new_index.add(np.ascontiguousarray(remaining_vectors, dtype=np.float32))

        self.index = new_index
        self.chunk_ids = [self.chunk_ids[i] for i in keep_indices]
        self.document_ids = [self.document_ids[i] for i in keep_indices]
        self.save()
        return deleted_count

    def save(self) -> None:
        """Persists FAISS index binary and metadata mapping to disk."""
        settings.INDEXES_DIR.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))

        metadata = {
            "dimension": self.dimension,
            "total_records": len(self.chunk_ids),
            "chunk_ids": self.chunk_ids,
            "document_ids": self.document_ids,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def load(self) -> None:
        """Loads FAISS index binary and metadata mapping from disk."""
        if not self.index_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError("FAISS index or metadata files not found on disk.")

        self.index = faiss.read_index(str(self.index_path))
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.dimension = metadata.get("dimension", 384)
        self.chunk_ids = metadata.get("chunk_ids", [])
        self.document_ids = metadata.get("document_ids", [])
        logger.info(f"Loaded FAISS index with {self.index.ntotal} records from {self.index_path}")

    def clear(self) -> None:
        """Resets the vector index and deletes files."""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunk_ids = []
        self.document_ids = []
        if self.index_path.exists():
            self.index_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()

    def count(self) -> int:
        return self.index.ntotal if self.index is not None else 0


# Global vector store instance
vector_store = VectorStore()

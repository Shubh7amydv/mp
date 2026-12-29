"""
Unit and integration tests for embeddings and FAISS vector store.
"""
import numpy as np
import pytest
from backend.app.retrieval.embeddings import embedding_engine
from backend.app.retrieval.vector_store import VectorStore


def test_embedding_engine_dimension():
    text = "Evidence-grounded retrieval reduces unsupported hallucinations."
    emb = embedding_engine.encode(text, normalize=True)
    assert emb.shape == (1, 384)
    # Check unit vector normalization
    norm = np.linalg.norm(emb[0])
    assert pytest.approx(norm, abs=1e-3) == 1.0


def test_vector_store_add_search_delete(tmp_path):
    vs = VectorStore(dimension=384)
    vs.index_path = tmp_path / "test_chunks.faiss"
    vs.metadata_path = tmp_path / "test_chunks_map.json"
    vs.clear()

    # Generate dummy normalized embeddings
    v1 = np.zeros((1, 384), dtype=np.float32)
    v1[0, 0] = 1.0  # Unit vector along dimension 0
    v2 = np.zeros((1, 384), dtype=np.float32)
    v2[0, 1] = 1.0  # Unit vector along dimension 1

    chunks = ["chunk_docA_1", "chunk_docB_1"]
    docs = ["docA", "docB"]
    embs = np.vstack([v1, v2])

    vs.add(chunks, docs, embs)
    assert vs.count() == 2

    # Query with vector parallel to v1
    q = np.zeros(384, dtype=np.float32)
    q[0] = 1.0
    matches = vs.search(q, top_k=2)
    assert len(matches) == 2
    top_chunk, top_score = matches[0]
    assert top_chunk == "chunk_docA_1"
    assert pytest.approx(top_score, abs=1e-4) == 1.0

    # Delete docA
    deleted = vs.delete_document("docA")
    assert deleted == 1
    assert vs.count() == 1
    assert vs.chunk_ids == ["chunk_docB_1"]

    # Re-search
    matches2 = vs.search(q, top_k=2)
    assert len(matches2) == 1
    assert matches2[0][0] == "chunk_docB_1"

    # Persistence verification: reload from disk
    vs2 = VectorStore(dimension=384)
    vs2.index_path = vs.index_path
    vs2.metadata_path = vs.metadata_path
    vs2.load()
    assert vs2.count() == 1
    assert vs2.chunk_ids == ["chunk_docB_1"]

"""
Integration tests for FastAPI endpoints using TestClient.
"""
import io
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.database.db import init_db

init_db()
client = TestClient(app)


def test_api_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "indexed_documents_count" in data


def test_api_config():
    res = client.get("/api/config")
    assert res.status_code == 200
    data = res.json()
    assert "allowed_extensions" in data
    assert ".pdf" in data["allowed_extensions"]
    assert "generation_provider" in data


def test_end_to_end_document_lifecycle():
    # 1. Upload a document
    doc_content = (
        b"BioHealth clinical trial report for candidate BH-402.\n"
        b"In Phase 2 testing, BH-402 demonstrated an overall response rate of 58.4% at the 50mg daily dose.\n"
        b"The trial enrolled 120 patients across six medical centers.\n"
        b"No grade 4 toxicities were observed during the 24-week follow-up period."
    )
    files = [("files", ("bh402_trial.txt", io.BytesIO(doc_content), "text/plain"))]
    upload_res = client.post("/api/documents/upload", files=files)
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    assert len(upload_data) == 1
    doc_id = upload_data[0]["document_id"]
    assert upload_data[0]["status"] == "indexed"

    # 2. List documents
    list_res = client.get("/api/documents")
    assert list_res.status_code == 200
    docs = list_res.json()
    assert any(d["document_id"] == doc_id for d in docs)

    # 3. Ask an answerable query
    query_res = client.post(
        "/api/query",
        json={
            "question": "What was the overall response rate for BH-402 at 50mg?",
            "top_k": 3,
            "verification_enabled": True,
            "abstention_enabled": True,
        },
    )
    assert query_res.status_code == 200
    q_data = query_res.json()
    assert "58.4%" in q_data["answer"]
    assert len(q_data["evidence"]) >= 1
    assert len(q_data["claims"]) >= 1
    assert q_data["abstention"]["is_abstained"] is False
    assert any(c["label"] == "SUPPORTED" for c in q_data["claims"])

    # 4. Baseline comparison
    comp_res = client.post(
        "/api/compare",
        json={"question": "What was the response rate for BH-402 at 50mg?", "top_k": 3},
    )
    assert comp_res.status_code == 200
    comp_data = comp_res.json()
    assert "baseline_answer" in comp_data
    assert "verified_answer" in comp_data

    # 5. Ask an unanswerable query (verify abstention)
    unans_res = client.post(
        "/api/query",
        json={
            "question": "What is the capital city of Australia and its population?",
            "top_k": 3,
            "verification_enabled": True,
            "abstention_enabled": True,
        },
    )
    assert unans_res.status_code == 200
    unans_data = unans_res.json()
    assert unans_data["abstention"]["is_abstained"] is True

    # 6. Delete document
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert "deleted" in del_res.json()["message"]

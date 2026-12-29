# EvidenceGuard: Initial Environment & Execution Environment Report

## 1. Executive Summary

- **Project Title**: EvidenceGuard — An Evidence-Grounded Retrieval-Augmented Generation System with Claim-Level Hallucination Detection and Answer Verification
- **Host OS**: macOS 26.6.2 (Darwin Kernel Version 25.6.0 arm64, Apple Silicon)
- **Host Architecture**: Apple Silicon (arm64, MacBook Air, 16 GB unified memory)
- **Available Storage**: ~42 GB free disk space on `/System/Volumes/Data`
- **Execution Mode**: Standalone local workstation execution (no external paid cloud/GPU services assumed)

---

## 2. Available Runtimes and Tooling

### Python Environment
- **System Binary**: `/opt/homebrew/bin/python3` (Python 3.14.0)
- **Virtual Environment Tool**: Standard library `venv`
- **Wheel & Package Verification**: Pre-built arm64 wheels verified for key dependencies:
  - `torch` 2.14.1 (arm64 Apple Silicon)
  - `sentence-transformers` 6.2.0
  - `faiss-cpu` 1.15.1
  - `pymupdf` 2.0 (PyMuPDF)
  - `fastapi` 0.159.1, `uvicorn` 0.54.0, `pydantic` 2.14.1
  - `scikit-learn` 1.9.1, `scipy` 1.18.1, `numpy` 2.5.4

### Node.js and Frontend Tooling
- **Node.js**: v22.20.0 (`/usr/local/bin/node`)
- **Package Manager**: npm 10.9.3 (`/usr/local/bin/npm`), npx available
- **Target Frontend Stack**: React 18 / 19 + TypeScript + Vite + Tailwind CSS + Lucide Icons + lightweight charting

### Version Control
- **Git**: version 2.52.0 installed and accessible

---

## 3. Compute and Acceleration Assessment

- **Hardware Acceleration**: Apple Silicon MPS (Metal Performance Shaders) is supported by PyTorch on arm64 macOS; CPU fallback is universally supported.
- **Dedicated Cloud GPU**: None. All pipelines must execute reliably on local CPU / Apple Silicon.
- **Local Model Daemon (Ollama)**: Not currently installed as a background service. A modular LLM provider interface will support:
  1. Deterministic Extractive Grounded Generation (zero external dependencies, 100% offline).
  2. Local Ollama/Llama.cpp if configured.
  3. External LLM API (OpenAI/Anthropic/HuggingFace-compatible) via standard environment variables.
- **API Credentials**: Checked environment variables; no paid external keys are pre-configured. System must be fully demonstrable out-of-the-box without paid credentials.

---

## 4. Network and Download Constraints

- **Hugging Face Hub**: Reachable via HTTP/2 (confirmed via connectivity check).
- **PyPI**: Reachable via HTTP/2.
- **Download Strategy**:
  - Default embedding model: `sentence-transformers/all-MiniLM-L6-v2` (~80 MB, 384 dimensions, Apache 2.0).
  - NLI verification model: Lightweight NLI model (e.g., `cross-encoder/nli-deberta-v3-xsmall` or `prajjwal1/bert-tiny` / `typeform/distilbert-base-uncased-mnli` or RoBERTa/DeBERTa) with a structured, transparent lexical/semantic fallback verifier when offline or during resource constraints.
  - Safe caching in `storage/cache` or standard `~/.cache/huggingface`.

---

## 5. Existing Workspace Structure

- The workspace `/Users/saurabhyadav/mp2` was initially empty.
- Clean scaffolding is established following the required modular layout:
  - `backend/`: FastAPI application, ingestion, vector store, generation, verification, evaluation.
  - `frontend/`: React + Vite + TypeScript interactive research dashboard.
  - `data/`: Sample documents, raw benchmark data, preprocessed evaluation datasets.
  - `storage/`: Persistent vector indices, SQLite metadata database, uploaded files.
  - `experiments/`: Experiment configurations, benchmark logs, metric JSON files, plots.
  - `research/`: Verified academic bibliography (`papers.md`, `papers.csv`), dataset inventory (`datasets.md`).
  - `docs/`: System documentation, API reference, Viva defense Q&A.
  - `reports/`: Academic final report, slide presentation outline.

---

## 6. Assumptions and Fallback Matrix

| Component | Primary Target | Fallback Strategy |
|---|---|---|
| **Embeddings** | `all-MiniLM-L6-v2` (SentenceTransformers) | TF-IDF / BM25 deterministic vectorizer if offline |
| **Vector Index** | `faiss-cpu` IndexFlatIP / IndexFlatL2 | Pure-Python Cosine/Numpy vector store |
| **Answer Generation** | LLM Provider (OpenAI / Ollama) | Deterministic Extractive Grounded Synthesizer |
| **Claim Verification** | NLI Cross-Encoder (`nli-deberta-v3-small` / `distilbert-base-uncased-mnli`) | Propositional Evidence Matcher & Heuristic Verifier with explicit label transparency |
| **Document Ingestion** | PyMuPDF (PDF), python-docx (DOCX), UTF-8 (TXT/MD) | Plaintext extraction with malformed-file safety checks |
| **Database** | SQLite3 via SQLAlchemy (embedded, zero-server) | In-memory SQLite with file snapshotting |

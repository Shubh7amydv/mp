# EvidenceGuard: Evidence-Grounded RAG with Claim-Level Hallucination Detection & Answer Verification

EvidenceGuard is an evidence-grounded Retrieval-Augmented Generation (RAG) system engineered to mitigate LLM hallucinations through claim-level factual verification, citation tracing, and evidence-aware abstention.

---

## Quick Start: Running the Project

The server is currently running locally. You can access it immediately:

- **Interactive Research Dashboard**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **Interactive Swagger API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Technical Specification**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **System Health Status**: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)

### Starting the Server Manually

To run the application from the command line:

```bash
# Using the launch script
./scripts/run.sh

# Or directly via Uvicorn in the virtual environment:
source .venv/bin/activate
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Running the Test Suite

```bash
source .venv/bin/activate
pytest -v
```

---

## System Architecture

```
[Uploaded Document: PDF / TXT / MD / DOCX]
       │
       ▼
1. Ingestion Subsystem (MIME validation, page mapping, 500-char chunking with 80-char overlap)
       │
       ▼
2. Persistence Layer (SQLite metadata DB + FAISS IndexFlatIP dense vector store)
       │
       ▼
3. Dense Retrieval Subsystem (Sentence-Transformers all-MiniLM-L6-v2, Cosine similarity Top-K)
       │
       ▼
4. Grounded Generation Subsystem (Extractive Grounded Synthesizer / Local Ollama / OpenAI)
       │
       ▼
5. Claim-Level Verification & Abstention:
   ├─ Proposition Segmentation: Answer -> [C1, C2, ... Cm]
   ├─ Semantic Claim-to-Evidence Association -> [(C_i, E_j)]
   ├─ NLI Cross-Encoder: cross-encoder/nli-deberta-v3-xsmall (Entailment / Contradiction / Neutral)
   └─ Evidence-Aware Abstention Guard (Refusal on low support ratio or active contradiction)
       │
       ▼
6. Interactive Research Dashboard (Live Lab, Baseline Comparison, Corpus Manager)
```

---

## REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Interactive Research Dashboard (Browser) or System Info (JSON) |
| `/api/health` | `GET` | Service status, indexed document/chunk count, and active models |
| `/api/config` | `GET` | Public configuration parameters and thresholds |
| `/api/documents` | `GET` | Lists all indexed documents and metadata |
| `/api/documents/upload` | `POST` | Multipart upload and vectorization of PDF, TXT, MD, DOCX |
| `/api/documents/seed` | `POST` | Re-seeds curated sample benchmark corpora |
| `/api/documents/{id}` | `GET` | Retrieves full metadata and chunk list for a document |
| `/api/documents/{id}` | `DELETE` | Deletes a document and its embeddings from FAISS & SQLite |
| `/api/query` | `POST` | Full end-to-end grounded query pipeline with NLI claim audit |
| `/api/compare` | `POST` | Side-by-side comparison: Conventional RAG vs EvidenceGuard |

---

## Curated Benchmark Corpora (Pre-Indexed)

EvidenceGuard auto-seeds with five reference corpora for zero-setup exploration:

1. **BioHealth Clinical Trial Summary** (`biohealth_clinical_trial_summary.txt`): Oncology Phase 2 study evaluating BH-402 in NSCLC with EGFR T790M mutation.
2. **Metformin Clinical Monograph** (`metformin_monograph.txt`): Biguanide pharmacodynamics, indications, and strict eGFR renal contraindications.
3. **NASA & ESA JWST Mission Overview** (`jwst_mission.txt`): Multi-hop astrophysics data covering Ariane 5 launch, L2 orbit, and instrument suite.
4. **European Union AI Act** (`eu_ai_act.txt`): Regulatory taxonomy, prohibited AI practices (Article 5), and high-risk governance requirements.
5. **Neural IR Research** (`colbertv2_neural_ir.txt`): Stanford late interaction retrieval, MaxSim token matching, and residual compression.

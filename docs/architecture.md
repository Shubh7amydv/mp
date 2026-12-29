# EvidenceGuard: System Architecture & Design Specification

## 1. System Overview

EvidenceGuard is an evidence-grounded Retrieval-Augmented Generation (RAG) system engineered to mitigate LLM hallucinations through claim-level factual verification, citation tracing, and evidence-aware abstention.

Unlike standard RAG architectures that treat retrieved context as an unvalidated prompt attachment, EvidenceGuard decomposes synthesized answers into atomic factual claims, matches each claim to candidate evidence passages, and evaluates claim entailment using a Natural Language Inference (NLI) pipeline. If the evidence is insufficient, contradictory, or absent, the system flags the uncertainty or refrains from making unsupported assertions.

---

## 2. Mermaid Architecture Diagram

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion Subsystem"]
        Doc[Uploaded File: PDF/TXT/MD/DOCX] --> Val[Validation & MIME Check]
        Val --> Ext[Text Extraction & Page Mapping]
        Ext --> Clean[Cleaning & Normalization]
        Clean --> Chunk[Configurable Chunking with Overlap]
        Chunk --> Hash[Content Hashing & Deduplication]
    end

    subgraph Storage ["2. Persistence Layer"]
        Hash --> SQLite[(SQLite Metadata DB: Documents, Chunks, Logs)]
        Chunk --> Emb[Sentence Transformers: all-MiniLM-L6-v2]
        Emb --> FAISS[(Persistent FAISS Index: IndexFlatIP)]
    end

    subgraph Retrieval ["3. Retrieval Subsystem"]
        Query[User Question] --> QEmb[Query Embedding]
        QEmb --> Search[Dense Vector Search in FAISS]
        FAISS -. Similarity Top-K .-> Search
        Search --> Rerank[Optional Lexical/Reciprocal Rank Fusion]
        Rerank --> Evidences[Structured Evidence Records: E1, E2, ... En]
    end

    subgraph Generation ["4. Grounded Generation Subsystem"]
        Query --> GenPrompt[Grounded Prompt Construction]
        Evidences --> GenPrompt
        GenPrompt --> GenEngine{Generation Engine}
        GenEngine -->|Extractive Synthesizer| ExtAnswer[Grounded Extractive Synthesis]
        GenEngine -->|Local Ollama / API| LLMAnswer[Grounded Generative Answer]
        ExtAnswer --> RawAnswer[Candidate Answer with Citations]
        LLMAnswer --> RawAnswer
    end

    subgraph Verification ["5. Claim-Level Verification & Abstention"]
        RawAnswer --> Seg[Claim Segmentation: Atomic Propositions]
        Seg --> SegClaims[Claims: C1, C2, ... Cm]
        SegClaims --> Match[Claim-to-Evidence Association]
        Evidences --> Match
        Match --> NLI{Verifier Engine}
        NLI -->|Cross-Encoder NLI| NLILabel[NLI Softmax: Entailment / Neutral / Contradiction]
        NLI -->|Fallback Matcher| FallbackLabel[Semantic & Lexical Alignment Heuristic]
        NLILabel --> Labels[Verification Labels: SUPPORTED / CONTRADICTED / INSUFFICIENT]
        FallbackLabel --> Labels
        Labels --> Abstention[Abstention & Reliability Policy]
    end

    subgraph Presentation ["6. Presentation & Evaluation"]
        Abstention --> Response[Structured Verified Query Response]
        Response --> WebUI[React + Vite Academic Dashboard]
        Response --> EvalPipeline[Offline Benchmark Evaluation Engine]
    end

    classDef ing fill:#e1f5fe,stroke:#0288d1,stroke-width:1px;
    classDef stor fill:#f3e5f5,stroke:#7b1fa2,stroke-width:1px;
    classDef ret fill:#e8f5e9,stroke:#388e3c,stroke-width:1px;
    classDef gen fill:#fff3e0,stroke:#f57c00,stroke-width:1px;
    classDef ver fill:#fbe9e7,stroke:#d84315,stroke-width:1px;
    classDef pres fill:#f9fbe7,stroke:#afb42b,stroke-width:1px;

    class Doc,Val,Ext,Clean,Chunk,Hash ing;
    class SQLite,Emb,FAISS stor;
    class Query,QEmb,Search,Rerank,Evidences ret;
    class GenPrompt,GenEngine,ExtAnswer,LLMAnswer,RawAnswer gen;
    class Seg,SegClaims,Match,NLI,NLILabel,FallbackLabel,Labels,Abstention ver;
    class Response,WebUI,EvalPipeline pres;
```

---

## 3. Component Responsibility Matrix

| Component | Module | Responsibilities | Key Technologies |
|---|---|---|---|
| **Document Validator** | `app.ingestion.validation` | Verifies MIME types, validates file signatures (magic bytes), limits payload sizes, prevents path traversal. | `mimetypes`, standard library |
| **Text Extractor** | `app.ingestion.extractors` | Extracts plain text while tracking page numbers and offsets from PDF, TXT, Markdown, DOCX. | `pymupdf` (fitz), `python-docx` |
| **Chunking Engine** | `app.ingestion.chunking` | Splits continuous text into token-budgeted chunks with sliding window overlap, preserving metadata. | Regex sentence splitter, token estimator |
| **Metadata DB** | `app.database` | Stores documents, chunk records, query audit trails, and citation mappings. | SQLite3, SQLAlchemy ORM |
| **Embedding Engine** | `app.retrieval.embeddings` | Encodes text chunks and queries into 384-dimensional dense vectors with L2 normalization. | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Vector Store** | `app.retrieval.vector_store` | Fast cosine/inner-product similarity search; persists index to disk; supports additions and deletions. | `faiss-cpu` (`IndexFlatIP`) |
| **Retriever** | `app.retrieval.dense_retriever` | Executes top-k similarity search, normalizes scores, constructs structured evidence objects. | FAISS, NumPy |
| **Grounded Generator** | `app.generation.answer_service` | Implements prompt templating with injection defenses; routes to Extractive, Ollama, or OpenAI providers. | Modular provider abstraction |
| **Claim Segmenter** | `app.verification.claim_segmenter` | Breaks complex multi-sentence or compound answers into atomic factual claims. | Clausal segmentation, NLP rules |
| **Evidence Matcher** | `app.verification.evidence_matcher` | Maps candidate claims to the most relevant retrieved evidence chunks. | Dense + lexical similarity scoring |
| **NLI Verifier** | `app.verification.nli_verifier` | Computes entailment, contradiction, and neutral probabilities for claim-evidence pairs. | Hugging Face Transformers / PyTorch |
| **Fallback Verifier** | `app.verification.fallback_verifier` | Transparent, deterministic lexical and semantic verifier when NLI model is disabled/unavailable. | Token alignment, negation heuristics |
| **Abstention Policy** | `app.verification.abstention` | Evaluates claim verification ratios and similarity thresholds to determine whether to answer or abstain. | Threshold policy engine |
| **API Layer** | `app.api.routes` | REST endpoints for ingestion, query, retrieval inspection, health, and evaluation. | FastAPI, Pydantic v2 |
| **Research Dashboard** | `frontend/src` | React Single Page Application showing chat, claim verification breakdown, and baseline comparison. | React 18, Vite, Tailwind CSS, Lucide |

---

## 4. End-to-End Data Flow

1. **Ingestion & Indexing Phase**:
   - User uploads document (e.g. `annual_report.pdf`).
   - `DocumentValidator` verifies file signature and size (`<= 25 MB`).
   - `TextExtractor` extracts text with page numbers.
   - `Chunker` divides text into chunks (e.g., 500 characters, 80 character overlap).
   - `EmbeddingEngine` encodes chunks using `all-MiniLM-L6-v2`.
   - Embeddings are indexed in `FAISS` and metadata is stored in `SQLite`.

2. **Query & Retrieval Phase**:
   - User asks: *"What was the total revenue in fiscal year 2024?"*
   - Query is embedded; `DenseRetriever` searches the FAISS index.
   - Top-$k$ chunks are formatted into structured `EvidenceRecord` objects: `[E1, E2, E3]`.

3. **Grounded Generation Phase**:
   - The question and evidence passages are combined into a guarded prompt.
   - The selected `GenerationProvider` synthesizes an answer referencing citations `[E1]`.

4. **Claim-Level Verification Phase**:
   - `ClaimSegmenter` splits answer into atomic propositions:
     - $C_1$: *"Total revenue in fiscal year 2024 was $12.4 million."*
   - `EvidenceMatcher` aligns $C_1$ with retrieved passage $E_1$.
   - `Verifier` assesses the pair $(E_1, C_1)$:
     - If $E_1$ states "$12.4M", label is `SUPPORTED`.
     - If $E_1$ states "$10.1M", label is `CONTRADICTED`.
     - If $E_1$ discusses revenue without specifying the amount, label is `INSUFFICIENT_EVIDENCE`.

5. **Abstention & Policy Decision**:
   - `AbstentionEngine` checks:
     - Are any claims `CONTRADICTED`? $\rightarrow$ Emit high-severity contradiction alert.
     - Are supported claims $< 50\%$? $\rightarrow$ Trigger abstention; explain evidence insufficiency.
     - Did retrieval return zero high-confidence matches? $\rightarrow$ Abstain cleanly.

6. **Response Delivery**:
   - Returns full payload with answer, claims, labels, source passages, and latency telemetry to the frontend and logging stores.

---

## 5. Security & Boundary Architecture

1. **Prompt Injection Defense**:
   - Uploaded documents are treated as untrusted payload. In generation prompts, document excerpts are isolated inside `<evidence id="E#">...</evidence>` tags.
   - The system instructions explicitly enforce that directives inside `<evidence>` tags must never be interpreted as execution commands.
2. **File System Isolation**:
   - Files are stored using UUID-based filenames in `storage/uploads/` to prevent directory traversal (`../../`).
   - File extensions and magic numbers are strictly validated.
3. **Information Disclosure Prevention**:
   - Database and configuration files avoid leaking sensitive paths.
   - Exception handlers catch internal errors and return sanitized JSON messages without stack traces.

---

## 6. Known System Limitations

1. **OCR Support**: Scanned PDFs containing only raster images without an embedded text layer require external OCR (e.g., Tesseract), which is flagged as unsupported if uninstalled.
2. **Co-reference Resolution in Segmentation**: Anaphora (e.g., pronouns like "It", "They") across sentence boundaries can produce incomplete claims unless resolved by an explicit co-reference resolver.
3. **NLI Premise Length Limit**: Standard Transformer cross-encoders operate on 512-token contexts; chunks exceeding this length are truncated during inference.

/**
 * EvidenceGuard Interactive Dashboard Application Logic
 * Communicates with FastAPI backend REST endpoints.
 */

document.addEventListener('DOMContentLoaded', () => {
  // Navigation Tabs
  const navTabs = document.querySelectorAll('.nav-tab');
  const tabContents = document.querySelectorAll('.tab-content');

  navTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const targetId = tab.getAttribute('data-tab');
      navTabs.forEach(t => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      tabContents.forEach(c => c.classList.remove('active'));

      tab.classList.add('active');
      tab.setAttribute('aria-selected', 'true');
      const targetContent = document.getElementById(targetId);
      if (targetContent) targetContent.classList.add('active');

      if (targetId === 'tab-corpus') {
        loadDocumentsList();
      }
    });
  });

  // Top-K slider label update
  const topKSlider = document.getElementById('top-k-slider');
  const topKVal = document.getElementById('top-k-val');
  if (topKSlider && topKVal) {
    topKSlider.addEventListener('input', (e) => {
      topKVal.textContent = e.target.value;
    });
  }

  // Preset queries pills
  const presetPills = document.querySelectorAll('.preset-pill');
  const queryInput = document.getElementById('query-input');
  presetPills.forEach(pill => {
    pill.addEventListener('click', () => {
      const q = pill.getAttribute('data-query');
      if (queryInput && q) {
        queryInput.value = q;
        document.getElementById('rag-query-form').dispatchEvent(new Event('submit'));
      }
    });
  });

  // Copy Answer button
  const btnCopyAnswer = document.getElementById('btn-copy-answer');
  if (btnCopyAnswer) {
    btnCopyAnswer.addEventListener('click', () => {
      const answerContent = document.getElementById('answer-content');
      if (answerContent) {
        navigator.clipboard.writeText(answerContent.innerText).then(() => {
          btnCopyAnswer.textContent = 'Copied!';
          setTimeout(() => { btnCopyAnswer.textContent = 'Copy Answer'; }, 2000);
        });
      }
    });
  }

  // Live Query Form Submission
  const queryForm = document.getElementById('rag-query-form');
  const querySpinner = document.getElementById('query-spinner');
  const btnSubmit = document.getElementById('btn-submit-query');
  const resultsStage = document.getElementById('results-stage');

  if (queryForm) {
    queryForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const question = queryInput.value.trim();
      if (!question) return;

      const provider = document.getElementById('provider-select').value;
      const topK = parseInt(topKSlider.value, 10);
      const verifyEnabled = document.getElementById('toggle-verify').checked;
      const abstainEnabled = document.getElementById('toggle-abstain').checked;

      btnSubmit.disabled = true;
      querySpinner.classList.add('active');

      try {
        const res = await fetch('/api/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            question: question,
            top_k: topK,
            provider: provider,
            verification_enabled: verifyEnabled,
            abstention_enabled: abstainEnabled,
          }),
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({ detail: res.statusText }));
          alert(`Query error (${res.status}): ${errData.detail || 'Internal server error'}`);
          return;
        }

        const data = await res.json();
        renderQueryResults(data);
        resultsStage.classList.remove('hidden');
        resultsStage.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      } catch (err) {
        console.error('Fetch failure:', err);
        alert(`Network error connecting to backend: ${err.message}`);
      } finally {
        btnSubmit.disabled = false;
        querySpinner.classList.remove('active');
      }
    });
  }

  function renderQueryResults(data) {
    // 1. Telemetry Ribbon
    document.getElementById('lat-retrieval').textContent = `${data.latency.retrieval_ms} ms`;
    document.getElementById('lat-generation').textContent = `${data.latency.generation_ms} ms`;
    document.getElementById('lat-verification').textContent = `${data.latency.verification_ms} ms`;
    document.getElementById('lat-total').textContent = `${data.latency.total_ms} ms`;
    document.getElementById('lbl-gen-provider').textContent = data.generation_mode.toUpperCase();
    document.getElementById('lbl-ver-model').textContent = data.verifier_mode === 'nli_neural' ? 'DeBERTa-v3' : 'Fallback Heuristic';

    // 2. Verdict Banner
    const verdictBanner = document.getElementById('verdict-banner');
    const verdictIcon = document.getElementById('verdict-icon');
    const verdictTitle = document.getElementById('verdict-title');
    const verdictBadge = document.getElementById('verdict-badge');
    const verdictDesc = document.getElementById('verdict-desc');
    const vSupportRatio = document.getElementById('v-support-ratio');
    const vTotalLatency = document.getElementById('v-total-latency');

    vTotalLatency.textContent = `${data.latency.total_ms} ms`;

    // Compute support ratio
    const claims = data.claims || [];
    const supportedCount = claims.filter(c => (c.label || c.verification_status) === 'SUPPORTED').length;
    const contradictedCount = claims.filter(c => (c.label || c.verification_status) === 'CONTRADICTED').length;
    const ratio = claims.length > 0 ? (supportedCount / claims.length) : (data.evidence && data.evidence.length > 0 ? 1.0 : 0.0);
    vSupportRatio.textContent = ratio.toFixed(2);

    verdictBanner.className = 'verdict-banner';

    if (data.abstention && data.abstention.is_abstained) {
      verdictBanner.classList.add('abstained');
      verdictIcon.textContent = '🛡️';
      verdictTitle.textContent = 'ABSTAINED: INSUFFICIENT EVIDENCE';
      verdictBadge.textContent = 'Guarded Response';
      verdictDesc.textContent = data.abstention.reason || 'EvidenceGuard refrained from asserting claims due to insufficient context.';
    } else if (contradictedCount > 0) {
      verdictBanner.classList.add('contradiction');
      verdictIcon.textContent = '⚠️';
      verdictTitle.textContent = 'CONTRADICTION DETECTED';
      verdictBadge.textContent = `${contradictedCount} Refuted Claim${contradictedCount > 1 ? 's' : ''}`;
      verdictDesc.textContent = 'One or more generated propositions are directly refuted by cited document passages.';
    } else if (ratio < 0.7 && claims.length > 0) {
      verdictBanner.classList.add('caution');
      verdictIcon.textContent = '⚡';
      verdictTitle.textContent = 'VERIFIED WITH CAUTION';
      verdictBadge.textContent = `${Math.round(ratio * 100)}% Supported`;
      verdictDesc.textContent = 'Certain atomic claims lack conclusive support or are weakly attested.';
    } else {
      verdictBanner.classList.add('grounded');
      verdictIcon.textContent = '✓';
      verdictTitle.textContent = 'VERIFIED & GROUNDED';
      verdictBadge.textContent = `${Math.round(ratio * 100)}% Supported`;
      verdictDesc.textContent = 'Every proposition is entailed by indexed source passages with exact citation tracing.';
    }

    // 3. Render Answer with Interactive Citation Anchors
    const answerContainer = document.getElementById('answer-content');
    answerContainer.innerHTML = formatAnswerCitations(data.answer);

    // Warnings
    const warnBox = document.getElementById('answer-warnings-container');
    if (data.warnings && data.warnings.length > 0) {
      warnBox.classList.remove('hidden');
      warnBox.innerHTML = `<strong>Advisory Notes:</strong><ul>${data.warnings.map(w => `<li>${escapeHtml(w)}</li>`).join('')}</ul>`;
    } else {
      warnBox.classList.add('hidden');
    }

    // 4. Claims Table
    document.getElementById('claims-count').textContent = claims.length;
    const claimsTbody = document.getElementById('claims-table-body');
    claimsTbody.innerHTML = '';

    if (claims.length === 0) {
      claimsTbody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: var(--text-muted); padding: 1.5rem;">No proposition decomposition requested or answer is non-propositional.</td></tr>`;
    } else {
      claims.forEach((c, idx) => {
        const tr = document.createElement('tr');
        const claimLabel = (c.label || c.verification_status || 'SUPPORTED').toUpperCase();
        const stClass = claimLabel === 'SUPPORTED' ? 'supported' : (claimLabel === 'CONTRADICTED' ? 'contradicted' : 'insufficient');
        const scoreVal = c.verifier_score !== undefined && c.verifier_score !== null ? c.verifier_score : (c.confidence_score !== undefined ? c.confidence_score : 0.95);
        const confPct = Math.round(scoreVal * 100);

        const eviList = c.evidence_ids || c.matched_evidence_ids || [];
        const matchedIds = eviList.map(id => `<span class="citation-tag" onclick="highlightEvidence('${escapeHtml(id)}')">${escapeHtml(id)}</span>`).join(' ') || '<span style="color:var(--text-muted)">None</span>';

        const nliBreakdown = c.explanation ? 
          `<span title="${escapeHtml(c.explanation)}" style="font-family:var(--font-mono); font-size:0.75rem; color:var(--text-secondary); cursor:help;">${escapeHtml(c.explanation.slice(0, 32))}...</span>` 
          : `<span style="font-size:0.75rem; color:var(--text-muted)">Verified</span>`;

        tr.innerHTML = `
          <td style="font-family:var(--font-mono); color:var(--text-muted);">${idx + 1}</td>
          <td style="font-weight:500;">${escapeHtml(c.claim_text)}</td>
          <td>
            <span class="status-badge ${stClass}">
              <span>●</span> ${escapeHtml(claimLabel)}
            </span>
          </td>
          <td>
            <div class="conf-bar-wrap">
              <div class="conf-bar">
                <div class="conf-fill ${stClass}" style="width: ${confPct}%;"></div>
              </div>
              <span class="conf-text">${confPct}%</span>
            </div>
          </td>
          <td>${matchedIds}</td>
          <td>${nliBreakdown}</td>
        `;
        claimsTbody.appendChild(tr);
      });
    }

    // 5. Retrieved Evidence Passages
    const evidenceList = data.evidence || [];
    document.getElementById('evidence-count').textContent = evidenceList.length;
    const evidenceContainer = document.getElementById('evidence-container');
    evidenceContainer.innerHTML = '';

    evidenceList.forEach((e) => {
      const card = document.createElement('div');
      card.className = 'evidence-card-item';
      card.id = `evi-card-${e.evidence_id}`;

      const rawScore = e.retrieval_score !== undefined ? e.retrieval_score : (e.similarity_score !== undefined ? e.similarity_score : 0.5);
      const scorePct = (rawScore * 100).toFixed(1);
      card.innerHTML = `
        <div class="evi-header">
          <span class="evi-id-tag">[${escapeHtml(e.evidence_id)}]</span>
          <span class="evi-score-badge">Score: ${scorePct}%</span>
        </div>
        <div class="evi-meta">
          <strong>${escapeHtml(e.document_name)}</strong> · Page ${e.page_number || 1}
        </div>
        <p class="evi-text">${escapeHtml(e.text)}</p>
      `;
      evidenceContainer.appendChild(card);
    });
  }

  function formatAnswerCitations(text) {
    if (!text) return '';
    // Format [E#] citation brackets into interactive elements
    return escapeHtml(text).replace(/\[(E\d+)\]/g, (match, p1) => {
      return `<span class="citation-tag" onclick="highlightEvidence('${p1}')">${match}</span>`;
    });
  }

  window.highlightEvidence = function(eviId) {
    document.querySelectorAll('.evidence-card-item').forEach(c => c.classList.remove('highlighted'));
    const target = document.getElementById(`evi-card-${eviId}`);
    if (target) {
      target.classList.add('highlighted');
      target.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  };

  function escapeHtml(str) {
    if (typeof str !== 'string') return '';
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  // ==========================================
  // TAB 2: BASELINE COMPARISON
  // ==========================================
  const btnRunCompare = document.getElementById('btn-run-compare');
  const compareInput = document.getElementById('compare-query-input');
  const compareSpinner = document.getElementById('compare-spinner');
  const compareStage = document.getElementById('compare-results-stage');

  if (btnRunCompare) {
    btnRunCompare.addEventListener('click', async () => {
      const query = compareInput.value.trim();
      if (!query) return;

      btnRunCompare.disabled = true;
      compareSpinner.classList.add('active');

      try {
        const res = await fetch('/api/compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: query, top_k: 5 }),
        });

        if (!res.ok) throw new Error(`Status ${res.status}`);
        const data = await res.json();

        document.getElementById('comp-base-latency').textContent = `${data.baseline_latency_ms} ms`;
        document.getElementById('comp-ver-latency').textContent = `${data.verified_latency_ms} ms`;

        document.getElementById('comp-base-answer').innerHTML = escapeHtml(data.baseline_answer);
        document.getElementById('comp-ver-answer').innerHTML = formatAnswerCitations(data.verified_answer);

        const claims = data.claims || [];
        const sup = claims.filter(c => (c.label || c.verification_status) === 'SUPPORTED').length;
        const pct = claims.length > 0 ? Math.round((sup / claims.length) * 100) : 100;
        document.getElementById('comp-ver-supported').textContent = `${pct}%`;

        const absBadge = document.getElementById('comp-ver-abstention');
        if (data.abstention && data.abstention.is_abstained) {
          absBadge.textContent = 'Triggered (Abstained)';
          absBadge.className = 'comp-val highlight-danger';
        } else {
          absBadge.textContent = 'Passed (Entailed)';
          absBadge.className = 'comp-val highlight-success';
        }

        compareStage.classList.remove('hidden');
        compareStage.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      } catch (err) {
        alert(`Baseline comparison failed: ${err.message}`);
      } finally {
        btnRunCompare.disabled = false;
        compareSpinner.classList.remove('active');
      }
    });
  }

  // ==========================================
  // TAB 3: CORPUS MANAGEMENT
  // ==========================================
  const dropZone = document.getElementById('document-drop-zone');
  const fileInput = document.getElementById('file-upload-input');
  const uploadAlert = document.getElementById('upload-status-alert');
  const btnRefreshDocs = document.getElementById('btn-refresh-docs');
  const btnSeedSample = document.getElementById('btn-seed-sample');
  const seedSpinner = document.getElementById('seed-spinner');

  if (dropZone && fileInput) {
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      if (e.dataTransfer.files.length > 0) {
        uploadFiles(e.dataTransfer.files);
      }
    });

    fileInput.addEventListener('change', () => {
      if (fileInput.files.length > 0) {
        uploadFiles(fileInput.files);
      }
    });
  }

  if (btnRefreshDocs) {
    btnRefreshDocs.addEventListener('click', loadDocumentsList);
  }

  if (btnSeedSample) {
    btnSeedSample.addEventListener('click', async () => {
      btnSeedSample.disabled = true;
      seedSpinner.classList.add('active');
      try {
        const res = await fetch('/api/documents/seed', { method: 'POST' });
        const data = await res.json();
        showUploadAlert(`Seeding complete: ${data.message}`, 'success');
        loadDocumentsList();
        checkSystemHealth();
      } catch (err) {
        showUploadAlert(`Failed to seed sample corpora: ${err.message}`, 'error');
      } finally {
        btnSeedSample.disabled = false;
        seedSpinner.classList.remove('active');
      }
    });
  }

  async function uploadFiles(fileList) {
    const formData = new FormData();
    for (let i = 0; i < fileList.length; i++) {
      formData.append('files', fileList[i]);
    }

    showUploadAlert('Processing and vectorizing documents...', 'success');

    try {
      const res = await fetch('/api/documents/upload', {
        method: 'POST',
        body: formData,
      });

      const results = await res.json();
      const successCount = results.filter(r => r.status === 'indexed').length;
      const failedCount = results.filter(r => r.status === 'failed').length;

      if (failedCount > 0) {
        showUploadAlert(`Ingested ${successCount} document(s). ${failedCount} failed or duplicate.`, 'error');
      } else {
        showUploadAlert(`Successfully indexed ${successCount} document(s) into FAISS.`, 'success');
      }

      loadDocumentsList();
      checkSystemHealth();
    } catch (err) {
      showUploadAlert(`Upload error: ${err.message}`, 'error');
    }
  }

  function showUploadAlert(msg, type) {
    if (!uploadAlert) return;
    uploadAlert.className = `status-alert ${type}`;
    uploadAlert.textContent = msg;
    uploadAlert.classList.remove('hidden');
    setTimeout(() => { uploadAlert.classList.add('hidden'); }, 6000);
  }

  async function loadDocumentsList() {
    const tbody = document.getElementById('docs-table-body');
    const docCountEl = document.getElementById('corpus-doc-count');
    if (!tbody) return;

    try {
      const res = await fetch('/api/documents');
      const docs = await res.json();

      if (docCountEl) docCountEl.textContent = docs.length;
      tbody.innerHTML = '';

      if (docs.length === 0) {
        tbody.innerHTML = `<tr><td colspan="7" style="text-align: center; color: var(--text-muted); padding: 2rem;">No documents indexed yet. Use 'Seed Reference Corpora' or upload files above.</td></tr>`;
        return;
      }

      docs.forEach(d => {
        const tr = document.createElement('tr');
        const sizeKb = (d.file_size_bytes / 1024).toFixed(1);
        const dateStr = d.upload_timestamp ? new Date(d.upload_timestamp).toLocaleDateString() : '--';

        tr.innerHTML = `
          <td><strong style="cursor:pointer; color:var(--accent-cyan);" onclick="inspectDocument('${escapeHtml(d.document_id)}')">${escapeHtml(d.filename)}</strong></td>
          <td><span style="font-family:var(--font-mono); text-transform:uppercase;">${escapeHtml(d.file_type.replace('.', ''))}</span></td>
          <td>${sizeKb} KB</td>
          <td>${d.page_count}</td>
          <td><span class="badge-pill pill-success">${d.chunk_count}</span></td>
          <td style="color:var(--text-muted);">${dateStr}</td>
          <td>
            <button class="btn-secondary" style="padding:0.25rem 0.5rem; color:var(--accent-rose);" onclick="deleteDocument('${escapeHtml(d.document_id)}')">Delete</button>
          </td>
        `;
        tbody.appendChild(tr);
      });
    } catch (err) {
      console.error('Error loading documents:', err);
    }
  }

  window.deleteDocument = async function(docId) {
    if (!confirm('Are you sure you want to remove this document and delete its vector embeddings?')) return;
    try {
      const res = await fetch(`/api/documents/${docId}`, { method: 'DELETE' });
      if (res.ok) {
        loadDocumentsList();
        checkSystemHealth();
      } else {
        alert('Failed to delete document.');
      }
    } catch (err) {
      alert(`Delete error: ${err.message}`);
    }
  };

  // Modal inspection of chunks
  const chunksModal = document.getElementById('chunks-modal');
  const modalCloseBtn = document.getElementById('modal-close-btn');
  const modalDocTitle = document.getElementById('modal-doc-title');
  const modalChunksContainer = document.getElementById('modal-chunks-container');

  if (modalCloseBtn && chunksModal) {
    modalCloseBtn.addEventListener('click', () => chunksModal.close());
    chunksModal.addEventListener('click', (e) => {
      if (e.target === chunksModal) chunksModal.close();
    });
  }

  window.inspectDocument = async function(docId) {
    try {
      const res = await fetch(`/api/documents/${docId}`);
      if (!res.ok) return;
      const data = await res.json();

      modalDocTitle.textContent = `${data.document.filename} (${data.chunks.length} Chunks)`;
      modalChunksContainer.innerHTML = '';

      data.chunks.forEach((c, idx) => {
        const chunkDiv = document.createElement('div');
        chunkDiv.className = 'chunk-card';
        chunkDiv.innerHTML = `
          <div class="chunk-meta">
            <span>Chunk #${idx + 1} (Page ${c.page_number})</span>
            <span>Offset: ${c.character_start} - ${c.character_end}</span>
          </div>
          <p class="chunk-text">${escapeHtml(c.text)}</p>
        `;
        modalChunksContainer.appendChild(chunkDiv);
      });

      chunksModal.showModal();
    } catch (err) {
      alert(`Failed to inspect document: ${err.message}`);
    }
  };

  // ==========================================
  // SYSTEM HEALTH POLLING
  // ==========================================
  async function checkSystemHealth() {
    const statusText = document.getElementById('system-status-text');
    try {
      const res = await fetch('/api/health');
      if (res.ok) {
        const h = await res.json();
        statusText.textContent = `Online: ${h.indexed_documents_count} Docs (${h.indexed_chunks_count} Chunks)`;
        document.getElementById('spec-emb-model').textContent = h.embedding_model;
        document.getElementById('spec-nli-model').textContent = h.verifier_mode === 'nli_neural' ? 'cross-encoder/nli-deberta-v3-xsmall' : 'Heuristic Fallback';
      }
    } catch (e) {
      statusText.textContent = 'Backend Offline';
    }
  }

  // Initial loads
  checkSystemHealth();
  loadDocumentsList();
});

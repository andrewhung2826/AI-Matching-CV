"use strict";

const state = {
  jds: [],
  activeJdId: null,
  candidates: [],
  pollTimer: null,
  activeCandidateDetail: null,
  editingCv: null,
};

const FEATURE_LABELS = {
  emb_sim_full: "Overall Semantic Similarity",
  emb_sim_skills: "Skills Semantic Similarity",
  emb_sim_experience: "Experience Semantic Similarity",
  tfidf_cosine: "Keyword Match (TF-IDF)",
  must_have_skill_recall: "Required Skills Match Rate",
  nice_to_have_skill_recall: "Preferred Skills Match Rate",
  skill_jaccard: "Overall Skills Overlap (Jaccard)",
  missing_must_have_count: "Missing Required Skills Count",
  cv_skill_count: "Total CV Skills Count",
  exp_years_cv: "Years of Experience",
  exp_gap_years: "Years of Experience Gap",
  exp_ratio: "Years of Experience Ratio",
  education_match: "Education Level Match",
};

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value == null ? "" : String(value);
  return div.innerHTML;
}

function scoreClass(score) {
  if (score >= 75) return "score-high";
  if (score >= 50) return "score-mid";
  return "score-low";
}

const API_BASE_URL = (
  window.APP_CONFIG && typeof window.APP_CONFIG.API_BASE_URL === "string"
    ? window.APP_CONFIG.API_BASE_URL.trim().replace(/\/+$/, "")
    : ""
);

function resolveApiUrl(path) {
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE_URL}${path}`;
}

async function apiJson(url, options = {}) {
  const res = await fetch(resolveApiUrl(url), options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP Error ${res.status}`);
  }
  return data;
}

async function loadHealth() {
  const el = document.getElementById("healthStatus");
  if (API_BASE_URL.includes("REPLACE_WITH_YOUR_BACKEND_URL")) {
    el.textContent = "Set API_BASE_URL in frontend/config.js to connect backend";
    return;
  }
  try {
    const data = await apiJson("/api/health");
    el.textContent = `Ready · ${data.model_name} · ${data.counts.jds} JDs / ${data.counts.candidates} CVs`;
  } catch (err) {
    el.textContent = `API connection error (backend may be waking up): ${err.message}`;
  }
}

async function loadJds(selectJdId = null) {
  state.jds = await apiJson("/api/jds");
  document.getElementById("jdCountBadge").textContent = String(state.jds.length);
  if (selectJdId) {
    state.activeJdId = selectJdId;
  } else if (state.activeJdId && !state.jds.some((j) => j.id === state.activeJdId)) {
    state.activeJdId = null;
  }
  if (!state.activeJdId && state.jds.length > 0) {
    state.activeJdId = state.jds[0].id;
  }
  renderJdList();
  renderActiveJdWorkspace();
  if (state.activeJdId) {
    await loadCandidates();
  }
}

function renderJdList() {
  const listEl = document.getElementById("jdList");
  if (state.jds.length === 0) {
    listEl.innerHTML = `<li class="empty-hint">No Job Descriptions yet. Create one or click Load Demo Data.</li>`;
    return;
  }

  listEl.innerHTML = state.jds
    .map((jd) => {
      const isActive = jd.id === state.activeJdId ? "active" : "";
      const countText = jd.candidate_count === 1 ? "1 candidate" : `${jd.candidate_count} candidates`;
      return `
        <li class="jd-item ${isActive}" data-jd-id="${escapeHtml(jd.id)}">
          <div>
            <div class="jd-item-title">${escapeHtml(jd.title)}</div>
            <div class="jd-item-sub">${countText}</div>
          </div>
          <span class="pill">${escapeHtml(jd.extracted.min_years_exp ?? 0)}y+</span>
        </li>
      `;
    })
    .join("");

  listEl.querySelectorAll(".jd-item").forEach((item) => {
    item.addEventListener("click", async () => {
      state.activeJdId = item.dataset.jdId;
      renderJdList();
      renderActiveJdWorkspace();
      await loadCandidates();
    });
  });
}

function renderActiveJdWorkspace() {
  const noJd = document.getElementById("noJdState");
  const ws = document.getElementById("jdWorkspace");
  const activeJd = state.jds.find((j) => j.id === state.activeJdId);

  if (!activeJd) {
    noJd.classList.remove("hidden");
    ws.classList.add("hidden");
    stopPolling();
    return;
  }

  noJd.classList.add("hidden");
  ws.classList.remove("hidden");

  document.getElementById("activeJdTitle").textContent = activeJd.title;
  const ext = activeJd.extracted || {};
  document.getElementById("activeJdMeta").textContent =
    `Min. Years of Experience: ${ext.min_years_exp ?? 0} · Required Education: ${ext.required_education || "unknown"}`;

  const must = (ext.must_have_skills || []).map(
    (s) => `<span class="chip"><strong>Required Skills:</strong> ${escapeHtml(s)}</span>`
  );
  const nice = (ext.nice_to_have_skills || []).map(
    (s) => `<span class="chip"><strong>Preferred Skills:</strong> ${escapeHtml(s)}</span>`
  );
  document.getElementById("activeJdSkills").innerHTML =
    [...must, ...nice].join("") || `<span class="muted">No skills parsed yet.</span>`;
}

async function loadCandidates() {
  if (!state.activeJdId) return;
  const params = new URLSearchParams();
  const search = document.getElementById("filterSearch").value.trim();
  const label = document.getElementById("filterLabel").value;
  const minScore = document.getElementById("filterMinScore").value.trim();

  if (search) params.set("search", search);
  if (label && label !== "All") params.set("match_label", label);
  if (minScore !== "") params.set("min_score", minScore);

  const queryStr = params.toString() ? `?${params.toString()}` : "";
  const data = await apiJson(`/api/jds/${encodeURIComponent(state.activeJdId)}/candidates${queryStr}`);
  state.candidates = data.candidates || [];
  renderLeaderboard();

  const hasProcessing = state.candidates.some((c) => c.status === "processing");
  const pollBadge = document.getElementById("pollingIndicator");
  if (hasProcessing) {
    pollBadge.classList.remove("hidden");
    startPolling();
  } else {
    pollBadge.classList.add("hidden");
    stopPolling();
  }
}

function startPolling() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(() => {
    loadCandidates().catch(() => {});
    loadHealth().catch(() => {});
  }, 2000);
}

function stopPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function renderLeaderboard() {
  const tbody = document.getElementById("leaderboardBody");
  const countLabel = state.candidates.length === 1 ? "1 candidate" : `${state.candidates.length} candidates`;
  document.getElementById("candCountBadge").textContent = countLabel;

  if (state.candidates.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-hint">No candidates match the current filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = state.candidates
    .map((c, idx) => {
      const rank = `#${idx + 1}`;
      const layoutBadge = c.layout_type
        ? `<span class="layout-badge">${escapeHtml(c.layout_type)}</span>`
        : "—";

      let scoreHtml = "—";
      let labelHtml = `<span class="pill">${escapeHtml(c.status)}</span>`;
      if (c.status === "done" && c.match_score !== null) {
        const cls = scoreClass(c.match_score);
        scoreHtml = `<span class="score-badge ${cls}">${c.match_score.toFixed(1)}</span>`;
        labelHtml = `<span class="label-badge ${cls}">${escapeHtml(c.match_label)}</span>`;
      } else if (c.status === "error") {
        labelHtml = `<span class="label-badge score-low" title="${escapeHtml(c.error_message)}">Error</span>`;
      }

      const missingHtml = (c.missing_must_have_skills || []).length
        ? c.missing_must_have_skills
            .slice(0, 4)
            .map((s) => `<span class="chip chip-missing">${escapeHtml(s)}</span>`)
            .join(" ")
        : `<span class="muted">All covered</span>`;

      const detailBtn =
        c.status === "done"
          ? `<button class="btn btn-outline btn-detail" data-id="${escapeHtml(c.candidate_id)}">Details</button>`
          : "";

      return `
        <tr>
          <td><strong>${rank}</strong></td>
          <td>${escapeHtml(c.file_name)}</td>
          <td>${layoutBadge}</td>
          <td>${scoreHtml}</td>
          <td>${labelHtml}</td>
          <td><div class="chip-group">${missingHtml}</div></td>
          <td>
            <div style="display:flex;gap:6px;">
              ${detailBtn}
              <button class="btn btn-danger-outline btn-del-cand" data-id="${escapeHtml(c.candidate_id)}">Delete</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".btn-detail").forEach((btn) => {
    btn.addEventListener("click", () => openCandidateDetail(btn.dataset.id));
  });
  tbody.querySelectorAll(".btn-del-cand").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await apiJson(`/api/candidates/${encodeURIComponent(btn.dataset.id)}`, { method: "DELETE" });
      await loadJds(state.activeJdId);
      await loadHealth();
    });
  });
}

function renderShapChart(containerId, factors, isPositive) {
  const el = document.getElementById(containerId);
  if (!factors || factors.length === 0) {
    el.innerHTML = `<span class="muted">No significant factors.</span>`;
    return;
  }

  const maxAbs = Math.max(...factors.map((f) => Math.abs(f.impact_score)), 0.01);
  el.innerHTML = factors
    .map((f) => {
      const pct = Math.min(100, Math.max(8, (Math.abs(f.impact_score) / maxAbs) * 100));
      const label = FEATURE_LABELS[f.feature_name] || f.feature_name;
      const sign = f.impact_score >= 0 ? "+" : "";
      const barCls = isPositive ? "pos" : "neg";
      return `
        <div class="shap-bar-item">
          <div class="shap-bar-label">
            <span>${escapeHtml(label)}</span>
            <strong>${sign}${f.impact_score.toFixed(2)}</strong>
          </div>
          <div class="shap-bar-track">
            <div class="shap-bar-fill ${barCls}" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

async function openCandidateDetail(candidateId) {
  const detail = await apiJson(`/api/candidates/${encodeURIComponent(candidateId)}`);
  state.activeCandidateDetail = detail;
  state.editingCv = JSON.parse(JSON.stringify(detail.cv_extracted));

  document.getElementById("modalCandidateName").textContent = detail.file_name;
  document.getElementById("modalCandidateMeta").textContent =
    `Layout: ${detail.layout_type || "—"} · Processing time: ${detail.processing_time_sec ?? "—"}s`;

  const warnings = [];
  if (detail.used_extraction_fallback) {
    warnings.push("Automatically fell back to Regex Baseline Extractor (LLM Extractor unavailable or unconfigured).");
  }
  if (detail.used_explanation_fallback) {
    warnings.push("Used deterministic Template Explainer (LLM Explainer temporarily unavailable).");
  }
  const warnBox = document.getElementById("modalWarnings");
  if (warnings.length > 0) {
    warnBox.classList.remove("hidden");
    warnBox.innerHTML = warnings.map((w) => `<div>⚠ ${escapeHtml(w)}</div>`).join("");
  } else {
    warnBox.classList.add("hidden");
    warnBox.innerHTML = "";
  }

  const piiEl = document.getElementById("modalPiiCounts");
  const piiEntries = Object.entries(detail.pii_counts || {}).filter(([, count]) => count > 0);
  piiEl.innerHTML = piiEntries.length
    ? piiEntries.map(([k, v]) => `<span class="chip chip-pii">${escapeHtml(k)}: ${v}</span>`).join("")
    : `<span class="muted">No PII detected.</span>`;

  renderMatchResultSection(detail.match_result);
  renderHitlForm();
  renderEvidenceList(detail.cv_extracted);

  document.getElementById("hitlStatusMsg").textContent = "";
  document.getElementById("detailModal").classList.remove("hidden");
}

function renderMatchResultSection(mr) {
  if (!mr) return;
  const cls = scoreClass(mr.match_score);
  document.getElementById("modalScoreValue").textContent = `${mr.match_score.toFixed(2)} / 100`;
  const badge = document.getElementById("modalLabelBadge");
  badge.textContent = mr.match_label;
  badge.className = `label-badge ${cls}`;

  renderShapChart("shapPosChart", mr.top_positive_factors, true);
  renderShapChart("shapNegChart", mr.top_negative_factors, false);

  document.getElementById("modalExplanation").textContent =
    mr.explanation || "No explanation available.";

  const missingEl = document.getElementById("modalMissingSkills");
  missingEl.innerHTML = (mr.missing_must_have_skills || []).length
    ? mr.missing_must_have_skills
        .map((s) => `<span class="chip chip-missing">${escapeHtml(s)}</span>`)
        .join("")
    : `<span class="muted">All Required Skills are covered.</span>`;
}

function renderHitlForm() {
  const cv = state.editingCv;
  document.getElementById("hitlExpInput").value =
    cv.total_experience_years != null ? cv.total_experience_years : 0;

  const listEl = document.getElementById("hitlSkillsList");
  listEl.innerHTML = (cv.skills || [])
    .map(
      (s, idx) => `
      <span class="chip">
        ${escapeHtml(s.name)}
        <button type="button" class="chip-remove" data-skill-idx="${idx}" title="Remove skill">×</button>
      </span>
    `
    )
    .join("");

  listEl.querySelectorAll(".chip-remove").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.skillIdx);
      state.editingCv.skills.splice(idx, 1);
      renderHitlForm();
    });
  });
}

function renderEvidenceList(cv) {
  const items = [];
  (cv.skills || []).forEach((s) =>
    items.push(`<strong>[Skill: ${escapeHtml(s.name)}]</strong> "${escapeHtml(s.evidence_quote)}"`)
  );
  (cv.work_experience || []).forEach((w) =>
    items.push(`<strong>[Exp: ${escapeHtml(w.role_title)}]</strong> "${escapeHtml(w.evidence_quote)}"`)
  );
  (cv.education || []).forEach((e) =>
    items.push(`<strong>[Edu: ${escapeHtml(e.degree)}]</strong> "${escapeHtml(e.evidence_quote)}"`)
  );
  (cv.projects || []).forEach((p) =>
    items.push(`<strong>[Project: ${escapeHtml(p.name)}]</strong> "${escapeHtml(p.evidence_quote)}"`)
  );

  const el = document.getElementById("modalEvidenceList");
  el.innerHTML = items.length
    ? items.map((html) => `<li>${html}</li>`).join("")
    : `<li class="muted">No evidence quotes available.</li>`;
}

async function handleFileUpload(fileList) {
  if (!state.activeJdId || !fileList || fileList.length === 0) return;
  const msgEl = document.getElementById("uploadMessage");
  msgEl.className = "status-msg";
  msgEl.textContent = `Uploading ${fileList.length} file(s)...`;
  msgEl.classList.remove("hidden");

  const formData = new FormData();
  for (const file of fileList) {
    formData.append("files", file);
  }

  try {
    const res = await apiJson(
      `/api/jds/${encodeURIComponent(state.activeJdId)}/upload-cvs`,
      { method: "POST", body: formData }
    );
    msgEl.textContent = `Queued ${res.queued_count} CV(s) for background processing.`;
    await loadJds(state.activeJdId);
    await loadHealth();
  } catch (err) {
    msgEl.className = "status-msg error";
    msgEl.textContent = `Upload failed: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  // Toggle New JD Form
  document.getElementById("btnToggleNewJd").addEventListener("click", () => {
    document.getElementById("newJdForm").classList.toggle("hidden");
  });
  document.getElementById("btnCancelJd").addEventListener("click", () => {
    document.getElementById("newJdForm").classList.add("hidden");
  });

  document.getElementById("newJdForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = document.getElementById("jdTitleInput").value.trim();
    const raw_text = document.getElementById("jdTextInput").value.trim();
    const use_llm = document.getElementById("jdUseLlm").checked;
    const created = await apiJson("/api/jds", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, raw_text, use_llm }),
    });
    e.target.reset();
    document.getElementById("newJdForm").classList.add("hidden");
    await loadJds(created.id);
    await loadHealth();
  });

  // 1-Click Demo Seed
  document.getElementById("btnSeedDemo").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = "Loading Demo Data...";
    try {
      const res = await apiJson("/api/demo/seed", { method: "POST" });
      await loadJds(res.jd.id);
      await loadHealth();
    } catch (err) {
      alert(`Failed to load demo data: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Load Demo Data";
    }
  });

  // Delete Active JD
  document.getElementById("btnDeleteActiveJd").addEventListener("click", async () => {
    if (!state.activeJdId) return;
    await apiJson(`/api/jds/${encodeURIComponent(state.activeJdId)}`, { method: "DELETE" });
    state.activeJdId = null;
    await loadJds();
    await loadHealth();
  });

  // File Upload & Drag-Drop
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("cvFileInput");
  document.getElementById("btnBrowseFiles").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => handleFileUpload(fileInput.files));
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    handleFileUpload(e.dataTransfer.files);
  });

  // Filters
  document.getElementById("btnApplyFilter").addEventListener("click", loadCandidates);
  document.getElementById("filterLabel").addEventListener("change", loadCandidates);

  // Modal Close
  document.getElementById("btnCloseModal").addEventListener("click", () => {
    document.getElementById("detailModal").classList.add("hidden");
  });

  // Human-in-the-Loop Add Skill & Re-score
  document.getElementById("btnAddSkill").addEventListener("click", () => {
    const input = document.getElementById("hitlNewSkillInput");
    const name = input.value.trim();
    if (!name || !state.editingCv) return;
    state.editingCv.skills.push({
      name,
      category: "hard_skill",
      evidence_quote: "Added manually by HR via Human-in-the-Loop Review",
    });
    input.value = "";
    renderHitlForm();
  });

  document.getElementById("btnRescore").addEventListener("click", async () => {
    if (!state.activeCandidateDetail || !state.editingCv) return;
    const statusEl = document.getElementById("hitlStatusMsg");
    statusEl.textContent = "Re-scoring...";
    state.editingCv.total_experience_years = Number(
      document.getElementById("hitlExpInput").value || 0
    );

    try {
      const updatedMatch = await apiJson(
        `/api/candidates/${encodeURIComponent(state.activeCandidateDetail.candidate_id)}/extracted`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(state.editingCv),
        }
      );
      renderMatchResultSection(updatedMatch);
      renderEvidenceList(state.editingCv);
      statusEl.textContent = "Saved and re-scored successfully.";
      await loadCandidates();
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
    }
  });

  await loadHealth();
  await loadJds();
});

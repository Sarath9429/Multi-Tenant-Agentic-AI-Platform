/* ══════════════════════════════════════════
   api.js — Centralized API client + token management
══════════════════════════════════════════ */

const API_BASE = '';  // Same origin — FastAPI serves both API and frontend

// ─── Token Management ──────────────────────────────────────────────────
const Auth = {
  setToken(token, tenantName) {
    localStorage.setItem('ag_token', token);
    if (tenantName) localStorage.setItem('ag_tenant_name', tenantName);
  },
  getToken() { return localStorage.getItem('ag_token'); },
  getTenantName() { return localStorage.getItem('ag_tenant_name') || 'My Workspace'; },
  clear() { localStorage.removeItem('ag_token'); localStorage.removeItem('ag_tenant_name'); },
  isLoggedIn() { return !!localStorage.getItem('ag_token'); },
  requireAuth() {
    if (!this.isLoggedIn()) { window.location.href = '/login'; return false; }
    return true;
  }
};

// ─── Core fetch wrapper ────────────────────────────────────────────────
async function apiFetch(path, options = {}) {
  const token = Auth.getToken();
  const headers = { 'Content-Type': 'application/json', ...options.headers };
  if (token) headers['Authorization'] = `Bearer ${token}`;

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });

  if (res.status === 401) {
    Auth.clear();
    window.location.href = '/login';
    return;
  }

  let data;
  try { data = await res.json(); } catch { data = null; }

  if (!res.ok) {
    const msg = data?.detail || `Request failed (${res.status})`;
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
  }
  return data;
}

// ─── File upload (no Content-Type header — browser sets multipart boundary) ──
async function apiUpload(path, formData) {
  const token = Auth.getToken();
  const headers = {};
  if (token) headers['Authorization'] = `Bearer ${token}`;

  const res = await fetch(`${API_BASE}${path}`, { method: 'POST', headers, body: formData });

  let data;
  try { data = await res.json(); } catch { data = null; }

  if (!res.ok) {
    const msg = data?.detail || `Upload failed (${res.status})`;
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
  }
  return data;
}

// ─── Toast notifications ───────────────────────────────────────────────
const Toast = {
  _container: null,
  _getContainer() {
    if (!this._container) {
      this._container = document.createElement('div');
      this._container.className = 'toast-container';
      document.body.appendChild(this._container);
    }
    return this._container;
  },
  show(msg, type = 'success') {
    const icon = type === 'success' ? '✅' : '❌';
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.innerHTML = `
      <span class="toast-icon">${icon}</span>
      <span class="toast-msg">${msg}</span>
      <button class="toast-close" onclick="this.parentElement.remove()">×</button>
    `;
    this._getContainer().appendChild(el);
    setTimeout(() => el.remove(), 4000);
  },
  success(msg) { this.show(msg, 'success'); },
  error(msg)   { this.show(msg, 'error'); },
};

// ─── API Methods ───────────────────────────────────────────────────────
const API = {
  // Tenants
  createTenant: (name, slug) =>
    apiFetch('/api/v1/tenants/', { method: 'POST', body: JSON.stringify({ name, slug }) }),
  getMe: () => apiFetch('/api/v1/tenants/me'),

  // Agents
  listAgents:   ()         => apiFetch('/api/v1/agents/'),
  getAgent:     (id)       => apiFetch(`/api/v1/agents/${id}`),
  createAgent:  (payload)  => apiFetch('/api/v1/agents/', { method: 'POST', body: JSON.stringify(payload) }),
  updateAgent:  (id, data) => apiFetch(`/api/v1/agents/${id}`, { method: 'PATCH', body: JSON.stringify(data) }),
  deleteAgent:  (id)       => apiFetch(`/api/v1/agents/${id}`, { method: 'DELETE' }),
  activateAgent:(id)       => apiFetch(`/api/v1/agents/${id}/activate`, { method: 'POST' }),

  // Documents
  listDocuments: (agentId) => apiFetch(`/api/v1/agents/${agentId}/documents/`),
  getDocument:   (agentId, docId) => apiFetch(`/api/v1/agents/${agentId}/documents/${docId}`),
  uploadDocument:(agentId, file) => {
    const form = new FormData();
    form.append('file', file);
    return apiUpload(`/api/v1/agents/${agentId}/documents/upload`, form);
  },
  deleteDocument:(agentId, docId) =>
    apiFetch(`/api/v1/agents/${agentId}/documents/${docId}`, { method: 'DELETE' }),

  // RAG
  ragQuery: (agentId, query, topK = 5) =>
    apiFetch(`/api/v1/agents/${agentId}/rag/query`, {
      method: 'POST',
      body: JSON.stringify({ query, top_k: topK })
    }),
  ragStats: (agentId) => apiFetch(`/api/v1/agents/${agentId}/rag/stats`),

  // Phase 2 — Chat (SSE streaming is handled directly in chat.js via fetch ReadableStream)
  // chatStream(agentId, message, history) — see frontend/js/chat.js → sendMessage()
};

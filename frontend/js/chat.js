/* ══════════════════════════════════════════
   chat.js — Phase 2 live streaming chat engine
══════════════════════════════════════════ */

// ─── State ────────────────────────────────────────────────────────────────────
const params    = new URLSearchParams(window.location.search);
const AGENT_ID  = params.get('agent');
let   agentData = null;
let   history   = [];   // [{role, content}, ...]
let   isStreaming = false;

// ─── Init ─────────────────────────────────────────────────────────────────────
async function initChat() {
  if (!Auth.requireAuth()) return;
  if (!AGENT_ID) {
    showFatalError('No agent ID provided. Please open this page from the Dashboard.');
    return;
  }

  try {
    agentData = await API.getAgent(AGENT_ID);
    renderAgentHeader(agentData);
    showWelcomeMessage(agentData);
  } catch (e) {
    showFatalError(`Failed to load agent: ${e.message}`);
  }
}

// ─── Agent header ─────────────────────────────────────────────────────────────
function getIcon(name = '') {
  const n = name.toLowerCase();
  if (n.includes('restaurant') || n.includes('food') || n.includes('spicy')) return '🍽️';
  if (n.includes('airport')    || n.includes('flight'))                       return '✈️';
  if (n.includes('hotel'))                                                    return '🏨';
  return '🤖';
}

function renderAgentHeader(agent) {
  document.title = `Chat with ${agent.name}`;
  document.getElementById('agent-icon').textContent  = getIcon(agent.name);
  document.getElementById('agent-name').textContent  = agent.name;
  document.getElementById('agent-desc').textContent  = agent.description || 'AI Assistant';
  document.getElementById('agent-status').textContent = agent.status === 'ACTIVE' ? '● Online' : '○ Draft';
  document.getElementById('agent-status').style.color = agent.status === 'ACTIVE'
    ? 'var(--success)' : 'var(--text-muted)';
}

function showWelcomeMessage(agent) {
  const greeting = `Hi! I'm **${agent.name}**. How can I help you today?`;
  appendBotBubble(greeting, false);
}

// ─── Message bubbles ──────────────────────────────────────────────────────────
function appendUserBubble(text) {
  const container = document.getElementById('messages');
  const bubble = document.createElement('div');
  bubble.className = 'msg-row user';
  bubble.innerHTML = `
    <div class="msg-bubble user">
      <div class="msg-text">${escapeHtml(text)}</div>
      <div class="msg-time">${formatTime()}</div>
    </div>
    <div class="msg-avatar user">👤</div>
  `;
  container.appendChild(bubble);
  scrollToBottom();
}

function appendBotBubble(text, streaming = true) {
  const container = document.getElementById('messages');
  const bubble = document.createElement('div');
  const id = 'bubble-' + Date.now();
  bubble.className = 'msg-row bot';
  bubble.id = id;
  bubble.innerHTML = `
    <div class="msg-avatar bot">${agentData ? getIcon(agentData.name) : '🤖'}</div>
    <div class="msg-bubble bot">
      <div class="msg-text" id="text-${id}"></div>
      <div class="msg-time">${formatTime()}</div>
    </div>
  `;
  container.appendChild(bubble);

  if (streaming) {
    // Add typing indicator dots initially
    document.getElementById(`text-${id}`).innerHTML = `
      <div class="typing-indicator">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>`;
  } else {
    // Render markdown-lite for welcome message
    document.getElementById(`text-${id}`).innerHTML = renderMarkdownLite(text);
  }

  scrollToBottom();
  return id;
}

// Append a token to an existing streaming bubble
let streamBuffer = '';
let _rafPending = false;
function appendToken(bubbleId, token) {
  const el = document.getElementById(`text-${bubbleId}`);
  if (!el) return;

  // Clear typing indicator on first token
  if (el.querySelector('.typing-indicator')) {
    el.innerHTML = '';
    streamBuffer = '';
  }

  streamBuffer += token;

  // Batch DOM updates with requestAnimationFrame to avoid layout thrashing
  // during fast token streaming
  if (!_rafPending) {
    _rafPending = true;
    requestAnimationFrame(() => {
      el.innerHTML = renderMarkdownLite(streamBuffer);
      scrollToBottom();
      _rafPending = false;
    });
  }
}

// ─── Markdown-lite renderer ───────────────────────────────────────────────────
// Handles: **bold**, *italic*, `code`, numbered lists, bullet lists, line breaks
function renderMarkdownLite(text) {
  return text
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')  // escape HTML first
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/`(.+?)`/g, '<code>$1</code>')
    .replace(/^(\d+)\.\s+(.+)$/gm, '<div class="md-li numbered"><span class="li-num">$1.</span>$2</div>')
    .replace(/^[-•]\s+(.+)$/gm, '<div class="md-li bullet"><span class="li-dot">•</span>$1</div>')
    .replace(/\n/g, '<br>');
}

function escapeHtml(str) {
  return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function formatTime() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function scrollToBottom() {
  const container = document.getElementById('messages');
  container.scrollTop = container.scrollHeight;
}

// ─── Core: Send message ────────────────────────────────────────────────────────
async function sendMessage() {
  if (isStreaming) return;

  const input = document.getElementById('msg-input');
  const text  = input.value.trim();
  if (!text) return;

  input.value = '';
  autoResize(input);

  // Add to UI
  appendUserBubble(text);

  // Add to history BEFORE sending (user turn)
  history.push({ role: 'user', content: text });

  // Start streaming bot response
  const bubbleId = appendBotBubble('', true);
  setStreaming(true);

  let fullResponse = '';

  try {
    const token = Auth.getToken();
    const res = await fetch(`/api/v2/chat/${AGENT_ID}`, {
      method: 'POST',
      headers: {
        'Content-Type':  'application/json',
        'Authorization': `Bearer ${token}`,
      },
      body: JSON.stringify({
        message: text,
        history: history.slice(0, -1),  // All except the current user turn
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    // Read SSE stream
    const reader  = res.body.getReader();
    const decoder = new TextDecoder();
    let   buffer  = '';
    let   streamDone = false;

    while (!streamDone) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop(); // Keep incomplete line

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const data = JSON.parse(line.slice(6));

          if (data.type === 'done') {
            streamDone = true;
            break;
          }

          if (data.type === 'error') {
            appendToken(bubbleId, `\n\n⚠️ ${data.content || 'Unknown error'}`);
            streamDone = true;
            break;
          }

          if (data.type === 'tool_start') {
            appendToken(bubbleId, `\n⚙️ *Running ${data.tool_name}…*\n`);
          } else if (data.type === 'tool_result') {
            // tool results are internal — skip rendering in the bubble
          } else if (data.type === 'token') {
            const chunk = data.content || '';
            appendToken(bubbleId, chunk);
            fullResponse += chunk;
          }
        } catch { /* ignore malformed SSE lines */ }
      }
    }

  } catch (e) {
    const el = document.getElementById(`text-${bubbleId}`);
    if (el) el.innerHTML = `<span style="color:var(--danger)">⚠️ Error: ${escapeHtml(e.message)}</span>`;
    history.pop(); // Remove the failed user turn from history
  } finally {
    setStreaming(false);
    // Add completed assistant response to history
    if (fullResponse) {
      history.push({ role: 'assistant', content: fullResponse });
      // Keep history manageable (last 20 messages = 10 turns)
      if (history.length > 20) history = history.slice(-20);
    }
  }
}

// ─── UI helpers ──────────────────────────────────────────────────────────────
function setStreaming(active) {
  isStreaming = active;
  const btn = document.getElementById('send-btn');
  btn.disabled = active;
  btn.innerHTML = active
    ? '<span class="spinner-sm"></span>'
    : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>';
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 140) + 'px';
}

function showFatalError(msg) {
  document.getElementById('messages').innerHTML = `
    <div class="empty-state" style="padding:60px 20px;">
      <div class="empty-icon">⚠️</div>
      <div class="empty-title">Something went wrong</div>
      <div class="empty-desc">${msg}</div>
      <a href="/dashboard" class="btn btn-primary mt-4">← Go to Dashboard</a>
    </div>`;
}

function clearChat() {
  history = [];
  document.getElementById('messages').innerHTML = '';
  showWelcomeMessage(agentData);
}

// ─── Keyboard: Enter to send, Shift+Enter for newline ─────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const input = document.getElementById('msg-input');

  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  input.addEventListener('input', () => autoResize(input));

  // Suggested questions click
  document.querySelectorAll('.suggestion-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      input.value = chip.textContent;
      autoResize(input);
      input.focus();
    });
  });

  initChat();
});

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const logRoot = $("chat-log");
  if (!logRoot) return;

  const state = {
    loaded: false,
    busy: false,
    entries: [],
    self: null,
    language: null,
    workspace: null,
  };

  function esc(value) {
    return String(value).replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[char]));
  }

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "content-type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch (_) {
      payload = { ok: false, error: `HTTP ${response.status}` };
    }
    if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
    return payload;
  }

  function setStatus(message, kind = "info") {
    const root = $("chat-status");
    if (!root) return;
    root.textContent = message;
    root.style.color = kind === "error" ? "var(--danger)" : kind === "good" ? "var(--accent)" : "";
  }

  function setBusy(busy) {
    state.busy = busy;
    for (const id of ["chat-send-btn", "chat-accept-btn", "chat-reflect-btn"]) {
      const button = $(id);
      if (button) button.disabled = busy;
    }
  }

  // ------------------------------------------------------------------ render
  function renderSelf() {
    const root = $("chat-self");
    const narrative = $("chat-self-narrative");
    const self = state.self;
    if (!root) return;
    if (!self) {
      root.innerHTML = '<span class="muted">self-model unavailable</span>';
      return;
    }
    root.innerHTML = `
      <div class="kv"><span>name</span><b>${esc(self.name || "Twelve")}</b></div>
      <div class="kv"><span>turns</span><b>${esc(self.turns ?? 0)}</b></div>
      <div class="kv"><span>reflections</span><b>${esc(self.reflections ?? 0)}</b></div>
      <div class="kv"><span>teacher</span><b>${self.last_teacher ? "last turn" : "—"}</b></div>
    `;
    if (narrative) {
      narrative.textContent = self.last_reflection || "Ещё не рефлексировал.";
    }
  }

  function renderLanguage() {
    const root = $("chat-language");
    const language = state.language?.language;
    if (!root) return;
    if (!language) {
      root.innerHTML = '<span class="muted">model not trained yet</span>';
      return;
    }
    root.innerHTML = `
      <div class="kv"><span>chars</span><b>${esc(language.chars)}</b></div>
      <div class="kv"><span>params</span><b>${esc(language.params)}</b></div>
      <div class="kv"><span>trained</span><b>${esc(language.trained_chars)}</b></div>
      <div class="kv"><span>turns</span><b>${esc(state.language?.turns ?? 0)}</b></div>
      <div class="kv"><span>loss</span><b>${esc(language.last_loss ?? "—")}</b></div>
    `;
  }

  function renderWorkspace() {
    const root = $("chat-workspace");
    if (!root) return;
    const files = state.workspace?.files || [];
    const head = state.workspace?.workspace_root
      ? `<div class="muted small">${esc(state.workspace.workspace_root)}</div>`
      : "";
    if (!files.length) {
      root.innerHTML = head + '<span class="muted">пусто</span>';
      return;
    }
    root.innerHTML = head + files.slice(0, 20).map((row) => `
      <div class="kv"><span>${esc(row.path)}</span><b>${esc(row.size)}b</b></div>
    `).join("");
  }

  function bubble(role, text, meta = "") {
    const label = role === "user" ? "you" : "twelve";
    return `
      <div class="chat-bubble ${role}">
        <div>${esc(text)}</div>
        <div class="chat-meta">${esc(label)}${meta ? " · " + esc(meta) : ""}</div>
      </div>
    `;
  }

  function renderLog() {
    if (!state.entries.length) {
      logRoot.innerHTML = '<div class="chat-empty muted">Начни разговор. Twelve учится на твоих словах и не тренируется на своих непринятых ответах.</div>';
      return;
    }
    logRoot.innerHTML = state.entries.map((entry) => {
      const meta = `${entry.source || "bot"}${entry.accepted ? " · accepted" : ""}${entry.teacher_used ? " · teacher" : ""}`;
      return bubble("user", entry.user) + bubble("bot", entry.reply, meta);
    }).join("");
    logRoot.scrollTop = logRoot.scrollHeight;
  }

  // ------------------------------------------------------------------ loading
  async function load() {
    const [self, language, workspace, history] = await Promise.all([
      api("/api/self").catch(() => null),
      api("/api/language").catch(() => null),
      api("/api/workspace").catch(() => null),
      api("/api/chat/history?limit=40").catch(() => ({ entries: [] })),
    ]);
    state.self = self;
    state.language = language;
    state.workspace = workspace;
    state.entries = Array.isArray(history.entries) ? history.entries : [];
    state.loaded = true;
    renderSelf();
    renderLanguage();
    renderWorkspace();
    renderLog();
  }

  async function refreshPanels() {
    const [self, language, workspace] = await Promise.all([
      api("/api/self").catch(() => null),
      api("/api/language").catch(() => null),
      api("/api/workspace").catch(() => null),
    ]);
    state.self = self;
    state.language = language;
    state.workspace = workspace;
    renderSelf();
    renderLanguage();
    renderWorkspace();
  }

  // ----------------------------------------------------------------- actions
  async function send() {
    if (state.busy) return;
    const input = $("chat-input");
    const message = input?.value.trim();
    if (!message) return;
    const learn = Boolean($("chat-learn")?.checked);
    const teach = Boolean($("chat-teacher")?.checked);
    setBusy(true);
    setStatus("thinking…");
    try {
      const result = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({ message, learn, teach }),
      });
      state.entries.push({
        user: message,
        reply: result.reply,
        source: result.teacher_used ? "teacher" : "bot",
        accepted: false,
        teacher_used: result.teacher_used,
      });
      state.entries = state.entries.slice(-40);
      renderLog();
      if (input) input.value = "";
      setStatus(
        `reply · ${result.teacher_used ? "teacher" : "self"} · ${result.unknown ? "unknown" : "understood"} · trained ${result.trained}`,
        result.unknown ? "error" : "good",
      );
      await refreshPanels();
    } catch (error) {
      setStatus(`chat failed: ${error.message}`, "error");
    } finally {
      setBusy(false);
    }
  }

  async function accept() {
    if (state.busy) return;
    setBusy(true);
    setStatus("accepting…");
    try {
      const result = await api("/api/chat/accept", { method: "POST", body: "{}" });
      setStatus(result.ok ? "last reply accepted and learned" : result.reason || "nothing to accept", result.ok ? "good" : "error");
      await load();
    } catch (error) {
      setStatus(`accept failed: ${error.message}`, "error");
    } finally {
      setBusy(false);
    }
  }

  async function reflect() {
    if (state.busy) return;
    setBusy(true);
    setStatus("reflecting…");
    try {
      const result = await api("/api/self/reflect", { method: "POST", body: "{}" });
      state.self = result.self;
      renderSelf();
      setStatus("reflection written", "good");
      await refreshPanels();
    } catch (error) {
      setStatus(`reflect failed: ${error.message}`, "error");
    } finally {
      setBusy(false);
    }
  }

  // ------------------------------------------------------------------- events
  function bind() {
    $("chat-send-btn")?.addEventListener("click", send);
    $("chat-accept-btn")?.addEventListener("click", accept);
    $("chat-reflect-btn")?.addEventListener("click", reflect);
    $("chat-input")?.addEventListener("keydown", (event) => {
      if (event.key === "Enter") send();
    });
  }

  window.twelveChat = {
    activate: () => {
      if (!state.loaded) {
        load().catch((error) => setStatus(`chat load failed: ${error.message}`, "error"));
      }
      setTimeout(() => $("chat-input")?.focus(), 30);
    },
    refresh: () => (state.loaded ? refreshPanels() : Promise.resolve()),
  };

  bind();
})();

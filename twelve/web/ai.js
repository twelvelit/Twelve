(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const canvas = $("ai-graph");
  const aiView = $("ai-view");
  const brainView = $("brain-view");
  const chatView = $("chat-view");
  if (!canvas || !aiView) return;
  const ctx = canvas.getContext("2d");

  const MODULE_COLORS = {
    router: "#38bdf8",
    consilium: "#6ee7b7",
    expert: "#f59e0b",
    oracle: "#a78bfa",
  };

  const MODULE_RADIUS = {
    router: 19,
    consilium: 23,
    expert: 13,
    oracle: 10,
  };

  const EDGE_COLORS = {
    routes_to: "rgba(56,189,248,0.24)",
    proposes: "rgba(245,158,11,0.3)",
    queries: "rgba(167,139,250,0.24)",
    predicts: "rgba(167,139,250,0.34)",
    activates: "rgba(110,231,183,0.4)",
  };

  const VERDICT_ORDER = ["recommend", "inspect", "low_value", "reject"];

  const state = {
    model: null,
    nodes: [],
    edges: [],
    byId: new Map(),
    hypotheses: [],
    selectedHypothesisId: null,
    transform: { x: 0, y: 0, k: 1 },
    width: 0,
    height: 0,
    dpr: 1,
    selectedId: null,
    hoveredId: null,
    pointer: null,
    panning: null,
    alpha: 0,
    simRunning: false,
    frameRequested: false,
    busy: false,
    loaded: false,
    view: "os",
    brain: null,
    neural: null,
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

  function pretty(value, limit = 340) {
    if (value === null || value === undefined || value === "") return "—";
    let text;
    if (typeof value === "object") {
      try {
        text = JSON.stringify(value);
      } catch (_) {
        text = String(value);
      }
    } else {
      text = String(value);
    }
    return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
  }

  function fmtTime(value) {
    if (!value) return "—";
    try {
      return new Date(value * 1000).toLocaleTimeString();
    } catch (_) {
      return "—";
    }
  }

  function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
  }

  function setLog(message, kind = "info") {
    const line = $("log-line");
    if (!line) return;
    line.textContent = message;
    line.style.color = kind === "error" ? "var(--danger)" : kind === "good" ? "var(--accent)" : "";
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

  // ------------------------------------------------------------------ routing
  function setView(view) {
    const osView = $("os-view");
    if (!osView) return;
    const target = view === "ai" ? "ai" : view === "brain" ? "brain" : view === "chat" ? "chat" : "os";
    state.view = target;
    osView.classList.toggle("is-hidden", target !== "os");
    aiView.classList.toggle("is-hidden", target !== "ai");
    if (brainView) brainView.classList.toggle("is-hidden", target !== "brain");
    if (chatView) chatView.classList.toggle("is-hidden", target !== "chat");
    for (const tab of document.querySelectorAll(".view-tab")) {
      tab.classList.toggle("active", tab.dataset.view === target);
    }
    if (target === "ai") {
      if (!state.loaded) {
        loadModel().catch((error) => setLog(`AI model failed: ${error.message}`, "error"));
      }
      requestAnimationFrame(() => {
        resizeCanvas();
        fitGraph();
      });
    } else if (target === "brain") {
      window.twelveBrain?.activate?.();
    } else if (target === "chat") {
      window.twelveChat?.activate?.();
    } else {
      window.twelveBrain?.deactivate?.();
      window.dispatchEvent(new Event("resize"));
    }
  }

  function updateFocusInfo() {
    const root = $("ai-focus-info");
    const input = $("ai-focus");
    if (!root || !input) return;
    const value = input.value.trim();
    const selected = window.twelve?.getSelectedNode?.();
    if (value) {
      const node = selected && selected.id === value ? selected : null;
      if (node) {
        root.textContent = `focus: ${node.kind} · ${node.label}`;
        root.style.color = "";
      } else {
        root.textContent = `focus node id: ${value}`;
        root.style.color = "";
      }
    } else if (selected) {
      root.textContent = `global scan · OS selection: ${selected.kind} · ${selected.label}`;
      root.style.color = "var(--muted)";
    } else {
      root.textContent = "Global scan (no focus)";
      root.style.color = "var(--muted)";
    }
  }

  // ------------------------------------------------------------------ model load
  async function loadModel() {
    const model = await api("/api/ai/model");
    state.model = model;
    state.loaded = true;
    try {
      state.brain = await api("/api/brain/model");
    } catch (_) {
      state.brain = null;
    }
    try {
      state.neural = await api("/api/ai/neural");
    } catch (_) {
      state.neural = null;
    }
    setModuleGraph(model.module_graph || { nodes: [], edges: [] });
    renderModelInfo();
    renderExperts();
    renderOracles();
    renderNeural();
    renderConsilium(model.consilium || {});
    state.hypotheses = Array.isArray(model.hypotheses) ? model.hypotheses : [];
    if (!state.selectedHypothesisId || !state.hypotheses.some((item) => item.id === state.selectedHypothesisId)) {
      state.selectedHypothesisId = state.hypotheses[0]?.id || null;
    }
    renderHypotheses();
    renderHypothesisDetail();
    if (model.focus?.id && !$("ai-focus").value) {
      $("ai-focus").value = model.focus.id;
    }
    updateFocusInfo();
    if (state.view === "ai") {
      requestAnimationFrame(() => {
        resizeCanvas();
        fitGraph();
      });
    }
    setLog(`AI model loaded · ${model.model_version || "static"} · ${state.nodes.length} modules`, "good");
    return model;
  }

  function setModuleGraph(graph) {
    const previous = new Map(state.nodes.map((node) => [node.id, node]));
    const nodes = (graph.nodes || []).map((raw) => {
      const old = previous.get(raw.id);
      return {
        ...raw,
        x: old ? old.x : undefined,
        y: old ? old.y : undefined,
        vx: 0,
        vy: 0,
        anchorX: old ? old.anchorX : undefined,
        anchorY: old ? old.anchorY : undefined,
      };
    });
    const edges = (graph.edges || []).map((raw) => ({ ...raw }));
    state.nodes = nodes;
    state.edges = edges;
    state.byId = new Map(nodes.map((node) => [node.id, node]));
    seedAnchors();
    if (state.selectedId && !state.byId.has(state.selectedId)) {
      state.selectedId = null;
      renderModuleDetails(null);
    }
    $("ai-empty")?.classList.toggle("hidden", nodes.length > 0);
    startSim();
  }

  function seedAnchors() {
    const experts = state.nodes.filter((node) => node.kind === "expert");
    const oracles = state.nodes.filter((node) => node.kind === "oracle");
    for (const node of state.nodes) {
      let anchorX = 0;
      let anchorY = 0;
      if (node.kind === "router") {
        anchorX = -430;
      } else if (node.kind === "consilium") {
        anchorX = 0;
      } else if (node.kind === "expert") {
        const index = experts.indexOf(node);
        anchorX = -230;
        anchorY = (index - (experts.length - 1) / 2) * 62;
      } else if (node.kind === "oracle") {
        const index = oracles.indexOf(node);
        anchorX = 268;
        anchorY = (index - (oracles.length - 1) / 2) * 52;
      }
      node.anchorX = anchorX;
      node.anchorY = anchorY;
      if (typeof node.x !== "number" || Number.isNaN(node.x)) {
        node.x = anchorX + (Math.random() - 0.5) * 12;
        node.y = anchorY + (Math.random() - 0.5) * 12;
      }
    }
  }

  // ------------------------------------------------------------------ rendering
  function renderModelInfo() {
    const root = $("ai-model-info");
    if (!root) return;
    const model = state.model || {};
    const stats = model.stats || {};
    const routing = model.routing || {};
    const rows = [
      ["model", model.model_version || "—"],
      ["snapshot", model.snapshot_id || "—"],
      ["created", fmtTime(model.created_at)],
      ["graph", model.graph_snapshot_id || "—"],
      ["goal", model.goal || "idle"],
      ["focus", model.focus ? `${model.focus.kind} · ${model.focus.label}` : "global"],
      ["modules", `${state.nodes.length}`],
      ["active", routing.active ? routing.active.length : 0],
      ["hypotheses", stats.hypotheses ?? 0],
    ];
    root.innerHTML = rows.map(([key, value]) => `
      <div class="kv"><span class="k">${esc(key)}</span><span class="v">${esc(value)}</span></div>
    `).join("");
  }

  function renderLegend() {
    const root = $("ai-legend");
    if (!root) return;
    root.innerHTML = [
      ["router", "Thalamus"],
      ["consilium", "Consilium"],
      ["expert", "Expert"],
      ["oracle", "Oracle"],
    ].map(([kind, label]) => `
      <span><i style="background:${MODULE_COLORS[kind]}"></i>${esc(label)}</span>
    `).join("");
  }

  function renderExperts() {
    const root = $("ai-experts");
    if (!root) return;
    const experts = state.model?.experts || [];
    if (!experts.length) {
      root.innerHTML = '<span class="muted">no experts</span>';
      return;
    }
    root.innerHTML = experts.map((expert) => {
      const metrics = expert.metrics || {};
      const moduleId = `expert_${expert.id}`;
      return `
        <div class="module-card ${state.selectedId === moduleId ? "selected" : ""}" data-module-id="${esc(moduleId)}">
          <div class="module-head">
            <span class="dot" style="background:${MODULE_COLORS.expert}"></span>
            <span>${esc(expert.name)}</span>
            <span class="status ${esc(expert.status || "")}">${esc(expert.status || "ready")}</span>
          </div>
          <div class="module-sub">${esc(expert.domain)} · priority ${esc(expert.priority)}</div>
          <div class="module-metrics">
            <span>hyp <b>${esc(metrics.hypotheses ?? 0)}</b></span>
            <span>rec <b>${esc(metrics.recommended ?? 0)}</b></span>
            <span>score <b>${esc(Number(metrics.mean_score || 0).toFixed(2))}</b></span>
          </div>
        </div>
      `;
    }).join("");
    bindModuleCards(root);
  }

  function renderOracles() {
    const root = $("ai-oracles");
    if (!root) return;
    const oracles = state.model?.oracles || [];
    if (!oracles.length) {
      root.innerHTML = '<span class="muted">no oracles</span>';
      return;
    }
    root.innerHTML = oracles.map((oracle) => {
      const metrics = oracle.metrics || {};
      const moduleId = `oracle_${oracle.id}`;
      return `
        <div class="module-card ${state.selectedId === moduleId ? "selected" : ""}" data-module-id="${esc(moduleId)}">
          <div class="module-head">
            <span class="dot" style="background:${MODULE_COLORS.oracle}"></span>
            <span>${esc(oracle.name)}</span>
            <span class="status">${esc(oracle.target || "static")}</span>
          </div>
          <div class="module-sub">weight ${esc(oracle.weight)} · ${esc(oracle.version || "")}</div>
          <div class="module-metrics">
            <span>n <b>${esc(metrics.count ?? 0)}</b></span>
            <span>conf <b>${esc(Number(metrics.mean_confidence || 0).toFixed(2))}</b></span>
            <span>score <b>${esc(Number(metrics.mean_score || 0).toFixed(2))}</b></span>
          </div>
        </div>
      `;
    }).join("");
    bindModuleCards(root);
  }

  function renderNeural() {
    const root = $("ai-neural");
    if (!root) return;
    const neural = state.neural;
    if (!neural) {
      root.innerHTML = '<span class="muted">unavailable</span>';
      return;
    }
    if (!neural.trained) {
      root.innerHTML = '<span class="muted">not trained · deterministic rules still decide</span>';
      return;
    }
    const blind = neural.metrics?.blind || {};
    root.innerHTML = `
      <div class="kv"><span>enabled</span><b>${neural.enabled ? "yes" : "no"}</b></div>
      <div class="kv"><span>blind acc</span><b>${esc(blind.accuracy ?? "—")}</b></div>
      <div class="kv"><span>samples</span><b>${esc(blind.samples ?? 0)}</b></div>
      <div class="kv"><span>hidden</span><b>${esc(neural.hidden ?? "—")}</b></div>
    `;
  }

  async function trainNeural() {
    const button = $("ai-neural-btn");
    if (button) button.disabled = true;
    setLog("training neural applicability…");
    try {
      const result = await api("/api/ai/neural/train", {
        method: "POST",
        body: JSON.stringify({}),
      });
      setLog(
        `neural applicability · ${result.enabled ? "enabled" : "gate rejected"} · blind ${result.metrics?.blind?.accuracy ?? "?"}`,
        result.enabled ? "good" : "error",
      );
      await loadModel();
    } catch (error) {
      setLog(`neural training failed: ${error.message}`, "error");
    } finally {
      if (button) button.disabled = false;
    }
  }

  function bindModuleCards(root) {
    for (const card of root.querySelectorAll(".module-card")) {
      card.addEventListener("click", () => {
        selectModule(card.dataset.moduleId);
      });
    }
  }

  function renderConsilium(summary) {
    const root = $("ai-consilium");
    if (!root) return;
    const verdicts = summary.verdicts || {};
    const oracleStats = summary.oracles || {};
    const oracleRows = Object.entries(oracleStats)
      .filter(([, value]) => value && value.count)
      .map(([oracleId, value]) => `
        <div class="kv">
          <span class="k">${esc(shortOracle(oracleId))}</span>
          <span class="v">n=${esc(value.count)} · conf ${esc(Number(value.mean_confidence || 0).toFixed(2))}</span>
        </div>
      `).join("");
    root.innerHTML = `
      <div class="stat-line"><span>hypotheses</span><b>${esc(summary.hypotheses ?? 0)}</b></div>
      <div class="stat-line"><span>recommend</span><b>${esc(verdicts.recommend ?? 0)}</b></div>
      <div class="stat-line"><span>inspect</span><b>${esc(verdicts.inspect ?? 0)}</b></div>
      <div class="stat-line"><span>rejected</span><b>${esc(verdicts.reject ?? 0)}</b></div>
      <div class="stat-line"><span>mean score</span><b>${esc(Number(summary.mean_score || 0).toFixed(3))}</b></div>
      ${meter("agreement", summary.agreement ?? 0, "fill cyan")}
      ${meter("uncertainty", summary.uncertainty ?? 0, "fill warn")}
      <div class="kind-list">${oracleRows || '<span class="muted">no predictions yet</span>'}</div>
    `;
  }

  function meter(label, value, fillClass) {
    const pct = clamp(Number(value) || 0, 0, 1) * 100;
    return `
      <div class="meter">
        <div class="meter-head"><span>${esc(label)}</span><span>${pct.toFixed(0)}%</span></div>
        <div class="track"><div class="${fillClass}" style="width:${pct}%"></div></div>
      </div>
    `;
  }

  function shortOracle(oracleId) {
    const meta = (state.model?.oracles || []).find((item) => item.id === oracleId);
    return meta ? meta.name.replace(" Oracle", "") : oracleId.replace("oracle_", "");
  }

  function renderHypotheses() {
    const root = $("ai-hypotheses");
    if (!root) return;
    const hypotheses = state.hypotheses || [];
    if (!hypotheses.length) {
      root.innerHTML = '<span class="muted">No hypotheses. Run Analyze or focus a node.</span>';
      return;
    }
    root.innerHTML = hypotheses.map((hypothesis) => {
      const score = clamp(Number(hypothesis.score) || 0, 0, 1);
      const selected = hypothesis.id === state.selectedHypothesisId ? "selected" : "";
      return `
        <div class="hypothesis ${selected}" data-hyp-id="${esc(hypothesis.id)}">
          <div class="hyp-head">
            <span class="verdict ${esc(hypothesis.verdict)}">${esc(hypothesis.verdict)}</span>
            <span class="hyp-title">${esc(hypothesis.title)}</span>
          </div>
          <div class="hyp-action">${esc(hypothesis.action.action)} ${esc(hypothesis.action.target)}</div>
          <div class="hyp-row">
            <div class="scorebar"><div class="fill" style="width:${(score * 100).toFixed(1)}%"></div></div>
            <span class="score-value">${score.toFixed(3)}</span>
          </div>
        </div>
      `;
    }).join("");
    for (const card of root.querySelectorAll(".hypothesis")) {
      card.addEventListener("click", () => selectHypothesis(card.dataset.hypId));
    }
  }

  function selectHypothesis(hypothesisId) {
    state.selectedHypothesisId = hypothesisId;
    renderHypotheses();
    renderHypothesisDetail();
  }

  function renderHypothesisDetail() {
    const root = $("ai-detail");
    if (!root) return;
    const hypothesis = state.hypotheses.find((item) => item.id === state.selectedHypothesisId);
    if (!hypothesis) {
      root.innerHTML = '<span class="muted">Select a hypothesis.</span>';
      return;
    }
    const consilium = hypothesis.consilium || {};
    const action = hypothesis.action || {};
    const neural = hypothesis.neural || {};
    const applicable = consilium.applicable !== false;
    const oracleBlocks = Object.entries(hypothesis.oracles || {}).map(([oracleId, prediction]) => {
      const confidence = clamp(Number(prediction.confidence) || 0, 0, 1);
      const score = clamp(Number(prediction.score) || 0, 0, 1);
      return `
        <div class="oracle">
          <div class="oracle-head">
            <span class="dot" style="background:${MODULE_COLORS.oracle};width:8px;height:8px;border-radius:50%"></span>
            <span class="name">${esc(shortOracle(oracleId))}</span>
            <span class="conf">conf ${confidence.toFixed(2)} · score ${score.toFixed(2)}</span>
          </div>
          <div class="oracle-value">${esc(pretty(prediction.value))}</div>
          <div class="oracle-rationale">${esc(prediction.rationale || "")}</div>
          <div class="scorebar" style="margin-top:5px"><div class="fill" style="width:${(score * 100).toFixed(1)}%"></div></div>
        </div>
      `;
    }).join("");

    root.innerHTML = `
      <div class="detail-title">${esc(hypothesis.title)}</div>
      <div class="node-sub">${esc(hypothesis.expert_id)} · ${esc(hypothesis.id)}</div>
      <div class="kind-list">
        <span class="verdict ${esc(hypothesis.verdict)}">${esc(hypothesis.verdict)}</span>
        <span class="ai-tag">score ${esc(Number(hypothesis.score || 0).toFixed(3))}</span>
        <span class="ai-tag">conf ${esc(Number(consilium.confidence || 0).toFixed(2))}</span>
        <span class="ai-tag">disagree ${esc(Number(consilium.disagreement || 0).toFixed(2))}</span>
        <span class="ai-tag">uncertainty ${esc(Number(consilium.uncertainty || 0).toFixed(2))}</span>
      </div>
      <div class="feature-table" style="margin-top:8px">
        <div class="feature"><span class="k">action</span><span class="v">${esc(action.action)}</span></div>
        <div class="feature"><span class="k">target</span><span class="v">${esc(action.target)}</span></div>
        <div class="feature"><span class="k">node</span><span class="v">${esc(action.target_node_id || "—")}</span></div>
        <div class="feature"><span class="k">kind</span><span class="v">${esc(hypothesis.target_kind)}</span></div>
        ${action.modifier && action.modifier.content !== undefined ? `<div class="feature"><span class="k">content</span><span class="v">${esc(pretty(action.modifier.content, 160))}</span></div>` : ""}
      </div>
      <div class="small muted" style="margin-top:8px">${esc(hypothesis.summary || "")}</div>
      <div style="margin-top:6px">${(hypothesis.tags || []).map((tag) => `<span class="ai-tag">${esc(tag)}</span>`).join("")}</div>
      ${neural.enabled || neural.expert_value != null ? `
        <div class="neural-strip">
          <span class="ai-tag">neural ${neural.enabled ? "live" : "untrained"}</span>
          <span class="ai-tag">expert ${neural.expert_value == null ? "—" : Number(neural.expert_value).toFixed(3)}</span>
          <span class="ai-tag">support ${Number(neural.support || 0).toFixed(3)}</span>
          ${Object.entries(neural.oracles || {}).map(([head, value]) => `
            <span class="ai-tag" title="${esc(head)}">${esc(shortOracle(head))} ${Number(value).toFixed(2)}</span>
          `).join("")}
        </div>
      ` : ""}
      <div class="detail-actions">
        <button id="ai-run-primitive" class="primary" ${applicable ? "" : "disabled"}>
          ${applicable ? "Run primitive" : "Blocked by policy"}
        </button>
        <button id="ai-focus-node" class="ghost" ${action.target_node_id ? "" : "disabled"}>Focus target</button>
      </div>
      <pre id="ai-run-output" class="output ai-run-output">// sandbox output</pre>
      <div class="small muted" style="margin:8px 0 0">Oracle consilium</div>
      ${oracleBlocks || '<span class="muted">no oracle predictions</span>'}
    `;

    $("ai-run-primitive")?.addEventListener("click", async (event) => {
      const button = event.currentTarget;
      button.disabled = true;
      await runPrimitive(action.action, action.target, $("ai-run-output"), action.modifier || {});
      button.disabled = false;
    });
    $("ai-focus-node")?.addEventListener("click", () => {
      if (!action.target_node_id) return;
      const input = $("ai-focus");
      input.value = action.target_node_id;
      updateFocusInfo();
      if (window.twelve?.focusNodeById) window.twelve.focusNodeById(action.target_node_id);
      setLog(`focus set to ${action.target_node_id}`);
    });
  }

  async function runPrimitive(action, target, output, modifier = {}) {
    output.textContent = "running…";
    try {
      const result = await api("/api/action", {
        method: "POST",
        body: JSON.stringify({ action, target, modifier }),
      });
      output.textContent = JSON.stringify(result, null, 2);
      setLog(`${action} ${target} · ${result.ok ? "ok" : "blocked"}`, result.ok ? "good" : "error");
      if (window.twelve?.refreshStatus) {
        window.twelve.refreshStatus().catch(() => {});
      }
    } catch (error) {
      output.textContent = `error: ${error.message}`;
      setLog(`action failed: ${error.message}`, "error");
    }
  }

  function selectModule(moduleId) {
    state.selectedId = moduleId;
    renderModuleDetails(moduleId);
    renderExperts();
    renderOracles();
    if (moduleId) {
      const node = state.byId.get(moduleId);
      if (node) {
        state.transform.k = Math.max(1.1, state.transform.k);
        state.transform.x = state.width / 2 - node.x * state.transform.k;
        state.transform.y = state.height / 2 - node.y * state.transform.k;
      }
    }
    requestDraw();
  }

  function renderModuleDetails(moduleId) {
    const root = $("ai-module-details");
    if (!root) return;
    const node = moduleId ? state.byId.get(moduleId) : null;
    if (!node) {
      root.innerHTML = '<span class="muted">Click a module in the model graph.</span>';
      return;
    }
    const meta = node.meta || {};
    const metrics = node.metrics || {};
    const brainHead = state.brain && meta.brain_head
      ? (state.brain.heads || []).find((head) => head.id === meta.brain_head)
      : null;
    const routing = (state.model?.routing?.table || []).find((row) => row.expert_id === meta.id);
    const metaRows = [
      ["kind", node.kind],
      ["domain", node.domain],
      ["status", node.status],
      ["priority", node.priority],
      ["version", meta.version],
      ["target", meta.target],
      ["weight", meta.weight],
      ["handles", (meta.handles || []).join(", ")],
      ["description", meta.description],
      ["routing", routing ? `${routing.reason} (${routing.score})` : null],
    ].filter(([, value]) => value !== undefined && value !== null && value !== "");
    const metricRows = Object.entries(metrics).map(([key, value]) => `
      <div class="feature"><span class="k">${esc(key)}</span><span class="v">${esc(pretty(value, 120))}</span></div>
    `).join("");
    root.innerHTML = `
      <div class="node-title">
        <span class="dot" style="background:${MODULE_COLORS[node.kind] || "#64748b"}"></span>
        <h3>${esc(node.label)}</h3>
      </div>
      <div class="node-sub">${esc(node.kind)} · ${esc(node.id)}</div>
      <div class="feature-table">
        ${metaRows.map(([key, value]) => `
          <div class="feature"><span class="k">${esc(key)}</span><span class="v">${esc(pretty(value, 180))}</span></div>
        `).join("")}
        ${metricRows}
      </div>
      ${brainHead ? `
        <div class="neural-head">
          <div class="small muted">neural head · ${esc(brainHead.id)}</div>
          <div class="feature-table">
            <div class="feature"><span class="k">activation</span><span class="v">${Number(brainHead.activation || 0).toFixed(4)}</span></div>
            <div class="feature"><span class="k">bias</span><span class="v">${Number(brainHead.bias || 0).toFixed(4)}</span></div>
            <div class="feature"><span class="k">accuracy</span><span class="v">${Number((brainHead.metrics || {}).accuracy || 0).toFixed(3)}</span></div>
            <div class="feature"><span class="k">blind</span><span class="v">${Number((brainHead.blind_metrics || {}).accuracy || 0).toFixed(3)}</span></div>
          </div>
          ${(brainHead.weights || []).slice(0, 5).map((row) => `
            <div class="weight-row"><span>N${esc(row.index)}</span><div class="scorebar"><div class="fill" style="width:${Math.min(100, Math.abs(Number(row.weight) || 0) * 180).toFixed(1)}%"></div></div><span>${Number(row.weight || 0).toFixed(3)}</span></div>
          `).join("")}
          <button id="ai-open-brain" class="ghost small-btn">Open in Brain view</button>
        </div>
      ` : ""}
    `;
    $("ai-open-brain")?.addEventListener("click", () => {
      window.twelveBrain?.selectHead?.(brainHead.id);
      document.querySelector('.view-tab[data-view="brain"]')?.click();
    });
  }

  // ------------------------------------------------------------------ canvas
  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    state.width = Math.max(1, rect.width);
    state.height = Math.max(1, rect.height);
    state.dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(state.width * state.dpr);
    canvas.height = Math.floor(state.height * state.dpr);
    requestDraw();
  }

  function localPoint(event) {
    const rect = canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }

  function worldFromScreen(x, y) {
    return {
      x: (x - state.transform.x) / state.transform.k,
      y: (y - state.transform.y) / state.transform.k,
    };
  }

  function screenFromWorld(x, y) {
    return {
      x: x * state.transform.k + state.transform.x,
      y: y * state.transform.k + state.transform.y,
    };
  }

  function radiusFor(node) {
    const base = MODULE_RADIUS[node.kind] || 10;
    if (node.kind === "expert") return base + clamp(Number(node.priority) || 0, 0, 100) * 0.035;
    return base;
  }

  function findNodeAt(sx, sy) {
    let best = null;
    let bestDistance = Infinity;
    for (const node of state.nodes) {
      const point = screenFromWorld(node.x, node.y);
      const radius = Math.max(8, radiusFor(node) * state.transform.k);
      const distance = Math.hypot(point.x - sx, point.y - sy);
      if (distance <= radius + 4 && distance < bestDistance) {
        best = node;
        bestDistance = distance;
      }
    }
    return best;
  }

  function fitGraph() {
    if (!state.nodes.length) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const node of state.nodes) {
      minX = Math.min(minX, node.x);
      maxX = Math.max(maxX, node.x);
      minY = Math.min(minY, node.y);
      maxY = Math.max(maxY, node.y);
    }
    const padding = 90;
    const width = Math.max(60, maxX - minX);
    const height = Math.max(60, maxY - minY);
    const scale = clamp(Math.min(
      (state.width - padding * 2) / width,
      (state.height - padding * 2) / height,
    ), 0.18, 2.2);
    state.transform.k = scale;
    state.transform.x = state.width / 2 - ((minX + maxX) / 2) * scale;
    state.transform.y = state.height / 2 - ((minY + maxY) / 2) * scale;
    requestDraw();
  }

  function simulate() {
    const nodes = state.nodes;
    if (!nodes.length) {
      state.alpha = 0;
      return;
    }
    const count = nodes.length;
    for (let i = 0; i < count; i += 1) {
      const a = nodes[i];
      for (let j = i + 1; j < count; j += 1) {
        const b = nodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let d2 = dx * dx + dy * dy;
        if (d2 > 70000 || d2 < 0.01) continue;
        const distance = Math.sqrt(d2);
        const force = Math.min(0.8, 900 / Math.max(400, d2));
        const fx = (dx / distance) * force;
        const fy = (dy / distance) * force;
        a.vx -= fx;
        a.vy -= fy;
        b.vx += fx;
        b.vy += fy;
      }
    }

    for (const edge of state.edges) {
      const a = state.byId.get(edge.src);
      const b = state.byId.get(edge.dst);
      if (!a || !b) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const distance = Math.hypot(dx, dy) || 0.01;
      const desired = edge.kind === "routes_to" ? 128 : edge.kind === "activates" ? 190 : 112;
      const force = (distance - desired) * 0.005;
      const fx = (dx / distance) * force;
      const fy = (dy / distance) * force;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }

    for (const node of nodes) {
      if (node.kind === "router" || node.kind === "consilium") {
        node.x = node.anchorX;
        node.y = node.anchorY;
        node.vx = 0;
        node.vy = 0;
        continue;
      }
      node.vx += (node.anchorX - node.x) * 0.032;
      node.vy += (node.anchorY - node.y) * 0.032;
      node.vx *= 0.76;
      node.vy *= 0.76;
      node.x += node.vx;
      node.y += node.vy;
    }
    state.alpha *= 0.976;
  }

  function startSim() {
    state.alpha = 1;
    if (!state.simRunning) {
      state.simRunning = true;
      requestAnimationFrame(simTick);
    }
  }

  function simTick() {
    simulate();
    draw();
    if (state.alpha > 0.008) {
      requestAnimationFrame(simTick);
    } else {
      state.simRunning = false;
    }
  }

  function requestDraw() {
    if (state.frameRequested) return;
    state.frameRequested = true;
    requestAnimationFrame(() => {
      state.frameRequested = false;
      draw();
    });
  }

  function draw() {
    if (!state.width || !state.height) return;
    ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
    ctx.clearRect(0, 0, state.width, state.height);
    drawGrid();

    ctx.save();
    ctx.translate(state.transform.x, state.transform.y);
    ctx.scale(state.transform.k, state.transform.k);

    const selected = state.selectedId;
    const hovered = state.hoveredId;
    const neighbors = new Set();
    if (selected) {
      for (const edge of state.edges) {
        if (edge.src === selected) neighbors.add(edge.dst);
        if (edge.dst === selected) neighbors.add(edge.src);
      }
    }

    for (const edge of state.edges) {
      const a = state.byId.get(edge.src);
      const b = state.byId.get(edge.dst);
      if (!a || !b) continue;
      const highlighted = selected && (edge.src === selected || edge.dst === selected);
      const faint = selected && !highlighted;
      const offset = edge.kind === "queries" ? 2.2 : edge.kind === "predicts" ? -2.2 : 0;
      drawEdge(a, b, edge.kind, highlighted, faint, offset);
    }

    for (const node of state.nodes) {
      const isSelected = node.id === selected;
      const isHovered = node.id === hovered;
      const isNeighbor = neighbors.has(node.id);
      const dim = selected && !isSelected && !isNeighbor;
      const radius = radiusFor(node) + (isSelected ? 4 : isHovered ? 2 : 0);
      const color = MODULE_COLORS[node.kind] || "#64748b";

      ctx.globalAlpha = dim ? 0.24 : 1;
      if (node.kind === "expert" && node.status === "active") {
        ctx.beginPath();
        ctx.arc(node.x, node.y, radius + 4 / state.transform.k, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(110,231,183,0.55)";
        ctx.lineWidth = 1.2 / state.transform.k;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = (isSelected ? 2.4 : 1.2) / state.transform.k;
      ctx.strokeStyle = isSelected ? "#eafff8" : isHovered ? "#d7e0ea" : "rgba(4,12,18,0.9)";
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    const showLabels = state.transform.k > 0.55 || state.nodes.length <= 16;
    if (showLabels) {
      const fontSize = Math.max(8, 11 / state.transform.k);
      ctx.font = `${fontSize}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
      ctx.textBaseline = "middle";
      for (const node of state.nodes) {
        const isSelected = node.id === selected;
        const isHovered = node.id === hovered;
        if (!(isSelected || isHovered || state.transform.k > 0.55 || node.kind === "router" || node.kind === "consilium")) continue;
        const radius = radiusFor(node) + (isSelected ? 4 : isHovered ? 2 : 0);
        ctx.fillStyle = isSelected ? "#eafff8" : "rgba(215,224,234,0.78)";
        if (node.kind === "oracle") {
          ctx.textAlign = "right";
          ctx.fillText(node.label, node.x - radius - 6 / state.transform.k, node.y);
        } else {
          ctx.textAlign = "left";
          ctx.fillText(node.label, node.x + radius + 6 / state.transform.k, node.y);
        }
      }
      ctx.textAlign = "left";
    }

    ctx.restore();
    $("ai-hud").textContent = `zoom ${Math.round(state.transform.k * 100)}% · modules ${state.nodes.length} · edges ${state.edges.length}`;
  }

  function drawEdge(a, b, kind, highlighted, faint, offset) {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const distance = Math.hypot(dx, dy) || 0.01;
    const nx = -dy / distance;
    const ny = dx / distance;
    const startX = a.x + (dx / distance) * radiusFor(a) + nx * offset;
    const startY = a.y + (dy / distance) * radiusFor(a) + ny * offset;
    const endX = b.x - (dx / distance) * radiusFor(b) + nx * offset;
    const endY = b.y - (dy / distance) * radiusFor(b) + ny * offset;

    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(endX, endY);
    ctx.strokeStyle = highlighted
      ? "rgba(110,231,183,0.7)"
      : faint
        ? "rgba(148,163,184,0.05)"
        : (EDGE_COLORS[kind] || "rgba(148,163,184,0.16)");
    ctx.lineWidth = (highlighted ? 1.7 : 0.8) / state.transform.k;
    ctx.stroke();

    if (kind === "queries" || kind === "predicts") {
      const angle = Math.atan2(endY - startY, endX - startX);
      const size = 5 / state.transform.k;
      ctx.beginPath();
      ctx.moveTo(endX, endY);
      ctx.lineTo(endX - Math.cos(angle - 0.4) * size, endY - Math.sin(angle - 0.4) * size);
      ctx.lineTo(endX - Math.cos(angle + 0.4) * size, endY - Math.sin(angle + 0.4) * size);
      ctx.closePath();
      ctx.fillStyle = highlighted ? "rgba(110,231,183,0.7)" : "rgba(167,139,250,0.45)";
      ctx.fill();
    }
  }

  function drawGrid() {
    const step = 44;
    const offsetX = state.transform.x % step;
    const offsetY = state.transform.y % step;
    ctx.save();
    ctx.strokeStyle = "rgba(56,189,248,0.035)";
    ctx.lineWidth = 1;
    for (let x = offsetX; x < state.width; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, state.height);
      ctx.stroke();
    }
    for (let y = offsetY; y < state.height; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(state.width, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  // ------------------------------------------------------------------ analysis
  async function analyze() {
    if (state.busy) return;
    state.busy = true;
    const button = $("ai-analyze-btn");
    if (button) button.disabled = true;
    const focus = $("ai-focus").value.trim();
    const goal = $("ai-goal").value;
    setLog(`running experts · goal ${goal}${focus ? ` · focus ${focus}` : " · global"}`);
    try {
      const snapshot = await api("/api/ai/analyze", {
        method: "POST",
        body: JSON.stringify({
          focus_node_id: focus || null,
          goal,
          max_hypotheses: 16,
        }),
      });
      state.hypotheses = snapshot.hypotheses || [];
      state.selectedHypothesisId = state.hypotheses[0]?.id || null;
      await loadModel();
      state.hypotheses = snapshot.hypotheses || state.hypotheses;
      if (!state.selectedHypothesisId || !state.hypotheses.some((item) => item.id === state.selectedHypothesisId)) {
        state.selectedHypothesisId = state.hypotheses[0]?.id || null;
      }
      renderHypotheses();
      renderHypothesisDetail();
      setLog(
        `analysis complete · ${state.hypotheses.length} hypotheses · agreement ${Number(snapshot.consilium?.agreement || 0).toFixed(2)}`,
        "good",
      );
    } catch (error) {
      setLog(`analysis failed: ${error.message}`, "error");
    } finally {
      state.busy = false;
      if (button) button.disabled = false;
    }
  }

  async function runAgent() {
    if (state.busy) return;
    state.busy = true;
    const button = $("agent-run-btn");
    if (button) button.disabled = true;
    const goal = $("agent-goal")?.value || "recon";
    const maxSteps = Math.max(1, Math.min(12, Number($("agent-steps")?.value || 5)));
    const focus = $("ai-focus")?.value.trim() || null;
    const output = $("agent-output");
    if (output) output.textContent = "running bounded agent…";
    setLog(`agent run · goal ${goal} · max steps ${maxSteps}`);
    try {
      const result = await api("/api/agent/run", {
        method: "POST",
        body: JSON.stringify({ goal, max_steps: maxSteps, focus_node_id: focus }),
      });
      if (output) {
        output.textContent = (result.steps || []).map((step, index) => {
          const status = step.ok ? "ok" : (step.allowed ? "failed" : "blocked");
          return `${index + 1}. ${step.action} ${step.target} -> ${status}${step.error ? ` (${step.error})` : ""}`;
        }).join("\n") || "No safe hypotheses selected.";
      }
      setLog(`agent done · ${result.succeeded}/${result.executed} succeeded · report ${result.report_path || "not saved"}`, "good");
      await loadModel();
    } catch (error) {
      if (output) output.textContent = `error: ${error.message}`;
      setLog(`agent failed: ${error.message}`, "error");
    } finally {
      state.busy = false;
      if (button) button.disabled = false;
    }
  }

  // ------------------------------------------------------------------ events
  function bindEvents() {
    for (const tab of document.querySelectorAll(".view-tab")) {
      tab.addEventListener("click", () => setView(tab.dataset.view));
    }
    if (window.twelve && window.twelve.getSelectedNode) {
      window.addEventListener("twelve:select", () => updateFocusInfo());
    }
    window.addEventListener("twelve:brain-head", (event) => {
      const head = event.detail?.head;
      if (!head) return;
      const node = state.nodes.find((item) => item.meta?.brain_head === head || item.id === head);
      if (node) selectModule(node.id);
    });

    $("ai-analyze-btn")?.addEventListener("click", analyze);
    $("agent-run-btn")?.addEventListener("click", runAgent);
    $("ai-neural-btn")?.addEventListener("click", trainNeural);
    $("ai-fit-btn")?.addEventListener("click", fitGraph);
    $("ai-use-selected")?.addEventListener("click", () => {
      const node = window.twelve?.getSelectedNode?.();
      if (!node) {
        setLog("no OS node selected", "error");
        return;
      }
      $("ai-focus").value = node.id;
      updateFocusInfo();
      setLog(`focus set to ${node.kind} · ${node.label}`);
    });
    $("ai-focus")?.addEventListener("input", updateFocusInfo);
    $("ai-focus")?.addEventListener("keydown", (event) => {
      if (event.key === "Enter") analyze();
    });

    canvas.addEventListener("pointerdown", (event) => {
      const point = localPoint(event);
      const node = findNodeAt(point.x, point.y);
      canvas.setPointerCapture(event.pointerId);
      if (node) {
        selectModule(node.id);
        const world = worldFromScreen(point.x, point.y);
        state.pointer = { id: node.id, dx: node.x - world.x, dy: node.y - world.y };
      } else {
        state.panning = { sx: point.x, sy: point.y, tx: state.transform.x, ty: state.transform.y };
      }
      canvas.classList.add("dragging");
    });

    canvas.addEventListener("pointermove", (event) => {
      const point = localPoint(event);
      if (state.pointer) {
        const world = worldFromScreen(point.x, point.y);
        const node = state.byId.get(state.pointer.id);
        if (node) {
          node.x = world.x + state.pointer.dx;
          node.y = world.y + state.pointer.dy;
          node.anchorX = node.x;
          node.anchorY = node.y;
          startSim();
        }
        return;
      }
      if (state.panning) {
        state.transform.x = state.panning.tx + (point.x - state.panning.sx);
        state.transform.y = state.panning.ty + (point.y - state.panning.sy);
        requestDraw();
        return;
      }
      const node = findNodeAt(point.x, point.y);
      const next = node ? node.id : null;
      if (next !== state.hoveredId) {
        state.hoveredId = next;
        canvas.style.cursor = next ? "pointer" : "grab";
        requestDraw();
      }
    });

    const endPointer = () => {
      state.pointer = null;
      state.panning = null;
      canvas.classList.remove("dragging");
      startSim();
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);

    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const point = localPoint(event);
      const world = worldFromScreen(point.x, point.y);
      const factor = Math.exp(-event.deltaY * 0.0012);
      const nextScale = clamp(state.transform.k * factor, 0.18, 4);
      state.transform.k = nextScale;
      state.transform.x = point.x - world.x * nextScale;
      state.transform.y = point.y - world.y * nextScale;
      requestDraw();
    }, { passive: false });

    canvas.addEventListener("dblclick", (event) => {
      const point = localPoint(event);
      const node = findNodeAt(point.x, point.y);
      if (node) selectModule(node.id);
      else fitGraph();
    });

    window.addEventListener("resize", () => {
      if (state.view === "ai") resizeCanvas();
    });
    if (window.ResizeObserver) {
      new ResizeObserver(() => {
        if (state.view === "ai") resizeCanvas();
      }).observe(canvas.parentElement);
    }
    window.addEventListener("keydown", (event) => {
      if (state.view !== "ai") return;
      if (event.target.matches("input, select, textarea")) return;
      if (event.key === "Escape") {
        state.selectedId = null;
        renderModuleDetails(null);
        renderExperts();
        renderOracles();
        requestDraw();
      }
      if (event.key.toLowerCase() === "f") fitGraph();
    });
  }

  function init() {
    bindEvents();
    resizeCanvas();
    renderLegend();
    updateFocusInfo();
    setView(
      window.location.hash === "#ai"
        ? "ai"
        : window.location.hash === "#brain"
          ? "brain"
          : "os",
    );
  }

  init();
})();

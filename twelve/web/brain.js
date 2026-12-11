(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const canvas = $("brain-graph");
  const view = $("brain-view");
  if (!canvas || !view) return;
  const ctx = canvas.getContext("2d");

  const COLORS = {
    input: "#38bdf8",
    neuron: "#f59e0b",
    expert: "#fb7185",
    oracle: "#a78bfa",
    golden: "#fbbf24",
    edge: "rgba(148,163,184,1)",
  };
  const INPUT_PALETTE = [
    "#38bdf8", "#22d3ee", "#2dd4bf", "#a3e635",
    "#f59e0b", "#fb923c", "#f472b6", "#c084fc",
  ];
  const EVENT_COLORS = {
    init: "#fbbf24",
    train: "#38bdf8",
    evolve_start: "#a78bfa",
    evolve: "#a78bfa",
    evolve_done: "#6ee7b7",
    llm_audit: "#22d3ee",
    audit: "#6ee7b7",
    backup: "#f59e0b",
    restore: "#fb7185",
    quarantine: "#fb7185",
    immune: "#f97316",
    module_promote: "#22d3ee",
    primitive_promote: "#2dd4bf",
    action: "#94a3b8",
  };

  const state = {
    model: null,
    foundry: null,
    actionLog: [],
    nodes: [],
    edges: [],
    byId: new Map(),
    transform: { x: 0, y: 0, k: 1 },
    width: 0,
    height: 0,
    dpr: 1,
    selectedId: null,
    hoveredId: null,
    panning: null,
    pointerDown: null,
    busy: false,
    loaded: false,
    active: false,
    raf: 0,
    fitDone: false,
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

  function num(value, digits = 3) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : "—";
  }

  function pct(value) {
    return `${(Math.max(0, Math.min(1, Number(value) || 0)) * 100).toFixed(1)}%`;
  }

  function fmtTime(value) {
    if (!value) return "—";
    try {
      return new Date(value * 1000).toLocaleString();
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

  // ------------------------------------------------------------------ graph
  function buildGraph(model) {
    const groups = model.input_groups || [];
    const neurons = model.neurons || [];
    const heads = model.heads || [];
    const previous = new Map(state.nodes.map((node) => [node.id, node]));
    const nodes = [];
    const edges = [];
    const featureToGroup = new Map();

    for (const group of groups) {
      for (const feature of group.features || []) featureToGroup.set(feature.name, group.id);
    }

    const rows = Math.max(neurons.length, groups.length, heads.length, 1);
    const span = Math.max(300, (rows - 1) * 34);
    const yAt = (index, count) => {
      if (count <= 1) return 0;
      return -span / 2 + (span * index) / (count - 1);
    };

    groups.forEach((group, index) => {
      const id = `group:${group.id}`;
      const seed = previous.get(id);
      nodes.push({
        id,
        kind: "input",
        label: group.label,
        group,
        x: seed?.x ?? -70,
        y: seed?.y ?? yAt(index, groups.length),
        r: 11,
        color: INPUT_PALETTE[index % INPUT_PALETTE.length],
      });
    });

    neurons.forEach((neuron, index) => {
      const id = neuron.id;
      const seed = previous.get(id);
      nodes.push({
        id,
        kind: "neuron",
        label: neuron.label,
        neuron,
        x: seed?.x ?? 310,
        y: seed?.y ?? yAt(index, neurons.length),
        r: 7,
        color: COLORS.neuron,
      });
    });

    heads.forEach((head, index) => {
      const id = head.id;
      const seed = previous.get(id);
      nodes.push({
        id,
        kind: head.kind === "expert" ? "expert" : "oracle",
        label: head.label,
        head,
        x: seed?.x ?? 650,
        y: seed?.y ?? yAt(index, heads.length),
        r: head.kind === "expert" ? 12 : 10,
        color: head.kind === "expert" ? COLORS.expert : COLORS.oracle,
      });
    });

    const nodeIds = new Set(nodes.map((node) => node.id));
    const pushEdge = (src, dst, weight, domain) => {
      if (!nodeIds.has(src) || !nodeIds.has(dst)) return;
      const key = `${src}->${dst}`;
      const existing = edges.find((edge) => edge.key === key);
      if (existing) {
        existing.weight += weight;
        existing.abs += Math.abs(weight);
        return;
      }
      edges.push({ key, src, dst, weight, abs: Math.abs(weight), domain });
    };

    for (const neuron of neurons) {
      for (const row of (neuron.incoming || []).slice(0, 6)) {
        const groupId = featureToGroup.get(row.feature);
        if (!groupId) continue;
        pushEdge(`group:${groupId}`, neuron.id, Number(row.weight) || 0, "input");
      }
    }
    for (const head of heads) {
      for (const row of (head.weights || []).slice(0, 8)) {
        pushEdge(`neuron_${row.index}`, head.id, Number(row.weight) || 0, "output");
      }
    }

    state.nodes = nodes;
    state.edges = edges;
    state.byId = new Map(nodes.map((node) => [node.id, node]));
    if (state.selectedId && !state.byId.has(state.selectedId)) state.selectedId = null;
    if (state.hoveredId && !state.byId.has(state.hoveredId)) state.hoveredId = null;
  }

  function activationFor(node) {
    if (node.kind === "neuron") return clamp(Number(node.neuron.activation) || 0, -1, 1);
    if (node.kind === "expert" || node.kind === "oracle") {
      return clamp(Number(node.head.activation) || 0, 0, 1);
    }
    if (node.kind === "input") {
      const features = node.group.features || [];
      if (!features.length) return 0;
      return features.reduce((sum, row) => sum + (Number(row.value) || 0), 0) / features.length;
    }
    return 0;
  }

  // ------------------------------------------------------------------ panels
  function renderInfo() {
    const root = $("brain-info");
    if (!root || !state.model) return;
    const status = state.model.status || {};
    const topology = status.topology || {};
    const architecture = status.architecture || {};
    const rows = [
      ["current", status.current_id],
      ["kind", status.kind],
      ["trained", status.trained ? "yes" : "no"],
      ["efficiency", num(status.efficiency, 4)],
      ["accuracy", num(status.accuracy, 4)],
      ["blind", num(status.blind_accuracy, 4)],
      ["calibration", num(status.calibration_error, 4)],
      ["hidden", topology.hidden],
      ["params", topology.params],
      ["sparsity", num(topology.sparsity, 4)],
      ["weight norm", num(topology.weight_norm, 3)],
      ["architecture", architecture.version],
      ["modules", (architecture.modules || []).join(", ") || "none"],
      ["pending", (architecture.pending || []).join(", ") || "none"],
      ["deltas", status.deltas],
      ["backups", status.backups],
      ["quarantine", status.quarantine],
    ].filter(([, value]) => value !== undefined && value !== null && value !== "");
    root.innerHTML = rows.map(([key, value]) => `
      <div class="feature"><span class="k">${esc(key)}</span><span class="v">${esc(value)}</span></div>
    `).join("");
  }

  function renderGolden() {
    const root = $("brain-golden");
    if (!root || !state.model) return;
    const golden = state.model.status?.golden || {};
    const currentId = state.model.status?.current_id;
    root.innerHTML = `
      <div class="golden-head">
        <span class="dot" style="background:${COLORS.golden}"></span>
        <span class="golden-label">${esc(golden.id || "golden_base")}</span>
        ${currentId === (golden.id || "golden_base") ? '<span class="ai-tag">current</span>' : ""}
      </div>
      <div class="golden-metrics">
        <span>eff ${num(golden.efficiency, 4)}</span>
        <span>acc ${num(golden.accuracy, 4)}</span>
        <span>blind ${num(golden.blind_accuracy, 4)}</span>
      </div>
      <div class="scorebar"><div class="fill" style="width:${pct(golden.efficiency).replace("%", "")}%"></div></div>
      <button class="ghost small-btn" id="brain-golden-restore">Restore Golden Base</button>
    `;
    $("brain-golden-restore")?.addEventListener("click", () => restore(golden.id || "golden_base"));
  }

  function renderBackups() {
    const root = $("brain-backups");
    if (!root || !state.model) return;
    const backups = state.model.backups || [];
    const count = $("brain-backup-count");
    if (count) count.textContent = `${backups.length} checkpoint(s)`;
    if (!backups.length) {
      root.innerHTML = '<span class="muted">No backups.</span>';
      return;
    }
    root.innerHTML = backups.map((backup) => `
      <div class="backup ${backup.current ? "current" : ""} ${backup.golden ? "golden" : ""} ${backup.quarantined ? "quarantined" : ""}">
        <div class="backup-head">
          <span class="dot" style="background:${backup.golden ? COLORS.golden : backup.current ? "var(--accent)" : "var(--muted)"}"></span>
          <span class="backup-label" title="${esc(backup.id)}">${esc(backup.label || backup.id)}</span>
          <span class="backup-kind">${esc(backup.kind)}</span>
          ${backup.quarantined ? '<span class="pill warn">quarantined</span>' : ""}
        </div>
        <div class="backup-meta">
          <span>eff ${num(backup.efficiency, 3)}</span>
          <span>blind ${num(backup.blind_accuracy, 3)}</span>
          <span>h ${esc(backup.hidden)}</span>
          <span>p ${esc(backup.params)}</span>
        </div>
        <div class="scorebar"><div class="fill" style="width:${pct(backup.efficiency).replace("%", "")}%"></div></div>
        <div class="backup-foot">
          <span class="muted small">${esc(fmtTime(backup.created_at))}</span>
          <span class="backup-actions">
            ${!backup.golden && !backup.quarantined ? `<button class="ghost small-btn" data-quarantine="${esc(backup.id)}" data-current="${backup.current ? "1" : ""}">Quarantine</button>` : ""}
            <button class="ghost small-btn" data-restore="${esc(backup.id)}">${backup.golden ? "Restore" : "Restore"}</button>
          </span>
        </div>
      </div>
    `).join("");
    for (const button of root.querySelectorAll("[data-restore]")) {
      button.addEventListener("click", () => restore(button.dataset.restore));
    }
    for (const button of root.querySelectorAll("[data-quarantine]")) {
      button.addEventListener("click", () =>
        quarantineLine(button.dataset.quarantine, button.dataset.current === "1"),
      );
    }
  }

  function renderQuarantine() {
    const root = $("brain-quarantine");
    if (!root || !state.model) return;
    const rows = state.model.quarantine || [];
    const count = $("brain-quarantine-count");
    if (count) count.textContent = `${rows.length} line(s)`;
    if (!rows.length) {
      root.innerHTML = '<span class="muted">No quarantined lines.</span>';
      return;
    }
    root.innerHTML = rows.slice(0, 20).map((row) => `
      <div class="backup quarantined">
        <div class="backup-head">
          <span class="dot" style="background:#fb7185"></span>
          <span class="backup-label" title="${esc(row.id)}">${esc(row.backup_id || row.id)}</span>
          <span class="backup-kind">${esc(row.category)}</span>
        </div>
        <div class="backup-meta">
          <span>${esc(row.status)}</span>
          <span>eff ${num(row.metrics?.efficiency, 3)}</span>
          <span>blind ${num(row.metrics?.blind_accuracy, 3)}</span>
        </div>
        ${row.bisection ? `<div class="muted small">bisect ${esc(row.bisection.metric || "?")} · first bad ${esc(row.bisection.first_true?.id || "?")} · stable ${esc(row.bisection.last_false?.id || "golden_base")}</div>` : ""}
        <div class="backup-foot">
          <span class="muted small">${esc(row.reason || "")}</span>
          <span class="muted small">${row.restored_to ? `→ ${esc(row.restored_to)}` : ""}</span>
        </div>
      </div>
    `).join("");
  }

  function renderFoundry() {
    const root = $("brain-foundry");
    const moduleSelect = $("brain-foundry-module");
    const primitiveSelect = $("brain-foundry-primitive");
    const count = $("brain-foundry-count");
    const foundry = state.foundry;
    if (!root || !foundry) return;
    const modules = foundry.modules?.candidates || [];
    const primitives = foundry.primitives?.candidates || [];
    if (count) {
      count.textContent = `${foundry.modules?.registered?.length || 0} module(s) · ${foundry.primitives?.registered?.length || 0} primitive(s)`;
    }
    if (moduleSelect && moduleSelect.options.length === 0) {
      moduleSelect.innerHTML = modules.map((row) => `<option value="${esc(row.id)}">${esc(row.id)}</option>`).join("");
    }
    if (primitiveSelect && primitiveSelect.options.length === 0) {
      primitiveSelect.innerHTML = primitives.map((row) => `<option value="${esc(row.action)}">${esc(row.action)}</option>`).join("");
    }
    const rows = [
      ...modules.map((row) => ({
        kind: "module",
        id: row.id,
        valid: row.valid,
        registered: row.registered,
        template: row.template,
      })),
      ...primitives.map((row) => ({
        kind: "primitive",
        id: row.action,
        valid: row.valid,
        registered: row.registered,
        template: row.template,
      })),
    ];
    root.innerHTML = rows.map((row) => `
      <div class="foundry-row ${row.registered ? "registered" : ""}">
        <span class="pill ${row.valid ? "" : "warn"}">${esc(row.kind)}</span>
        <span class="foundry-id">${esc(row.id)}</span>
        <span class="muted small">${esc(row.template)}</span>
        <span class="muted small">${row.registered ? "registered" : "candidate"}</span>
      </div>
    `).join("") || '<span class="muted">No foundry candidates.</span>';
  }

  function renderFeatures() {
    const root = $("brain-features");
    if (!root || !state.model) return;
    const groups = state.model.input_groups || [];
    root.innerHTML = groups.map((group, index) => `
      <details class="feature-group" ${index === 0 ? "open" : ""}>
        <summary>
          <span class="dot" style="background:${INPUT_PALETTE[index % INPUT_PALETTE.length]}"></span>
          ${esc(group.label)}
          <span class="muted small">${(group.features || []).length} features</span>
        </summary>
        <div class="feature-sub">${esc(group.description || "")}</div>
        ${(group.features || []).map((feature) => `
          <div class="feature-row">
            <span class="feature-name" title="${esc(feature.name)}">${esc(feature.name)}</span>
            <div class="scorebar"><div class="fill" style="width:${pct(feature.value).replace("%", "")}%"></div></div>
            <span class="feature-value">${num(feature.value, 2)}</span>
          </div>
        `).join("")}
      </details>
    `).join("");
  }

  function renderChain() {
    const root = $("brain-chain");
    if (!root || !state.model) return;
    const events = (state.model.events || []).map((event) => ({
      ts: event.ts,
      type: event.type,
      message: event.message,
      data: event.data || {},
    }));
    const actions = (state.actionLog || []).map((entry) => ({
      ts: entry.ts,
      type: "action",
      message: `${entry.ok ? "ok" : "blocked"} · ${entry.action} ${entry.target || ""}`,
      data: entry,
    }));
    const rows = [...events, ...actions].sort((a, b) => (b.ts || 0) - (a.ts || 0)).slice(0, 60);
    if (!rows.length) {
      root.innerHTML = '<span class="muted">No events yet.</span>';
      return;
    }
    root.innerHTML = rows.map((row) => `
      <div class="event">
        <span class="event-dot" style="background:${EVENT_COLORS[row.type] || "#64748b"}"></span>
        <div class="event-body">
          <div class="event-msg">${esc(row.message || row.type)}</div>
          <div class="event-meta">${esc(row.type)} · ${esc(fmtTime(row.ts))}</div>
        </div>
      </div>
    `).join("");
  }

  function renderLegend() {
    const root = $("brain-legend");
    if (!root) return;
    root.innerHTML = `
      <span><i style="background:${COLORS.input}"></i>feature group</span>
      <span><i style="background:${COLORS.neuron}"></i>hidden neuron</span>
      <span><i style="background:${COLORS.expert}"></i>expert head</span>
      <span><i style="background:${COLORS.oracle}"></i>oracle head</span>
      <span><i style="background:${COLORS.golden}"></i>golden base</span>
    `;
  }

  function updateHud() {
    const hud = $("brain-hud");
    if (!hud || !state.model) return;
    const brain = state.model.brain || {};
    const topology = state.model.status?.topology || {};
    hud.innerHTML = `
      <span>${esc(brain.hidden ?? topology.hidden ?? 0)} neurons</span>
      <span>${esc((brain.heads || []).length)} heads</span>
      <span>${esc(brain.param_count ?? topology.params ?? 0)} params</span>
      <span>${esc(num(brain.sparsity, 3))} sparsity</span>
      <span>${esc(state.edges.length)} edges</span>
    `;
  }

  function renderAll() {
    renderInfo();
    renderGolden();
    renderBackups();
    renderQuarantine();
    renderFoundry();
    renderFeatures();
    renderChain();
    renderLegend();
    updateHud();
    renderDetails();
  }

  // ------------------------------------------------------------------ details
  function bar(value, color, scale = 1) {
    const width = clamp((Number(value) || 0) * scale, 0, 1) * 100;
    return `<div class="scorebar"><div class="fill" style="width:${width.toFixed(1)}%;background:${color}"></div></div>`;
  }

  function renderDetails() {
    const root = $("brain-details");
    if (!root) return;
    const node = state.selectedId ? state.byId.get(state.selectedId) : null;
    if (!node) {
      root.innerHTML = '<span class="muted">Click a neuron, head or feature group.</span>';
      return;
    }
    if (node.kind === "input") {
      const group = node.group;
      root.innerHTML = `
        <div class="node-title">
          <span class="dot" style="background:${node.color}"></span>
          <h3>${esc(group.label)}</h3>
        </div>
        <div class="node-sub">feature group · ${esc(group.id)}</div>
        <div class="small muted">${esc(group.description || "")}</div>
        <div class="feature-table" style="margin-top:8px">
          ${(group.features || []).map((feature) => `
            <div class="feature-row">
              <span class="feature-name">${esc(feature.name)}</span>
              ${bar(feature.value, node.color)}
              <span class="feature-value">${num(feature.value, 2)}</span>
            </div>
          `).join("")}
        </div>
      `;
      return;
    }
    if (node.kind === "neuron") {
      const neuron = node.neuron;
      const outgoing = Object.entries(neuron.outgoing || {}).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
      root.innerHTML = `
        <div class="node-title">
          <span class="dot" style="background:${node.color}"></span>
          <h3>${esc(neuron.label)}</h3>
        </div>
        <div class="node-sub">hidden neuron · ${esc(neuron.id)}</div>
        <div class="feature-table" style="margin-top:8px">
          <div class="feature"><span class="k">bias</span><span class="v">${num(neuron.bias, 4)}</span></div>
          <div class="feature"><span class="k">activation</span><span class="v">${num(neuron.activation, 4)}</span></div>
          <div class="feature"><span class="k">incoming norm</span><span class="v">${num(neuron.incoming_norm, 4)}</span></div>
        </div>
        <div class="small muted" style="margin-top:8px">Top incoming features</div>
        ${(neuron.incoming || []).map((row) => `
          <div class="weight-row">
            <span title="${esc(row.feature)}">${esc(shortFeature(row.feature))}</span>
            ${bar(Math.abs(row.weight), node.color, 3)}
            <span>${num(row.weight, 3)}</span>
          </div>
        `).join("")}
        <div class="small muted" style="margin-top:8px">Outgoing to heads</div>
        ${outgoing.map(([head, weight]) => `
          <div class="weight-row">
            <span title="${esc(head)}">${esc(shortHead(head))}</span>
            ${bar(Math.abs(weight), node.color, 3)}
            <span>${num(weight, 3)}</span>
          </div>
        `).join("")}
      `;
      return;
    }
    const head = node.head;
    const metrics = head.metrics || {};
    const blind = head.blind_metrics || {};
    root.innerHTML = `
      <div class="node-title">
        <span class="dot" style="background:${node.color}"></span>
        <h3>${esc(head.label)}</h3>
      </div>
      <div class="node-sub">${esc(head.kind)} head · ${esc(head.id)}</div>
      ${head.module ? `<div class="node-sub">module · ${esc(head.module.id)} · ${esc(head.module.description)}</div>` : ""}
      <div class="feature-table" style="margin-top:8px">
        <div class="feature"><span class="k">activation</span><span class="v">${num(head.activation, 4)}</span></div>
        <div class="feature"><span class="k">bias</span><span class="v">${num(head.bias, 4)}</span></div>
        <div class="feature"><span class="k">accuracy</span><span class="v">${num(metrics.accuracy, 3)}</span></div>
        <div class="feature"><span class="k">blind accuracy</span><span class="v">${num(blind.accuracy, 3)}</span></div>
        <div class="feature"><span class="k">loss</span><span class="v">${num(metrics.loss, 3)}</span></div>
        <div class="feature"><span class="k">brier</span><span class="v">${num(metrics.brier, 3)}</span></div>
        <div class="feature"><span class="k">positive rate</span><span class="v">${num(metrics.positive_rate, 3)}</span></div>
      </div>
      <div class="small muted" style="margin-top:8px">Top incoming neurons</div>
      ${(head.weights || []).slice(0, 8).map((row) => `
        <div class="weight-row">
          <span>N${esc(row.index)}</span>
          ${bar(Math.abs(row.weight), node.color, 3)}
          <span>${num(row.weight, 3)}</span>
        </div>
      `).join("")}
      <button class="ghost small-btn" id="brain-open-ai">Open in AI Model</button>
    `;
    $("brain-open-ai")?.addEventListener("click", () => {
      document.querySelector('.view-tab[data-view="ai"]')?.click();
      window.dispatchEvent(new CustomEvent("twelve:brain-head", { detail: { head: head.id } }));
    });
  }

  function shortFeature(name) {
    return String(name || "").replace(/^action:/, "a:").replace(/^kind:/, "k:");
  }

  function shortHead(head) {
    return String(head || "").replace(/^expert_/, "").replace(/^oracle_/, "");
  }

  // ------------------------------------------------------------------ canvas
  function resize() {
    const rect = canvas.getBoundingClientRect();
    state.dpr = window.devicePixelRatio || 1;
    state.width = Math.max(1, rect.width);
    state.height = Math.max(1, rect.height);
    canvas.width = Math.round(state.width * state.dpr);
    canvas.height = Math.round(state.height * state.dpr);
    ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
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

  function findNodeAt(sx, sy) {
    let best = null;
    let bestDistance = Infinity;
    for (const node of state.nodes) {
      const point = screenFromWorld(node.x, node.y);
      const radius = node.r * state.transform.k + 6;
      const dx = point.x - sx;
      const dy = point.y - sy;
      const distance = Math.hypot(dx, dy);
      if (distance <= radius && distance < bestDistance) {
        best = node;
        bestDistance = distance;
      }
    }
    return best;
  }

  function fitGraph() {
    if (!state.nodes.length) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const node of state.nodes) {
      minX = Math.min(minX, node.x - node.r - 60);
      maxX = Math.max(maxX, node.x + node.r + 130);
      minY = Math.min(minY, node.y - node.r - 20);
      maxY = Math.max(maxY, node.y + node.r + 20);
    }
    const pad = 26;
    const kx = (state.width - pad * 2) / Math.max(1, maxX - minX);
    const ky = (state.height - pad * 2) / Math.max(1, maxY - minY);
    const k = clamp(Math.min(kx, ky), 0.18, 2.2);
    state.transform.k = k;
    state.transform.x = state.width / 2 - ((minX + maxX) / 2) * k;
    state.transform.y = state.height / 2 - ((minY + maxY) / 2) * k;
    requestDraw();
  }

  function connected(nodeId) {
    const ids = new Set([nodeId]);
    for (const edge of state.edges) {
      if (edge.src === nodeId) ids.add(edge.dst);
      if (edge.dst === nodeId) ids.add(edge.src);
    }
    return ids;
  }

  function draw() {
    if (!state.width || !state.height) return;
    ctx.clearRect(0, 0, state.width, state.height);
    drawGrid();
    const hovered = state.hoveredId ? connected(state.hoveredId) : null;
    const selected = state.selectedId ? connected(state.selectedId) : null;
    const time = performance.now() / 1000;

    for (const edge of state.edges) {
      const a = state.byId.get(edge.src);
      const b = state.byId.get(edge.dst);
      if (!a || !b) continue;
      const p1 = screenFromWorld(a.x, a.y);
      const p2 = screenFromWorld(b.x, b.y);
      const magnitude = clamp(edge.abs, 0, 0.6);
      const focused = (hovered && hovered.has(edge.src) && hovered.has(edge.dst))
        || (selected && selected.has(edge.src) && selected.has(edge.dst));
      const dimmed = (hovered || selected) && !focused;
      const alpha = dimmed ? 0.025 : 0.07 + magnitude * 0.55;
      ctx.strokeStyle = `rgba(148,163,184,${alpha})`;
      ctx.lineWidth = 0.5 + magnitude * 2.4;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
      if (magnitude > 0.12 && !dimmed) {
        const phase = ((time * 0.32 + (edge.src.length * 0.13 + edge.dst.length * 0.07)) % 1);
        const px = p1.x + (p2.x - p1.x) * phase;
        const py = p1.y + (p2.y - p1.y) * phase;
        ctx.fillStyle = edge.domain === "input"
          ? `rgba(56,189,248,${0.16 + magnitude * 0.6})`
          : `rgba(251,113,133,${0.16 + magnitude * 0.6})`;
        ctx.beginPath();
        ctx.arc(px, py, clamp(magnitude * 4, 1, 2.6), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    for (const node of state.nodes) {
      const point = screenFromWorld(node.x, node.y);
      const radius = node.r * state.transform.k;
      const activation = activationFor(node);
      if (radius < 1.5) continue;
      const isSelected = state.selectedId === node.id;
      const isHovered = state.hoveredId === node.id;
      if (node.kind === "neuron" || node.kind === "expert" || node.kind === "oracle") {
        ctx.beginPath();
        ctx.arc(point.x, point.y, radius + 3 + Math.abs(activation) * 7, 0, Math.PI * 2);
        ctx.fillStyle = hexAlpha(node.color, 0.06 + Math.abs(activation) * 0.18);
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
      const intensity = node.kind === "neuron"
        ? 0.45 + Math.abs(activation) * 0.55
        : node.kind === "input"
          ? 0.55 + activation * 0.45
          : 0.45 + activation * 0.55;
      ctx.fillStyle = hexAlpha(node.color, clamp(intensity, 0.25, 1));
      ctx.fill();
      ctx.strokeStyle = isSelected ? "#f8fafc" : isHovered ? "#cbd5e1" : "rgba(15,23,42,0.6)";
      ctx.lineWidth = isSelected ? 2.4 : isHovered ? 1.7 : 1;
      ctx.stroke();
      if (state.transform.k > 0.55) {
        ctx.fillStyle = "rgba(226,232,240,0.92)";
        ctx.font = node.kind === "input" ? "11px system-ui" : "10px ui-monospace, monospace";
        ctx.textAlign = node.kind === "input" ? "right" : node.kind === "neuron" ? "center" : "left";
        ctx.textBaseline = "middle";
        const label = node.kind === "input" ? node.label : node.kind === "neuron" ? node.label : node.label;
        const dx = node.kind === "input" ? -radius - 7 : node.kind === "neuron" ? 0 : radius + 7;
        const dy = node.kind === "neuron" ? radius + 9 : 0;
        ctx.fillText(String(label).slice(0, 24), point.x + dx, point.y + dy);
      }
    }
  }

  function drawGrid() {
    const spacing = 36 * state.transform.k;
    if (spacing < 18) return;
    const offsetX = state.transform.x % spacing;
    const offsetY = state.transform.y % spacing;
    ctx.strokeStyle = "rgba(148,163,184,0.055)";
    ctx.lineWidth = 1;
    for (let x = offsetX; x < state.width; x += spacing) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, state.height);
      ctx.stroke();
    }
    for (let y = offsetY; y < state.height; y += spacing) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(state.width, y);
      ctx.stroke();
    }
  }

  function hexAlpha(hex, alpha) {
    const value = String(hex).replace("#", "");
    if (value.length !== 6) return `rgba(148,163,184,${alpha})`;
    const r = parseInt(value.slice(0, 2), 16);
    const g = parseInt(value.slice(2, 4), 16);
    const b = parseInt(value.slice(4, 6), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  function requestDraw() {
    if (state.raf) return;
    state.raf = requestAnimationFrame(() => {
      state.raf = 0;
      if (!state.active) return;
      draw();
      if (state.active) requestDraw();
    });
  }

  // ------------------------------------------------------------------ loading
  async function loadModel(options = {}) {
    const fit = options.fit === true;
    const [model, log, foundry] = await Promise.all([
      api("/api/brain/model"),
      api("/api/log?limit=20").catch(() => ({ entries: [] })),
      api("/api/brain/evolution").catch(() => null),
    ]);
    state.model = model;
    state.foundry = foundry && foundry.ok ? foundry : null;
    state.actionLog = Array.isArray(log.entries) ? log.entries : [];
    buildGraph(model);
    state.loaded = true;
    renderAll();
    if (fit || !state.fitDone) {
      state.fitDone = true;
      requestAnimationFrame(fitGraph);
    } else {
      requestDraw();
    }
    const empty = $("brain-empty");
    if (empty) empty.classList.toggle("hidden", state.nodes.length > 0);
    setLog(
      `brain · ${model.status?.current_id || "?"} · eff ${num(model.status?.efficiency, 3)} · ${state.nodes.length} nodes`,
      "good",
    );
  }

  function setOpStatus(message, kind = "info") {
    const root = $("brain-op-status");
    if (!root) return;
    root.textContent = message;
    root.style.color = kind === "error" ? "var(--danger)" : kind === "good" ? "var(--accent)" : "";
  }

  function setBusy(busy) {
    state.busy = busy;
    for (const id of ["brain-train-btn", "brain-evolve-btn", "brain-audit-module-btn", "brain-audit-btn", "brain-immune-btn", "brain-backup-btn", "brain-foundry-module-btn", "brain-foundry-primitive-btn", "brain-foundry-all-btn"]) {
      const button = $(id);
      if (button) button.disabled = busy;
    }
  }

  async function runOperation(label, task) {
    if (state.busy) return;
    setBusy(true);
    setOpStatus(`${label}…`);
    try {
      const result = await task();
      await loadModel();
      return result;
    } catch (error) {
      setOpStatus(`${label} failed: ${error.message}`, "error");
      setLog(`${label} failed: ${error.message}`, "error");
      throw error;
    } finally {
      setBusy(false);
    }
  }

  function readNumber(id, fallback) {
    const value = Number($(id)?.value);
    return Number.isFinite(value) ? value : fallback;
  }

  async function train() {
    const epochs = clamp(Math.round(readNumber("brain-epochs", 12)), 1, 200);
    const result = await runOperation("training", () => api("/api/brain/train", {
      method: "POST",
      body: JSON.stringify({ epochs }),
    }));
    setOpStatus(
      `trained ${result.training?.epochs || epochs} epochs · eff ${num(result.before?.efficiency, 3)} → ${num(result.after?.efficiency, 3)} · blind ${num(result.after?.blind_accuracy, 3)}`,
      "good",
    );
    setLog(`training complete · efficiency ${num(result.before?.efficiency, 3)} → ${num(result.after?.efficiency, 3)}`, "good");
    window.twelve?.refreshStatus?.().catch(() => {});
  }

  async function evolve() {
    const epochs = clamp(Math.round(readNumber("brain-epochs", 12)), 1, 200);
    const generations = clamp(Math.round(readNumber("brain-generations", 3)), 1, 12);
    const population = clamp(Math.round(readNumber("brain-population", 4)), 1, 8);
    const architecture = Boolean($("brain-architecture")?.checked);
    const result = await runOperation("evolution", () => api("/api/brain/evolve", {
      method: "POST",
      body: JSON.stringify({
        generations,
        population,
        structural: true,
        architecture,
        epochs_per_candidate: clamp(Math.round(epochs / 3), 2, 12),
      }),
    }));
    setOpStatus(
      `evolution · ${result.accepted} accepted / ${result.rejected} rejected · eff ${num(result.final_metrics?.efficiency, 3)}`,
      "good",
    );
    setLog(`evolution complete · ${result.accepted} accepted / ${result.rejected} rejected`, "good");
    window.twelve?.refreshStatus?.().catch(() => {});
  }

  async function audit() {
    const result = await runOperation("blind audit", () => api("/api/brain/audit", {
      method: "POST",
      body: JSON.stringify({}),
    }));
    setOpStatus(
      `audit ${result.verdict} · current ${num(result.current?.efficiency, 3)} vs golden ${num(result.golden?.efficiency, 3)}`,
      result.verdict === "pass" ? "good" : "error",
    );
    setLog(`blind audit ${result.verdict}`, result.verdict === "pass" ? "good" : "error");
  }

  async function immune() {
    const result = await runOperation("immune check", () => api("/api/brain/immune", {
      method: "POST",
      body: JSON.stringify({}),
    }));
    if (result.verdict === "pass") {
      setOpStatus(
        `immunity ok · blind ${num(result.audit?.current?.blind_accuracy, 3)} · no quarantine`,
        "good",
      );
      setLog("immune check passed · no rollback", "good");
    } else {
      const q = result.quarantine;
      setOpStatus(
        `immunity alert · ${result.action} · ${result.category || "anomaly"} → ${result.current_id || "?"}`,
        "error",
      );
      setLog(
        q ? `quarantined ${q.backup_id} → ${q.restored_to || "no rollback"}` : `immune check: ${result.reason}`,
        "error",
      );
    }
    window.twelve?.refreshStatus?.().catch(() => {});
  }

  async function auditModule() {
    const module = $("brain-module")?.value || "oracle_cost";
    const result = await runOperation("module audit", () => api("/api/brain/audit-module", {
      method: "POST",
      body: JSON.stringify({ module }),
    }));
    const report = result.audit || {};
    const verdict = report.useful ? "useful" : "not useful";
    setOpStatus(
      `${module} · ${verdict} · score ${num(report.score, 2)} · confidence ${num(report.confidence, 2)}`,
      report.useful ? "good" : "error",
    );
    setLog(
      `audit ${module}: ${report.understanding || report.reason || verdict}`,
      report.useful ? "good" : "error",
    );
  }

  async function promoteModule() {
    const candidate = $("brain-foundry-module")?.value;
    if (!candidate) return;
    const result = await runOperation("module foundry", () => api("/api/brain/evolve-modules", {
      method: "POST",
      body: JSON.stringify({ candidates: [candidate] }),
    }));
    const row = (result.results || [])[0] || {};
    setOpStatus(
      row.promoted
        ? `module ${candidate} promoted · head pending architecture evolution`
        : `module ${candidate} rejected · ${row.reason || "deterministic gates"}`,
      row.promoted ? "good" : "error",
    );
    setLog(
      row.promoted ? `module ${candidate} code registered` : `module ${candidate} rejected`,
      row.promoted ? "good" : "error",
    );
  }

  async function promotePrimitive() {
    const candidate = $("brain-foundry-primitive")?.value;
    if (!candidate) return;
    const result = await runOperation("primitive foundry", () => api("/api/brain/evolve-primitives", {
      method: "POST",
      body: JSON.stringify({ candidates: [candidate] }),
    }));
    const row = (result.results || [])[0] || {};
    setOpStatus(
      row.promoted
        ? `primitive ${candidate} promoted · feature dim ${result.feature_dim}`
        : `primitive ${candidate} rejected · ${row.reason || "audit failed"}`,
      row.promoted ? "good" : "error",
    );
    setLog(
      row.promoted ? `primitive ${candidate} sandbox-probed and registered` : `primitive ${candidate} rejected`,
      row.promoted ? "good" : "error",
    );
  }

  async function promoteAll() {
    if (!window.confirm("Promote every valid module and primitive candidate? Each one passes deterministic gates and a sandbox probe first.")) return;
    const result = await runOperation("foundry", async () => {
      const modules = await api("/api/brain/evolve-modules", {
        method: "POST",
        body: JSON.stringify({ all: true }),
      });
      const primitives = await api("/api/brain/evolve-primitives", {
        method: "POST",
        body: JSON.stringify({ all: true }),
      });
      return { modules, primitives };
    });
    setOpStatus(
      `foundry · ${result.modules.promoted?.length || 0} module(s) · ${result.primitives.promoted?.length || 0} primitive(s)`,
      "good",
    );
    setLog(`foundry promoted ${result.modules.promoted?.length || 0} modules / ${result.primitives.promoted?.length || 0} primitives`, "good");
  }

  async function createBackup() {
    const label = $("brain-backup-label")?.value.trim() || "Manual checkpoint";
    const result = await runOperation("backup", () => api("/api/brain/backup", {
      method: "POST",
      body: JSON.stringify({ label }),
    }));
    setOpStatus(`backup created · ${result.backup?.id}`, "good");
    setLog(`manual backup ${result.backup?.id}`, "good");
  }

  async function restore(backupId) {
    if (!backupId) return;
    if (!window.confirm(`Restore ${backupId}? Training history is preserved; the current pointer moves to this backup.`)) return;
    const result = await runOperation("restore", () => api("/api/brain/restore", {
      method: "POST",
      body: JSON.stringify({ backup_id: backupId }),
    }));
    setOpStatus(`restored · ${result.backup?.label || backupId} · eff ${num(result.backup?.efficiency, 3)}`, "good");
    setLog(`restored ${backupId}`, "good");
    window.twelve?.refreshStatus?.().catch(() => {});
  }

  async function quarantineLine(backupId, isCurrent) {
    if (!backupId) return;
    const restoreTo = isCurrent ? "golden_base" : null;
    const note = isCurrent
      ? " It is the current line, so the pointer rolls back to golden_base."
      : "";
    if (!window.confirm(`Quarantine ${backupId}? The line is archived, not deleted.${note}`)) return;
    const result = await runOperation("quarantine", () => api("/api/brain/quarantine", {
      method: "POST",
      body: JSON.stringify({
        backup_id: backupId,
        reason: "Manual quarantine from Brain UI",
        category: "manual",
        source: "brain ui",
        restore_to: restoreTo,
      }),
    }));
    setOpStatus(
      `quarantined · ${result.quarantine?.backup_id || backupId} · ${result.quarantine?.status || "quarantined"}`,
      "error",
    );
    setLog(`quarantined ${backupId}${result.rolled_back ? " → golden_base" : ""}`, "error");
    window.twelve?.refreshStatus?.().catch(() => {});
  }

  // ------------------------------------------------------------------ events
  function bindEvents() {
    $("brain-fit-btn")?.addEventListener("click", fitGraph);
    $("brain-train-btn")?.addEventListener("click", train);
    $("brain-evolve-btn")?.addEventListener("click", evolve);
    $("brain-audit-module-btn")?.addEventListener("click", auditModule);
    $("brain-audit-btn")?.addEventListener("click", audit);
    $("brain-immune-btn")?.addEventListener("click", immune);
    $("brain-foundry-module-btn")?.addEventListener("click", promoteModule);
    $("brain-foundry-primitive-btn")?.addEventListener("click", promotePrimitive);
    $("brain-foundry-all-btn")?.addEventListener("click", promoteAll);
    $("brain-backup-btn")?.addEventListener("click", createBackup);

    canvas.addEventListener("pointerdown", (event) => {
      const point = localPoint(event);
      canvas.setPointerCapture(event.pointerId);
      state.pointerDown = { x: point.x, y: point.y, tx: state.transform.x, ty: state.transform.y };
      state.panning = { sx: point.x, sy: point.y, tx: state.transform.x, ty: state.transform.y, moved: false };
      canvas.classList.add("dragging");
    });

    canvas.addEventListener("pointermove", (event) => {
      const point = localPoint(event);
      if (state.panning) {
        const dx = point.x - state.panning.sx;
        const dy = point.y - state.panning.sy;
        if (Math.abs(dx) + Math.abs(dy) > 4) state.panning.moved = true;
        state.transform.x = state.panning.tx + dx;
        state.transform.y = state.panning.ty + dy;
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

    const endPointer = (event) => {
      const point = localPoint(event);
      const panning = state.panning;
      state.panning = null;
      canvas.classList.remove("dragging");
      if (panning && !panning.moved) {
        const node = findNodeAt(point.x, point.y);
        state.selectedId = node ? node.id : null;
        renderDetails();
        requestDraw();
      }
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", () => {
      state.panning = null;
      canvas.classList.remove("dragging");
    });

    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      const point = localPoint(event);
      const world = worldFromScreen(point.x, point.y);
      const factor = Math.exp(-event.deltaY * 0.0012);
      const nextScale = clamp(state.transform.k * factor, 0.15, 5);
      state.transform.k = nextScale;
      state.transform.x = point.x - world.x * nextScale;
      state.transform.y = point.y - world.y * nextScale;
      requestDraw();
    }, { passive: false });

    canvas.addEventListener("dblclick", (event) => {
      const point = localPoint(event);
      if (!findNodeAt(point.x, point.y)) fitGraph();
    });

    window.addEventListener("resize", () => {
      if (state.active) resize();
    });
    if (window.ResizeObserver) {
      new ResizeObserver(() => {
        if (state.active) resize();
      }).observe(canvas.parentElement);
    }
    window.addEventListener("keydown", (event) => {
      if (!state.active) return;
      if (event.target.matches("input, select, textarea")) return;
      if (event.key === "Escape") {
        state.selectedId = null;
        renderDetails();
        requestDraw();
      }
      if (event.key.toLowerCase() === "f") fitGraph();
    });
    window.addEventListener("twelve:brain-head", (event) => {
      const headId = event.detail?.head;
      if (headId) state.selectedId = state.byId.has(headId) ? headId : state.selectedId;
    });
  }

  function activate() {
    state.active = true;
    requestAnimationFrame(() => {
      resize();
      if (!state.loaded) {
        loadModel({ fit: true }).catch((error) => {
          setLog(`brain load failed: ${error.message}`, "error");
          setOpStatus(`load failed: ${error.message}`, "error");
        });
      } else {
        loadModel().catch(() => {});
        requestDraw();
      }
    });
  }

  function deactivate() {
    state.active = false;
  }

  function selectNode(nodeId) {
    if (!nodeId) return;
    state.selectedId = state.byId.has(nodeId) ? nodeId : state.selectedId;
    renderDetails();
    requestDraw();
  }

  function selectHead(headId) {
    if (!headId) return;
    state.selectedId = state.byId.has(headId) ? headId : state.selectedId;
    renderDetails();
    requestDraw();
  }

  window.twelveBrain = {
    activate,
    deactivate,
    selectNode,
    selectHead,
    refresh: () => (state.active ? loadModel() : Promise.resolve()),
    getModel: () => state.model,
  };

  function init() {
    bindEvents();
    renderLegend();
    renderChain();
    const activeTab = document.querySelector(".view-tab.active")?.dataset.view;
    if (window.location.hash === "#brain" || activeTab === "brain") activate();
  }

  init();
})();
